#!/usr/bin/env python3
"""
3,000-Step High-Convergence CPU PoC Tournament: 1L-SSRU vs 1-Step CTC
(`poc_tournament_3k_ssru_ctc.py`)

Evaluates two production `DeepThinNMT` architectures from `model.py` on a 12,000 train /
500 held-out val synthetic bilingual benchmark (seed=42, V=256) from `poc_refine_feedback.py`:
  - Model 1: `decoder_type="ssru"` (1L SSRU + Cross-Attention, CE loss, label_smoothing=0.0)
  - Model 2: `decoder_type="ctc"`  (1-Step parallel CTC, upsample=2, F.ctc_loss blank=0)

Schedule:
  - 3,000 steps, bs=48, AdamW (lr=4e-3, betas=(0.9, 0.98), wd=0.01),
    150-step linear warmup + cosine decay to min_lr_ratio=0.025.
  - Steps 1..2,550 (85%): FP32 training.
  - Steps 2,551..3,000 (15%): W+A STE QAT via `model.enable_qat(True, quantize_activations=True)`.
  - Val checkpoints at steps: 500, 1000, 2000, 2550 (pre-QAT), 3000 (QAT-FP32 unwrapped).
  - Step 3,000 deployment eval: `unwrap_qat()` -> `quantize_dynamic({nn.Linear}, qint8)`
    under Full Vocab and Lexical Shortlist (`top_k=16, global_top_k=24, scoring="pmi_cond"`),
    including real `batch=1` CPU INT8 inference latency via `translate_greedy`.
"""

from __future__ import annotations

import os

# Single-threaded CPU execution alongside sibling 1-thread job
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import math
import random
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from model import DeepThinNMT, NMTConfig, count_unique_parameters, estimate_model_size
from poc_refine_feedback import (
    build_synthetic_translation_dataset,
    count_adjacent_repeats,
    levenshtein_distance,
)
from shortlist_and_quant import LexicalShortlistBuilder


# ---------------------------------------------------------------------------
# 1. Collation & LR Schedule
# ---------------------------------------------------------------------------

def collate_nmt(
    batch: Sequence[Tuple[List[int], List[int]]],
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Matches production `train.py` collation:
      - `tgt_in`  = [bos] + tgt
      - `tgt_out` = tgt + [eos]
      - `tgt_raw` = tgt (for CTC)
    """
    b = len(batch)
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)

    src = torch.full((b, max_s), pad_id, dtype=torch.long)
    tgt_in = torch.full((b, max_t + 1), pad_id, dtype=torch.long)
    tgt_out = torch.full((b, max_t + 1), pad_id, dtype=torch.long)
    tgt_raw = torch.full((b, max_t), pad_id, dtype=torch.long)
    src_lens = torch.zeros(b, dtype=torch.long)
    tgt_lens = torch.zeros(b, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, 0] = bos_id
        tgt_in[i, 1 : len(t) + 1] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tgt_out[i, len(t)] = eos_id
        tgt_raw[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        src_lens[i] = len(s)
        tgt_lens[i] = len(t)

    src_mask = src.ne(pad_id)
    return src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# 2. Evaluation & Batch=1 Latency Measurement
# ---------------------------------------------------------------------------

@dataclass
class ValMetrics:
    loss: Optional[float]
    one_minus_wer: float
    token_f1: float
    exact_match: float
    adj_rep_err: float
    len_mae: float
    mean_ms: Optional[float] = None
    p50_ms: Optional[float] = None
    tok_per_sec: Optional[float] = None
    avg_pred_len: float = 0.0
    train_time_s: float = 0.0


def compute_sequence_metrics(
    preds: Sequence[List[int]],
    golds: Sequence[List[int]],
) -> Tuple[float, float, float, float, float, float]:
    tp_tot = 0
    pred_tot = 0
    gold_tot = 0
    em = 0
    edit_dist = 0
    excess_adj_rep = 0
    len_abs_err = 0
    n = len(golds)

    for pred, gold in zip(preds, golds):
        pred_c = Counter(pred)
        gold_c = Counter(gold)
        tp_tot += sum((pred_c & gold_c).values())
        pred_tot += len(pred)
        gold_tot += len(gold)
        if pred == gold:
            em += 1
        edit_dist += levenshtein_distance(pred, gold)
        excess_adj_rep += max(0, count_adjacent_repeats(pred) - count_adjacent_repeats(gold))
        len_abs_err += abs(len(pred) - len(gold))

    prec = tp_tot / max(1, pred_tot)
    rec = tp_tot / max(1, gold_tot)
    token_f1 = (2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0
    exact_match = (em / max(1, n)) * 100.0
    one_minus_wer = (1.0 - edit_dist / max(1, gold_tot)) * 100.0
    adj_rep_err = (excess_adj_rep / max(1, gold_tot)) * 100.0
    len_mae = len_abs_err / max(1, n)
    avg_pred_len = pred_tot / max(1, n)
    return one_minus_wer, token_f1, exact_match, adj_rep_err, len_mae, avg_pred_len


@torch.inference_mode()
def compute_val_loss(
    model: nn.Module,
    decoder_type: str,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    batch_size: int = 64,
) -> float:
    model.eval()
    pad_id = model.cfg.pad_id
    bos_id = model.cfg.bos_id
    eos_id = model.cfg.eos_id

    if decoder_type == "ssru":
        total_nll = 0.0
        total_toks = 0
        for start in range(0, len(val_pairs), batch_size):
            batch = val_pairs[start : start + batch_size]
            src, src_mask, tgt_in, tgt_out, _, _, _ = collate_nmt(batch, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id)
            logits = model.forward_ssru(src, tgt_in, src_mask=src_mask)
            nll = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=pad_id,
                label_smoothing=0.0,
                reduction="sum",
            ).item()
            n_tok = int(tgt_out.ne(pad_id).sum().item())
            total_nll += nll
            total_toks += n_tok
        return total_nll / max(1, total_toks)

    # decoder_type == "ctc"
    total_loss = 0.0
    total_samples = 0
    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        src, src_mask, _, _, tgt_raw, src_lens, tgt_lens = collate_nmt(batch, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id)
        logits = model.forward_ctc(src, src_mask=src_mask)
        in_lens = src_lens * model.cfg.ctc_upsample
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = F.ctc_loss(lp, tgt_raw, in_lens, tgt_lens, blank=pad_id, reduction="mean", zero_infinity=True).item()
        bs = len(batch)
        total_loss += loss * bs
        total_samples += bs
    return total_loss / max(1, total_samples)


@torch.inference_mode()
def evaluate_checkpoint(
    model: nn.Module,
    decoder_type: str,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    val_shortlists: Optional[Sequence[torch.Tensor]] = None,
    max_new_tokens: int = 32,
    compute_loss: bool = True,
    measure_latency: bool = False,
    warmup_sents: int = 20,
) -> ValMetrics:
    model.eval()
    loss_val = compute_val_loss(model, decoder_type, val_pairs) if compute_loss else None

    if measure_latency:
        # Warmup on first `warmup_sents` sentences before timing full 500-sentence pass
        for i in range(min(warmup_sents, len(val_pairs))):
            src_1 = torch.tensor([val_pairs[i][0]], dtype=torch.long)
            sl = val_shortlists[i] if val_shortlists is not None else None
            model.translate_greedy(src_1, max_new_tokens=max_new_tokens, shortlist_ids=sl)

    preds: List[List[int]] = []
    golds: List[List[int]] = []
    latencies_ms: List[float] = []
    total_out_tokens = 0
    total_time_s = 0.0

    for i, (src_seq, tgt_seq) in enumerate(val_pairs):
        src_1 = torch.tensor([src_seq], dtype=torch.long)
        sl = val_shortlists[i] if val_shortlists is not None else None
        t0 = time.perf_counter()
        pred_ids, t_enc, t_dec = model.translate_greedy(
            src_1, max_new_tokens=max_new_tokens, shortlist_ids=sl
        )
        dt = time.perf_counter() - t0
        preds.append(pred_ids)
        golds.append(tgt_seq)
        if measure_latency:
            latencies_ms.append(dt * 1000.0)
            total_out_tokens += len(pred_ids)
            total_time_s += dt

    one_minus_wer, token_f1, exact_match, adj_rep_err, len_mae, avg_pred_len = compute_sequence_metrics(
        preds, golds
    )

    mean_ms = float(np.mean(latencies_ms)) if measure_latency else None
    p50_ms = float(np.percentile(latencies_ms, 50)) if measure_latency else None
    tok_per_sec = (total_out_tokens / max(1e-9, total_time_s)) if measure_latency else None

    return ValMetrics(
        loss=loss_val,
        one_minus_wer=one_minus_wer,
        token_f1=token_f1,
        exact_match=exact_match,
        adj_rep_err=adj_rep_err,
        len_mae=len_mae,
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        tok_per_sec=tok_per_sec,
        avg_pred_len=avg_pred_len,
    )


# ---------------------------------------------------------------------------
# 3. Training Loop (3,000 steps, W+A STE QAT at step 2,550)
# ---------------------------------------------------------------------------

def train_model_3k(
    decoder_type: str,
    train_batches: Sequence[Tuple[torch.Tensor, ...]],
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    total_steps: int = 3000,
    qat_start_step: int = 2550,
    eval_steps: Sequence[int] = (500, 1000, 2000, 2550, 3000),
    lr: float = 4e-3,
    warmup_steps: int = 150,
    min_lr_ratio: float = 0.025,
    seed: int = 42,
) -> Tuple[DeepThinNMT, Dict[int, ValMetrics], float]:
    torch.manual_seed(seed)
    cfg = NMTConfig(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        d_ff=256,
        enc_layers=4,
        dec_layers=1,
        decoder_type=decoder_type,
        ctc_upsample=2,
        dropout=0.0,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
    )
    model = DeepThinNMT(cfg)
    assert model.lm_head.weight is model.embed.weight

    size_info = estimate_model_size(model)
    label = "1L-SSRU" if decoder_type == "ssru" else "1-Step CTC"
    print(
        f"\n--- Training {label} (decoder_type={decoder_type}) | "
        f"unique_params={size_info['unique_params']:,} | "
        f"FP32={size_info['fp32_mb']:.2f} MB | Est INT8={size_info['int8_mb']:.2f} MB ---",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    eval_step_set = set(eval_steps)
    ckpt_metrics: Dict[int, ValMetrics] = {}

    cum_train_time = 0.0
    model.train()

    for step in range(1, total_steps + 1):
        # Enable W+A STE QAT right before step 2,551 (last 15% low-LR QAT)
        if step == qat_start_step + 1:
            n_wrapped = model.enable_qat(True, quantize_activations=True)
            print(
                f"  [{label}] Enabled W+A STE QAT at step {step} "
                f"(wrapped {n_wrapped} Linear layers, lr={get_lr(step, total_steps, lr, warmup_steps, min_lr_ratio):.6f})",
                flush=True,
            )

        t0 = time.perf_counter()
        cur_lr = get_lr(step, total_steps, lr, warmup_steps, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens = train_batches[step - 1]

        if decoder_type == "ssru":
            logits = model.forward_ssru(src, tgt_in, src_mask=src_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=cfg.pad_id,
                label_smoothing=0.0,
            )
        else:
            logits = model.forward_ctc(src, src_mask=src_mask)
            in_lens = src_lens * cfg.ctc_upsample
            lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(
                lp, tgt_raw, in_lens, tgt_lens, blank=cfg.pad_id, reduction="mean", zero_infinity=True
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        cum_train_time += time.perf_counter() - t0

        if step in eval_step_set:
            if step == total_steps:
                # Unwrap QAT before final FP32 checkpoint evaluation
                n_unwrapped = model.unwrap_qat()
                tag = f"step {step} (QAT-FP32 unwrapped, {n_unwrapped}L)"
            elif step == qat_start_step:
                tag = f"step {step} (pre-QAT)"
            else:
                tag = f"step {step}"

            m = evaluate_checkpoint(
                model,
                decoder_type=decoder_type,
                val_pairs=val_pairs,
                val_shortlists=None,
                max_new_tokens=32,
                compute_loss=True,
                measure_latency=False,
            )
            m.train_time_s = cum_train_time
            ckpt_metrics[step] = m
            print(
                f"  [{label:<10} | {tag:<34}] train={cum_train_time:6.1f}s | lr={cur_lr:.6f} | "
                f"Loss={m.loss:.4f} | 1-WER={m.one_minus_wer:6.2f}% | F1={m.token_f1:6.2f}% | "
                f"EM={m.exact_match:6.2f}% | AdjRepErr={m.adj_rep_err:.3f}% | LenMAE={m.len_mae:.3f}",
                flush=True,
            )
            model.train()

    model.eval()
    return model, ckpt_metrics, cum_train_time


# ---------------------------------------------------------------------------
# 4. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(1)

    SEED = 42
    N_TRAIN = 12000
    N_VAL = 500
    TOTAL_STEPS = 3000
    QAT_START_STEP = 2550
    EVAL_STEPS = (500, 1000, 2000, 2550, 3000)
    BATCH_SIZE = 48
    LR = 4e-3
    WARMUP_STEPS = 150
    MIN_LR_RATIO = 0.025

    print("=" * 116, flush=True)
    print("3,000-Step High-Convergence CPU PoC Tournament: 1L-SSRU vs 1-Step CTC (Production model.py)", flush=True)
    print(
        f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | "
        f"threads={torch.get_num_threads()} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}",
        flush=True,
    )
    print("=" * 116, flush=True)

    # 1. Exact deterministic 12,000 train / 500 val split
    t_ds = time.perf_counter()
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=N_TRAIN, n_val=N_VAL, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs)}, Val={len(val_pairs)}, V=256 (seed={SEED}, {time.perf_counter()-t_ds:.2f}s) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f}), "
        f"avg |len_tgt - len_src|={ds_stats['avg_abs_len_diff']:.2f}",
        flush=True,
    )

    # Deterministic 3,000-step batch stream shared by both models
    rng = random.Random(SEED)
    indices = list(range(len(train_pairs)))
    train_batches = []
    while len(train_batches) < TOTAL_STEPS:
        rng.shuffle(indices)
        for i in range(0, len(indices) - BATCH_SIZE + 1, BATCH_SIZE):
            batch_pairs = [train_pairs[idx] for idx in indices[i : i + BATCH_SIZE]]
            train_batches.append(collate_nmt(batch_pairs, pad_id=0, bos_id=1, eos_id=2))
            if len(train_batches) >= TOTAL_STEPS:
                break

    # 2. Train both models
    models: Dict[str, DeepThinNMT] = {}
    conv_curves: Dict[str, Dict[int, ValMetrics]] = {}
    train_times: Dict[str, float] = {}

    for dec_type in ("ssru", "ctc"):
        m, curve, t_tr = train_model_3k(
            decoder_type=dec_type,
            train_batches=train_batches,
            val_pairs=val_pairs,
            total_steps=TOTAL_STEPS,
            qat_start_step=QAT_START_STEP,
            eval_steps=EVAL_STEPS,
            lr=LR,
            warmup_steps=WARMUP_STEPS,
            min_lr_ratio=MIN_LR_RATIO,
            seed=SEED,
        )
        models[dec_type] = m
        conv_curves[dec_type] = curve
        train_times[dec_type] = t_tr

    # 3. Build LexicalShortlistBuilder on 12,000 train pairs (blank_id=0 forced in)
    print("\n--- Building Lexical Shortlist (top_k=16, global_top_k=24, scoring='pmi_cond', blank_id=0 forced) ---", flush=True)
    sl_builder = LexicalShortlistBuilder(
        vocab_size=256,
        top_k=16,
        global_top_k=24,
        special_ids=(0, 1, 2, 3),
        scoring="pmi_cond",
    ).fit(train_pairs)
    sl_stats = sl_builder.evaluate_coverage(val_pairs, num_train_pairs=len(train_pairs))
    val_shortlists = []
    for s, _ in val_pairs:
        sl = sl_builder.build_sentence_shortlist(s)
        if 0 not in sl:
            sl = [0] + sl
        val_shortlists.append(torch.tensor(sl, dtype=torch.long))
    print(
        f"[Shortlist] avg_size={sl_stats.avg_sentence_shortlist_size:.1f}/256 "
        f"({sl_stats.projection_reduction_ratio:.2f}x proj reduction) | "
        f"token_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%",
        flush=True,
    )

    # 4. Step 3,000 Dynamic INT8 Quantization & Evaluation (Full Vocab + Shortlist + Batch=1 Latency)
    print("\n--- Step 3,000 Deployment Evaluation: unwrap_qat() -> Dynamic INT8 (Full Vocab & Shortlist) ---", flush=True)
    final_eval: Dict[str, Dict[str, ValMetrics]] = {}
    for dec_type in ("ssru", "ctc"):
        label = "1L-SSRU" if dec_type == "ssru" else "1-Step CTC"
        fp32_unwrapped = models[dec_type]
        assert not fp32_unwrapped.qat_enabled, "Model must be unwrapped before quantize_dynamic!"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q_model = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(fp32_unwrapped).eval(), {nn.Linear}, dtype=torch.qint8
            )

        m_int8_full = evaluate_checkpoint(
            q_model,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=None,
            max_new_tokens=32,
            compute_loss=True,
            measure_latency=True,
            warmup_sents=20,
        )
        m_int8_sl = evaluate_checkpoint(
            q_model,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=val_shortlists,
            max_new_tokens=32,
            compute_loss=False,
            measure_latency=True,
            warmup_sents=20,
        )
        final_eval[dec_type] = {
            "fp32_unwrapped": conv_curves[dec_type][TOTAL_STEPS],
            "int8_full": m_int8_full,
            "int8_shortlist": m_int8_sl,
        }
        print(
            f"  [{label:<10} | INT8 Full Vocab] Loss={m_int8_full.loss:.4f} | 1-WER={m_int8_full.one_minus_wer:6.2f}% | "
            f"F1={m_int8_full.token_f1:6.2f}% | EM={m_int8_full.exact_match:6.2f}% | "
            f"AdjRepErr={m_int8_full.adj_rep_err:.3f}% | LenMAE={m_int8_full.len_mae:.3f} | "
            f"Mean={m_int8_full.mean_ms:.2f} ms | P50={m_int8_full.p50_ms:.2f} ms | {m_int8_full.tok_per_sec:.1f} tok/s",
            flush=True,
        )
        print(
            f"  [{label:<10} | INT8 Shortlist ] Loss=  N/A | 1-WER={m_int8_sl.one_minus_wer:6.2f}% | "
            f"F1={m_int8_sl.token_f1:6.2f}% | EM={m_int8_sl.exact_match:6.2f}% | "
            f"AdjRepErr={m_int8_sl.adj_rep_err:.3f}% | LenMAE={m_int8_sl.len_mae:.3f} | "
            f"Mean={m_int8_sl.mean_ms:.2f} ms | P50={m_int8_sl.p50_ms:.2f} ms | {m_int8_sl.tok_per_sec:.1f} tok/s",
            flush=True,
        )

    # 5. Print Exact Markdown Tables
    print("\n" + "=" * 116)
    print("### Table 1: 3,000-Step Convergence Curve (500 Held-Out Val Sentences, Full Vocab FP32)")
    print("=" * 116)
    print(
        "| Model | Step | Phase | Loss | 1 - WER (%) | Token F1 (%) | Exact Match (%) | Adj. Rep. Err (%) | Len MAE | Train Time (s) |"
    )
    print(
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for dec_type, label in (("ssru", "1L-SSRU"), ("ctc", "1-Step CTC")):
        for step in EVAL_STEPS:
            m = conv_curves[dec_type][step]
            if step == QAT_START_STEP:
                phase = "FP32 (pre-QAT)"
            elif step == TOTAL_STEPS:
                phase = "QAT-FP32 unwrapped"
            else:
                phase = "FP32"
            print(
                f"| {label} | {step} | {phase} | {m.loss:.4f} | {m.one_minus_wer:.2f} | "
                f"{m.token_f1:.2f} | {m.exact_match:.2f} | {m.adj_rep_err:.3f} | {m.len_mae:.3f} | {m.train_time_s:.1f} |"
            )

    print("\n" + "=" * 116)
    print("### Table 2: Step-3,000 Final Quality & Batch=1 CPU INT8 Latency Summary (500 Held-Out Val Sentences)")
    print("=" * 116)
    print(
        "| Model | Eval Mode | Loss | 1 - WER (%) | Token F1 (%) | Exact Match (%) | Adj. Rep. Err (%) | Len MAE | Mean (ms/sent) | P50 (ms/sent) | Throughput (tok/s) |"
    )
    print(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for dec_type, label in (("ssru", "1L-SSRU"), ("ctc", "1-Step CTC")):
        rows = [
            ("W+A QAT → FP32 (Unwrapped)", final_eval[dec_type]["fp32_unwrapped"]),
            ("W+A QAT → Dynamic INT8 (Full Vocab)", final_eval[dec_type]["int8_full"]),
            ("W+A QAT → Dynamic INT8 (Shortlist)", final_eval[dec_type]["int8_shortlist"]),
        ]
        for mode_name, m in rows:
            loss_s = f"{m.loss:.4f}" if m.loss is not None else "—"
            mean_s = f"{m.mean_ms:.2f}" if m.mean_ms is not None else "—"
            p50_s = f"{m.p50_ms:.2f}" if m.p50_ms is not None else "—"
            tps_s = f"{m.tok_per_sec:.1f}" if m.tok_per_sec is not None else "—"
            print(
                f"| {label} | {mode_name} | {loss_s} | {m.one_minus_wer:.2f} | {m.token_f1:.2f} | "
                f"{m.exact_match:.2f} | {m.adj_rep_err:.3f} | {m.len_mae:.3f} | {mean_s} | {p50_s} | {tps_s} |"
            )


if __name__ == "__main__":
    main()
