#!/usr/bin/env python3
"""
Scale-Up Sandbox Tournament (Part 1: 1L-SSRU and 1-Step CTC)
(`poc_scaleup_ssru_ctc.py`)

Evaluates two production `DeepThinNMT` architectures from `model.py` on the shared
Hard Bilingual Benchmark (`V=1,024`, 25,000 train / 1,000 val, seed=42) from `poc_scaleup_data.py`:
  - Model 1: `decoder_type="ssru"` (1L SSRU + Cross-Attention, CE loss)
  - Model 2: `decoder_type="ctc"`  (1-Step parallel CTC, upsample=2, F.ctc_loss blank=0)

Shared experimental config (matching sibling `poc_scaleup_refine.py`):
  - Architecture: vocab_size=1024, d_model=160, n_heads=4, d_ff=320,
                  enc_layers=6, dec_layers=1, ctc_upsample=2, dropout=0.05
  - Training: total_steps=2500, batch_size=32, AdamW(lr=3e-3, betas=(0.9, 0.98), wd=0.01),
              warmup_steps=150, cosine decay to min_lr_ratio=0.05, grad_clip=1.0,
              seed=42, ModelEMA(decay=0.995)
  - Late 15% W+A STE QAT fork at step 2125 (85%):
      * Branch 1 (FP32): steps 2126..2500 in FP32 -> apply EMA -> eval FP32 & PTQ Dynamic INT8
      * Branch 2 (W+A QAT): enable_qat(True, quantize_activations=True), steps 2126..2500
                            -> apply EMA -> unwrap_qat() -> eval Dynamic INT8
  - Intermediate checkpoints (500, 1000, 1500, 2125): first 500 val sentences (EMA weights).
  - Final Step 2,500: all 1,000 val sentences (Full Vocab & Shortlist, FP32 / PTQ INT8 / W+A QAT INT8)
                      + single-thread batch=1 CPU latency (10 warmup + 100 timed val sentences).
"""

from __future__ import annotations

import os

# Pin single-threaded CPU execution before importing torch/numpy
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import math
import random
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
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
from poc_scaleup_data import build_hard_bilingual_dataset, build_shared_shortlist
from train import ModelEMA


# ---------------------------------------------------------------------------
# 1. Collation, LR Schedule & Sequence Metrics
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
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = a[i - 1]
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def count_adjacent_repeats(seq: Sequence[int]) -> int:
    if len(seq) < 2:
        return 0
    return sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])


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


# ---------------------------------------------------------------------------
# 2. Evaluation & Batch=1 Latency Measurement
# ---------------------------------------------------------------------------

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
            src, src_mask, tgt_in, tgt_out, _, _, _ = collate_nmt(
                batch, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id
            )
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

    total_loss = 0.0
    total_samples = 0
    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        src, src_mask, _, _, tgt_raw, src_lens, tgt_lens = collate_nmt(
            batch, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id
        )
        logits = model.forward_ctc(src, src_mask=src_mask)
        in_lens = src_lens * model.cfg.ctc_upsample
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = F.ctc_loss(
            lp, tgt_raw, in_lens, tgt_lens, blank=pad_id, reduction="mean", zero_infinity=True
        ).item()
        bs = len(batch)
        total_loss += loss * bs
        total_samples += bs
    return total_loss / max(1, total_samples)


@torch.inference_mode()
def benchmark_latency_b1(
    model: nn.Module,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    val_shortlists: Optional[Sequence[torch.Tensor]] = None,
    max_new_tokens: int = 40,
    warmup_sents: int = 10,
    timed_sents: int = 100,
) -> Tuple[float, float, float]:
    model.eval()
    n_avail = len(val_pairs)
    for i in range(min(warmup_sents, n_avail)):
        src_1 = torch.tensor([val_pairs[i][0]], dtype=torch.long)
        sl = val_shortlists[i] if val_shortlists is not None else None
        model.translate_greedy(src_1, max_new_tokens=max_new_tokens, shortlist_ids=sl)

    latencies_ms: List[float] = []
    total_out_tokens = 0
    total_time_s = 0.0
    n_timed = min(timed_sents, n_avail)
    for i in range(n_timed):
        src_1 = torch.tensor([val_pairs[i][0]], dtype=torch.long)
        sl = val_shortlists[i] if val_shortlists is not None else None
        t0 = time.perf_counter()
        pred_ids, _, _ = model.translate_greedy(
            src_1, max_new_tokens=max_new_tokens, shortlist_ids=sl
        )
        dt = time.perf_counter() - t0
        latencies_ms.append(dt * 1000.0)
        total_out_tokens += len(pred_ids)
        total_time_s += dt

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    tok_per_sec = total_out_tokens / max(1e-9, total_time_s)
    return mean_ms, p50_ms, tok_per_sec


@torch.inference_mode()
def evaluate_checkpoint(
    model: nn.Module,
    decoder_type: str,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    val_shortlists: Optional[Sequence[torch.Tensor]] = None,
    max_new_tokens: int = 40,
    compute_loss: bool = True,
    measure_latency: bool = False,
    warmup_sents: int = 10,
    timed_sents: int = 100,
) -> ValMetrics:
    model.eval()
    loss_val = compute_val_loss(model, decoder_type, val_pairs) if compute_loss else None

    preds: List[List[int]] = []
    golds: List[List[int]] = []
    for i, (src_seq, tgt_seq) in enumerate(val_pairs):
        src_1 = torch.tensor([src_seq], dtype=torch.long)
        sl = val_shortlists[i] if val_shortlists is not None else None
        pred_ids, _, _ = model.translate_greedy(
            src_1, max_new_tokens=max_new_tokens, shortlist_ids=sl
        )
        preds.append(pred_ids)
        golds.append(tgt_seq)

    one_minus_wer, token_f1, exact_match, adj_rep_err, len_mae, avg_pred_len = compute_sequence_metrics(
        preds, golds
    )

    mean_ms = p50_ms = tok_per_sec = None
    if measure_latency:
        mean_ms, p50_ms, tok_per_sec = benchmark_latency_b1(
            model,
            val_pairs=val_pairs,
            val_shortlists=val_shortlists,
            max_new_tokens=max_new_tokens,
            warmup_sents=warmup_sents,
            timed_sents=timed_sents,
        )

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
# 3. Single Training Step & Forked 2,500-Step Trainer
# ---------------------------------------------------------------------------

def run_train_step(
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA,
    batch: Tuple[torch.Tensor, ...],
    decoder_type: str,
    cur_lr: float,
    grad_clip: float = 1.0,
) -> float:
    for pg in optimizer.param_groups:
        pg["lr"] = cur_lr

    src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens = batch
    if decoder_type == "ssru":
        logits = model.forward_ssru(src, tgt_in, src_mask=src_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_out.reshape(-1),
            ignore_index=model.cfg.pad_id,
            label_smoothing=0.0,
        )
    else:
        logits = model.forward_ctc(src, src_mask=src_mask)
        in_lens = src_lens * model.cfg.ctc_upsample
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = F.ctc_loss(
            lp, tgt_raw, in_lens, tgt_lens, blank=model.cfg.pad_id, reduction="mean", zero_infinity=True
        )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    ema.update(model)
    return float(loss.detach().item())


def clone_branch_state(
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA,
    lr: float,
    weight_decay: float,
    ema_decay: float,
) -> Tuple[DeepThinNMT, torch.optim.Optimizer, ModelEMA]:
    model_clone = copy.deepcopy(model)
    assert model_clone.lm_head.weight is model_clone.embed.weight, "Tied weights broken after deepcopy!"
    opt_clone = torch.optim.AdamW(
        model_clone.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay
    )
    opt_clone.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    ema_clone = ModelEMA(model_clone, decay=ema_decay)
    ema_clone.load_state_dict(copy.deepcopy(ema.state_dict()), device=torch.device("cpu"))
    return model_clone, opt_clone, ema_clone


def train_and_fork_2500(
    decoder_type: str,
    train_batches: Sequence[Tuple[torch.Tensor, ...]],
    val_pairs_full: Sequence[Tuple[List[int], List[int]]],
    total_steps: int = 2500,
    fork_step: int = 2125,
    inter_eval_steps: Sequence[int] = (500, 1000, 1500, 2125),
    inter_val_size: int = 500,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 150,
    min_lr_ratio: float = 0.05,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
    max_new_tokens: int = 40,
    seed: int = 42,
) -> Tuple[DeepThinNMT, DeepThinNMT, Dict[str, object], Dict[int, ValMetrics], ValMetrics]:
    torch.manual_seed(seed)
    cfg = NMTConfig(
        vocab_size=1024,
        d_model=160,
        n_heads=4,
        d_ff=320,
        enc_layers=6,
        dec_layers=1,
        decoder_type=decoder_type,
        ctc_upsample=2,
        dropout=0.05,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
    )
    model = DeepThinNMT(cfg)
    assert model.lm_head.weight is model.embed.weight

    n_unique = count_unique_parameters(model)
    size_info = estimate_model_size(model)
    label = "1L-SSRU" if decoder_type == "ssru" else "1-Step CTC"
    print(
        f"\n--- Training {label} (decoder_type={decoder_type}) | "
        f"unique_params={n_unique:,} | "
        f"FP32={size_info['fp32_mb']:.2f} MB | Est INT8={size_info['int8_mb']:.2f} MB ---",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay
    )
    ema = ModelEMA(model, decay=ema_decay)

    val_pairs_inter = val_pairs_full[:inter_val_size]
    inter_set = set(inter_eval_steps)
    ckpt_metrics: Dict[int, ValMetrics] = {}

    cum_train_time = 0.0
    model.train()

    # Phase A: Shared FP32 trunk (steps 1..2125)
    for step in range(1, fork_step + 1):
        t0 = time.perf_counter()
        cur_lr = get_lr(step, total_steps, lr, warmup_steps, min_lr_ratio)
        run_train_step(model, optimizer, ema, train_batches[step - 1], decoder_type, cur_lr, grad_clip)
        cum_train_time += time.perf_counter() - t0

        if step == 50:
            ms_per_step = (cum_train_time / 50.0) * 1000.0
            est_trunk_and_2branches_s = (cum_train_time / 50.0) * (total_steps + (total_steps - fork_step))
            print(
                f"  [{label:<10} | step   50 timing] {ms_per_step:.1f} ms/step | "
                f"ETA (2500 FP32 + 375 QAT steps) ~= {est_trunk_and_2branches_s / 60.0:.2f} min",
                flush=True,
            )

        if step in inter_set:
            ema.apply_shadow(model)
            m = evaluate_checkpoint(
                model,
                decoder_type=decoder_type,
                val_pairs=val_pairs_inter,
                val_shortlists=None,
                max_new_tokens=max_new_tokens,
                compute_loss=True,
                measure_latency=False,
            )
            ema.restore(model)
            m.train_time_s = cum_train_time
            ckpt_metrics[step] = m
            tag = f"step {step:4d} (pre-fork EMA, n=500)" if step == fork_step else f"step {step:4d} (EMA, n=500)"
            print(
                f"  [{label:<10} | {tag:<28}] train={cum_train_time:6.1f}s | lr={cur_lr:.6f} | "
                f"Loss={m.loss:.4f} | EM={m.exact_match:6.2f}% | 1-WER={m.one_minus_wer:6.2f}% | "
                f"F1={m.token_f1:6.2f}% | AdjRep={m.adj_rep_err:.3f}% | LenMAE={m.len_mae:.3f}",
                flush=True,
            )
            model.train()

    # Fork at step 2125 (85%) -> Branch 1 (FP32) and Branch 2 (W+A STE QAT)
    print(f"  [{label:<10}] Forking model + optimizer + EMA state at step {fork_step}...", flush=True)
    model_qat, opt_qat, ema_qat = clone_branch_state(
        model, optimizer, ema, lr=lr, weight_decay=weight_decay, ema_decay=ema_decay
    )

    # Phase B1: Branch 1 (FP32) finishes steps 2126..2500
    fp32_time = cum_train_time
    model.train()
    for step in range(fork_step + 1, total_steps + 1):
        t0 = time.perf_counter()
        cur_lr = get_lr(step, total_steps, lr, warmup_steps, min_lr_ratio)
        run_train_step(model, optimizer, ema, train_batches[step - 1], decoder_type, cur_lr, grad_clip)
        fp32_time += time.perf_counter() - t0

    # Permanently apply EMA shadow weights to FP32 branch
    ema.apply_shadow(model)
    model.eval()
    m_fp32_2500 = evaluate_checkpoint(
        model,
        decoder_type=decoder_type,
        val_pairs=val_pairs_full,
        val_shortlists=None,
        max_new_tokens=max_new_tokens,
        compute_loss=True,
        measure_latency=False,
    )
    m_fp32_2500.train_time_s = fp32_time
    ckpt_metrics[total_steps] = m_fp32_2500
    print(
        f"  [{label:<10} | step 2500 (FP32 EMA, n=1000) ] train={fp32_time:6.1f}s | "
        f"Loss={m_fp32_2500.loss:.4f} | EM={m_fp32_2500.exact_match:6.2f}% | "
        f"1-WER={m_fp32_2500.one_minus_wer:6.2f}% | F1={m_fp32_2500.token_f1:6.2f}% | "
        f"AdjRep={m_fp32_2500.adj_rep_err:.3f}% | LenMAE={m_fp32_2500.len_mae:.3f}",
        flush=True,
    )

    # Phase B2: Branch 2 (W+A STE QAT) finishes steps 2126..2500
    n_wrapped = model_qat.enable_qat(True, quantize_activations=True)
    print(
        f"  [{label:<10}] Branch 2 enabled W+A STE QAT ({n_wrapped} Linear layers) for steps {fork_step + 1}..{total_steps}",
        flush=True,
    )
    qat_time = cum_train_time
    model_qat.train()
    for step in range(fork_step + 1, total_steps + 1):
        t0 = time.perf_counter()
        cur_lr = get_lr(step, total_steps, lr, warmup_steps, min_lr_ratio)
        run_train_step(
            model_qat, opt_qat, ema_qat, train_batches[step - 1], decoder_type, cur_lr, grad_clip
        )
        qat_time += time.perf_counter() - t0

    # Permanently apply EMA shadow weights and unwrap QAT for Dynamic INT8 export
    ema_qat.apply_shadow(model_qat)
    n_unwrapped = model_qat.unwrap_qat()
    assert not model_qat.qat_enabled
    model_qat.eval()
    m_qat_fp32_2500 = evaluate_checkpoint(
        model_qat,
        decoder_type=decoder_type,
        val_pairs=val_pairs_full,
        val_shortlists=None,
        max_new_tokens=max_new_tokens,
        compute_loss=True,
        measure_latency=False,
    )
    m_qat_fp32_2500.train_time_s = qat_time
    print(
        f"  [{label:<10} | step 2500 (QAT-FP32, n=1000) ] train={qat_time:6.1f}s | unwrapped={n_unwrapped}L | "
        f"Loss={m_qat_fp32_2500.loss:.4f} | EM={m_qat_fp32_2500.exact_match:6.2f}% | "
        f"1-WER={m_qat_fp32_2500.one_minus_wer:6.2f}% | F1={m_qat_fp32_2500.token_f1:6.2f}% | "
        f"AdjRep={m_qat_fp32_2500.adj_rep_err:.3f}% | LenMAE={m_qat_fp32_2500.len_mae:.3f}",
        flush=True,
    )

    meta = {
        "unique_params": n_unique,
        "fp32_mb": size_info["fp32_mb"],
        "int8_mb": size_info["int8_mb"],
        "fp32_train_s": fp32_time,
        "qat_train_s": qat_time,
    }
    return model, model_qat, meta, ckpt_metrics, m_qat_fp32_2500


# ---------------------------------------------------------------------------
# 4. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(1)
    t_wall0 = time.perf_counter()

    SEED = 42
    VOCAB_SIZE = 1024
    N_TRAIN = 25000
    N_VAL = 1000
    TOTAL_STEPS = 2500
    FORK_STEP = 2125
    INTER_EVAL_STEPS = (500, 1000, 1500, 2125)
    INTER_VAL_SIZE = 500
    BATCH_SIZE = 32
    LR = 3e-3
    WEIGHT_DECAY = 0.01
    WARMUP_STEPS = 150
    MIN_LR_RATIO = 0.05
    GRAD_CLIP = 1.0
    EMA_DECAY = 0.995
    SL_TOP_K = 16
    SL_GLOBAL_TOP_K = 32
    MAX_NEW_TOKENS = 40

    print("=" * 124, flush=True)
    print("Scale-Up Sandbox Tournament (Part 1: 1L-SSRU & 1-Step CTC) | V=1,024, d=160, 6L, 2,500 steps, EMA=0.995", flush=True)
    print(
        f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | "
        f"threads={torch.get_num_threads()} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}",
        flush=True,
    )
    print("=" * 124, flush=True)

    # 1. Build shared hard bilingual dataset + shared lexical shortlist
    t_ds = time.perf_counter()
    train_pairs, val_pairs, ds_stats = build_hard_bilingual_dataset(
        n_train=N_TRAIN, n_val=N_VAL, vocab_size=VOCAB_SIZE, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs):,}, Val={len(val_pairs):,}, V={VOCAB_SIZE} "
        f"(seed={SEED}, {time.perf_counter()-t_ds:.2f}s) | "
        f"avg_src={ds_stats['avg_src_len']:.2f} (max {int(ds_stats['max_src_len'])}), "
        f"avg_tgt={ds_stats['avg_tgt_len']:.2f} (max {int(ds_stats['max_tgt_len'])})",
        flush=True,
    )

    t_sl = time.perf_counter()
    sl_builder, sl_stats = build_shared_shortlist(
        train_pairs, val_pairs, vocab_size=VOCAB_SIZE, top_k=SL_TOP_K, global_top_k=SL_GLOBAL_TOP_K
    )
    val_shortlists: List[torch.Tensor] = []
    for s, _ in val_pairs:
        sl = sl_builder.build_sentence_shortlist(s)
        if 0 not in sl:
            sl = [0] + sl
        val_shortlists.append(torch.tensor(sl, dtype=torch.long))
    print(
        f"[Shortlist] ({time.perf_counter()-t_sl:.2f}s) top_k={SL_TOP_K}, global_top_k={SL_GLOBAL_TOP_K} | "
        f"avg_size={sl_stats.avg_sentence_shortlist_size:.1f}/{VOCAB_SIZE} "
        f"({sl_stats.projection_reduction_ratio:.2f}x proj reduction) | "
        f"token_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%",
        flush=True,
    )

    # 2. Deterministic 2,500-step batch stream shared by both models
    rng = random.Random(SEED)
    indices = list(range(len(train_pairs)))
    train_batches: List[Tuple[torch.Tensor, ...]] = []
    while len(train_batches) < TOTAL_STEPS:
        rng.shuffle(indices)
        for i in range(0, len(indices) - BATCH_SIZE + 1, BATCH_SIZE):
            batch_pairs = [train_pairs[idx] for idx in indices[i : i + BATCH_SIZE]]
            train_batches.append(collate_nmt(batch_pairs, pad_id=0, bos_id=1, eos_id=2))
            if len(train_batches) >= TOTAL_STEPS:
                break

    # 3. Train both models with step-2125 FP32 / W+A STE QAT fork
    models_fp32: Dict[str, DeepThinNMT] = {}
    models_qat: Dict[str, DeepThinNMT] = {}
    model_meta: Dict[str, Dict[str, object]] = {}
    conv_curves: Dict[str, Dict[int, ValMetrics]] = {}
    qat_fp32_final: Dict[str, ValMetrics] = {}

    for dec_type in ("ssru", "ctc"):
        m_fp32, m_qat, meta, curve, m_qat_fp32 = train_and_fork_2500(
            decoder_type=dec_type,
            train_batches=train_batches,
            val_pairs_full=val_pairs,
            total_steps=TOTAL_STEPS,
            fork_step=FORK_STEP,
            inter_eval_steps=INTER_EVAL_STEPS,
            inter_val_size=INTER_VAL_SIZE,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            warmup_steps=WARMUP_STEPS,
            min_lr_ratio=MIN_LR_RATIO,
            grad_clip=GRAD_CLIP,
            ema_decay=EMA_DECAY,
            max_new_tokens=MAX_NEW_TOKENS,
            seed=SEED,
        )
        models_fp32[dec_type] = m_fp32
        models_qat[dec_type] = m_qat
        model_meta[dec_type] = meta
        conv_curves[dec_type] = curve
        qat_fp32_final[dec_type] = m_qat_fp32

    # 4. Final Step-2,500 1,000-sentence Evaluation: FP32 / PTQ INT8 / W+A QAT -> Dynamic INT8
    #    (Full Vocab & Shortlist) + single-thread batch=1 latency (10 warmup + 100 timed)
    print("\n--- Final Step-2,500 Deployment Evaluation (1,000 Val Sentences + 10w/100t Batch=1 Latency) ---", flush=True)
    final_results: Dict[str, Dict[str, ValMetrics]] = {}

    for dec_type in ("ssru", "ctc"):
        label = "1L-SSRU" if dec_type == "ssru" else "1-Step CTC"
        fp32_m = models_fp32[dec_type]
        qat_m = models_qat[dec_type]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ptq_int8_m = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(fp32_m).eval(), {nn.Linear}, dtype=torch.qint8
            )
            qat_int8_m = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(qat_m).eval(), {nn.Linear}, dtype=torch.qint8
            )

        # Reuse FP32 Full-Vocab accuracy already computed on all 1,000 val sentences, just add latency
        fp32_full = copy.deepcopy(conv_curves[dec_type][TOTAL_STEPS])
        fp32_full.mean_ms, fp32_full.p50_ms, fp32_full.tok_per_sec = benchmark_latency_b1(
            fp32_m, val_pairs, val_shortlists=None, max_new_tokens=MAX_NEW_TOKENS, warmup_sents=10, timed_sents=100
        )
        fp32_sl = evaluate_checkpoint(
            fp32_m,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=val_shortlists,
            max_new_tokens=MAX_NEW_TOKENS,
            compute_loss=False,
            measure_latency=True,
            warmup_sents=10,
            timed_sents=100,
        )

        ptq_full = evaluate_checkpoint(
            ptq_int8_m,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=None,
            max_new_tokens=MAX_NEW_TOKENS,
            compute_loss=True,
            measure_latency=True,
            warmup_sents=10,
            timed_sents=100,
        )
        ptq_sl = evaluate_checkpoint(
            ptq_int8_m,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=val_shortlists,
            max_new_tokens=MAX_NEW_TOKENS,
            compute_loss=False,
            measure_latency=True,
            warmup_sents=10,
            timed_sents=100,
        )

        qat_full = evaluate_checkpoint(
            qat_int8_m,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=None,
            max_new_tokens=MAX_NEW_TOKENS,
            compute_loss=True,
            measure_latency=True,
            warmup_sents=10,
            timed_sents=100,
        )
        qat_sl = evaluate_checkpoint(
            qat_int8_m,
            decoder_type=dec_type,
            val_pairs=val_pairs,
            val_shortlists=val_shortlists,
            max_new_tokens=MAX_NEW_TOKENS,
            compute_loss=False,
            measure_latency=True,
            warmup_sents=10,
            timed_sents=100,
        )

        final_results[dec_type] = {
            "fp32_full": fp32_full,
            "fp32_sl": fp32_sl,
            "ptq_full": ptq_full,
            "ptq_sl": ptq_sl,
            "qat_full": qat_full,
            "qat_sl": qat_sl,
        }

        for tag, m in [
            ("FP32 (Full Vocab)", fp32_full),
            ("FP32 (Shortlist)", fp32_sl),
            ("PTQ INT8 (Full Vocab)", ptq_full),
            ("PTQ INT8 (Shortlist)", ptq_sl),
            ("W+A QAT -> INT8 (Full)", qat_full),
            ("W+A QAT -> INT8 (SL)", qat_sl),
        ]:
            loss_s = f"{m.loss:.4f}" if m.loss is not None else "   N/A"
            print(
                f"  [{label:<10} | {tag:<22}] Loss={loss_s} | EM={m.exact_match:6.2f}% | "
                f"1-WER={m.one_minus_wer:6.2f}% | F1={m.token_f1:6.2f}% | "
                f"AdjRep={m.adj_rep_err:.3f}% | LenMAE={m.len_mae:.3f} | "
                f"Mean={m.mean_ms:.2f}ms | P50={m.p50_ms:.2f}ms | {m.tok_per_sec:.1f} tok/s",
                flush=True,
            )

    # 5. Print Summary Markdown Tables
    print("\n" + "=" * 124)
    print("### 1. Model Footprint")
    print("| Model | Unique Params | Est. FP32 (MB) | Est. INT8 (MB) |")
    print("| :--- | ---: | ---: | ---: |")
    for dec_type, label in (("ssru", "1L-SSRU"), ("ctc", "1-Step CTC")):
        meta = model_meta[dec_type]
        print(
            f"| {label} | {meta['unique_params']:,} | {meta['fp32_mb']:.2f} | {meta['int8_mb']:.2f} |"
        )

    print("\n### 2. Convergence Curve (EMA Weights; n=500 at Steps 500..2125, n=1,000 at Step 2500)")
    print("| Model | Step | Eval N | Loss | EM (%) | 1-WER (%) | Token F1 (%) | AdjRep (%) | LenMAE | Elapsed (s) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dec_type, label in (("ssru", "1L-SSRU"), ("ctc", "1-Step CTC")):
        for step in (*INTER_EVAL_STEPS, TOTAL_STEPS):
            m = conv_curves[dec_type][step]
            ev_n = N_VAL if step == TOTAL_STEPS else INTER_VAL_SIZE
            print(
                f"| {label} | {step} | {ev_n} | {m.loss:.4f} | {m.exact_match:.2f} | "
                f"{m.one_minus_wer:.2f} | {m.token_f1:.2f} | {m.adj_rep_err:.3f} | "
                f"{m.len_mae:.3f} | {m.train_time_s:.1f} |"
            )

    print("\n### 3. Final Step-2,500 Deployment Table (1,000 Val Sentences; 1-Thread Batch=1 Latency)")
    print(
        "| Model | Mode | Vocab | Loss | EM (%) | 1-WER (%) | Token F1 (%) | AdjRep (%) | LenMAE | Mean (ms/sent) | P50 (ms/sent) | Throughput (tok/s) |"
    )
    print(
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for dec_type, label in (("ssru", "1L-SSRU"), ("ctc", "1-Step CTC")):
        rows = [
            ("FP32", "Full Vocab", final_results[dec_type]["fp32_full"]),
            ("FP32", "Shortlist", final_results[dec_type]["fp32_sl"]),
            ("PTQ INT8", "Full Vocab", final_results[dec_type]["ptq_full"]),
            ("PTQ INT8", "Shortlist", final_results[dec_type]["ptq_sl"]),
            ("W+A QAT -> Dynamic INT8", "Full Vocab", final_results[dec_type]["qat_full"]),
            ("W+A QAT -> Dynamic INT8", "Shortlist", final_results[dec_type]["qat_sl"]),
        ]
        for mode_name, vocab_name, m in rows:
            loss_s = f"{m.loss:.4f}" if m.loss is not None else "—"
            print(
                f"| {label} | {mode_name} | {vocab_name} | {loss_s} | {m.exact_match:.2f} | "
                f"{m.one_minus_wer:.2f} | {m.token_f1:.2f} | {m.adj_rep_err:.3f} | "
                f"{m.len_mae:.3f} | {m.mean_ms:.2f} | {m.p50_ms:.2f} | {m.tok_per_sec:.1f} |"
            )

    # Save JSON summary alongside script for reproducibility (does not touch any existing repo file)
    out_json = REPO_DIR / "poc_scaleup_ssru_ctc_results.json"
    payload = {
        "dataset_stats": ds_stats,
        "shortlist_stats": {
            "avg_size": sl_stats.avg_sentence_shortlist_size,
            "proj_reduction": sl_stats.projection_reduction_ratio,
            "token_cov_pct": sl_stats.token_coverage_pct,
            "sent_full_cov_pct": sl_stats.sentence_full_coverage_pct,
        },
        "model_meta": model_meta,
        "convergence": {
            dec: {str(s): asdict(m) for s, m in curve.items()}
            for dec, curve in conv_curves.items()
        },
        "qat_fp32_final": {dec: asdict(m) for dec, m in qat_fp32_final.items()},
        "final_2500": {
            dec: {k: asdict(m) for k, m in res.items()}
            for dec, res in final_results.items()
        },
        "total_wall_time_s": time.perf_counter() - t_wall0,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Total wall time: {time.perf_counter() - t_wall0:.1f}s | Saved JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
