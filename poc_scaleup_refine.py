#!/usr/bin/env python3
"""
Scale-Up Sandbox Tournament (Part 2):
  1. 2-Step CTC-Refine (Full 6L Enc, share_enc_layers=False)
  2. 2-Step CTC-Refine (Shared 6L Enc, share_enc_layers=True)

Uses production `model.py` (`DeepThinNMT`, `NMTConfig`, `count_unique_parameters`,
`estimate_model_size`), production `train.py` (`ModelEMA`, `get_refine_loss_weight`),
and shared benchmark `poc_scaleup_data.py` (V=1,024, 25,000 train / 1,000 val, seed=42).

Scope: Standalone script (`poc_scaleup_refine.py`). Does NOT modify any existing repo files.
"""

from __future__ import annotations

import os

# Single-threaded CPU execution pinned before importing torch/numpy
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

from model import (
    DeepThinNMT,
    NMTConfig,
    QATLinear,
    count_unique_parameters,
    estimate_model_size,
)
from poc_scaleup_data import build_hard_bilingual_dataset, build_shared_shortlist
from train import ModelEMA, get_refine_loss_weight


# ---------------------------------------------------------------------------
# 1. Utilities: Collation, Metrics, LR Schedule, Quantization, Cloning
# ---------------------------------------------------------------------------

def collate_pairs(
    pairs: Sequence[Tuple[List[int], List[int]]],
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = len(pairs)
    max_s = max(len(s) for s, _ in pairs)
    max_t = max(len(t) for _, t in pairs)
    src = torch.full((bs, max_s), pad_id, dtype=torch.long)
    tgt = torch.full((bs, max_t), pad_id, dtype=torch.long)
    src_lens = torch.zeros(bs, dtype=torch.long)
    tgt_lens = torch.zeros(bs, dtype=torch.long)
    for i, (s, t) in enumerate(pairs):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        src_lens[i] = len(s)
        tgt_lens[i] = len(t)
    src_mask = src.ne(pad_id)
    return src, src_mask, tgt, src_lens, tgt_lens


def levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def count_adjacent_repeats(seq: Sequence[int]) -> int:
    if len(seq) < 2:
        return 0
    return sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def count_linear_types(model: nn.Module) -> Tuple[int, int, int]:
    """Return unique module counts of (plain_fp32_linear, qat_linear, dynamic_int8_linear)."""
    n_plain = 0
    n_qat = 0
    n_int8 = 0
    qdyn_cls = torch.ao.nn.quantized.dynamic.Linear
    seen = set()
    for mod in model.modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        if isinstance(mod, qdyn_cls):
            n_int8 += 1
        elif isinstance(mod, QATLinear):
            n_qat += 1
        elif type(mod) is nn.Linear:
            n_plain += 1
    return n_plain, n_qat, n_int8


def quantize_dynamic_int8(fp32_model: nn.Module) -> nn.Module:
    base = copy.deepcopy(fp32_model).to("cpu").eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(base, {nn.Linear}, dtype=torch.qint8)
    return q_model.eval()


def clone_checkpoint(
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA,
    lr: float,
) -> Tuple[DeepThinNMT, torch.optim.AdamW, ModelEMA]:
    """Deep-copy model + AdamW optimizer + ModelEMA state while preserving tied weights."""
    m_copy = copy.deepcopy(model).to("cpu")
    assert m_copy.lm_head.weight is m_copy.embed.weight, "Weight tying broken on checkpoint clone!"
    opt_copy = torch.optim.AdamW(m_copy.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    opt_copy.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    ema_copy = ModelEMA(m_copy, decay=ema.decay)
    ema_copy.load_state_dict(copy.deepcopy(ema.state_dict()), device=torch.device("cpu"))
    return m_copy, opt_copy, ema_copy


def make_ema_eval_model(model: DeepThinNMT, ema: ModelEMA) -> DeepThinNMT:
    """Return an eval-mode deep copy of `model` with EMA shadow weights permanently applied."""
    m_eval = copy.deepcopy(model).to("cpu")
    ema.apply_shadow(m_eval)
    ema.backup = {}
    m_eval.eval()
    return m_eval


# ---------------------------------------------------------------------------
# 2. Evaluation: Full Vocab & Shortlist
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    loss1: float
    loss2: float
    f1_s1: float
    f1_s2: float
    em_s1: float
    em_s2: float
    edit_acc_s1: float  # 1 - WER (%)
    edit_acc_s2: float  # 1 - WER (%)
    adj_rep_err_s1: float
    adj_rep_err_s2: float
    len_mae_s1: float
    len_mae_s2: float
    s2_top1_agree: float = 100.0


def _init_acc() -> Dict[str, int]:
    return {
        "tp": 0,
        "pred_tot": 0,
        "gold_tot": 0,
        "em": 0,
        "edit_dist": 0,
        "excess_adj_rep": 0,
        "len_abs_err": 0,
    }


def _update_acc(acc: Dict[str, int], pred: List[int], gold: List[int], gold_c: Counter, gold_adj: int) -> None:
    pred_c = Counter(pred)
    tp = sum((pred_c & gold_c).values())
    acc["tp"] += tp
    acc["pred_tot"] += len(pred)
    acc["gold_tot"] += len(gold)
    if pred == gold:
        acc["em"] += 1
    acc["edit_dist"] += levenshtein_distance(pred, gold)
    pred_adj = count_adjacent_repeats(pred)
    acc["excess_adj_rep"] += max(0, pred_adj - gold_adj)
    acc["len_abs_err"] += abs(len(pred) - len(gold))


def _finalize_acc(acc: Dict[str, int], n_samples: int) -> Tuple[float, float, float, float, float]:
    prec = acc["tp"] / max(1, acc["pred_tot"])
    rec = acc["tp"] / max(1, acc["gold_tot"])
    f1 = (2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0
    em = (acc["em"] / max(1, n_samples)) * 100.0
    edit_acc = (1.0 - acc["edit_dist"] / max(1, acc["gold_tot"])) * 100.0
    adj_rep_err = (acc["excess_adj_rep"] / max(1, acc["gold_tot"])) * 100.0
    len_mae = acc["len_abs_err"] / max(1, n_samples)
    return f1, em, edit_acc, adj_rep_err, len_mae


@torch.inference_mode()
def evaluate_full_vocab(
    model: DeepThinNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    ref_s2_argmax: Optional[Sequence[torch.Tensor]] = None,
    collect_s2_argmax: bool = False,
    batch_size: int = 64,
) -> Tuple[EvalResult, Optional[List[torch.Tensor]]]:
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    n_samples = 0
    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s2_top1_match = 0
    s2_tok_cnt = 0
    collected: Optional[List[torch.Tensor]] = [] if collect_s2_argmax else None
    global_idx = 0

    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        src, src_mask, tgt, src_lens, tgt_lens = collate_pairs(batch, pad_id=model.cfg.pad_id)
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * model.cfg.ctc_upsample
        lp1 = F.log_softmax(logits1.float(), dim=-1)
        lp2 = F.log_softmax(logits2.float(), dim=-1)
        l1 = ctc_loss_fn(lp1.transpose(0, 1), tgt, in_lens, tgt_lens).item()
        l2 = ctc_loss_fn(lp2.transpose(0, 1), tgt, in_lens, tgt_lens).item()

        bs = len(batch)
        total_loss1 += l1 * bs
        total_loss2 += l2 * bs
        n_samples += bs

        raw1 = logits1.argmax(dim=-1)
        raw2 = logits2.argmax(dim=-1)

        for i, (_, gold) in enumerate(batch):
            valid_up = int(in_lens[i].item())
            r2_i = raw2[i, :valid_up]

            if collected is not None:
                collected.append(r2_i.clone())

            if ref_s2_argmax is not None:
                s2_top1_match += int((r2_i == ref_s2_argmax[global_idx]).sum().item())
                s2_tok_cnt += valid_up

            p1 = DeepThinNMT.ctc_collapse(raw1[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            p2 = DeepThinNMT.ctc_collapse(r2_i.tolist(), blank_id=model.cfg.pad_id)
            gold_c = Counter(gold)
            gold_adj = count_adjacent_repeats(gold)
            _update_acc(s1_acc, p1, gold, gold_c, gold_adj)
            _update_acc(s2_acc, p2, gold, gold_c, gold_adj)
            global_idx += 1

    f1_1, em_1, ed_1, rep_1, mae_1 = _finalize_acc(s1_acc, n_samples)
    f1_2, em_2, ed_2, rep_2, mae_2 = _finalize_acc(s2_acc, n_samples)
    res = EvalResult(
        loss1=total_loss1 / max(1, n_samples),
        loss2=total_loss2 / max(1, n_samples),
        f1_s1=f1_1,
        f1_s2=f1_2,
        em_s1=em_1,
        em_s2=em_2,
        edit_acc_s1=ed_1,
        edit_acc_s2=ed_2,
        adj_rep_err_s1=rep_1,
        adj_rep_err_s2=rep_2,
        len_mae_s1=mae_1,
        len_mae_s2=mae_2,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_s2_argmax is not None else 100.0,
    )
    return res, collected


@torch.inference_mode()
def evaluate_shortlist(
    model: DeepThinNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    shortlists: Sequence[torch.Tensor],
    ref_sl_s2_argmax: Optional[Sequence[torch.Tensor]] = None,
    collect_s2_argmax: bool = False,
) -> Tuple[EvalResult, Optional[List[torch.Tensor]]]:
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    loss_samples = 0
    n_samples = len(val_pairs)
    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s2_top1_match = 0
    s2_tok_cnt = 0
    collected: Optional[List[torch.Tensor]] = [] if collect_s2_argmax else None

    for idx, ((src_seq, gold), sl_tensor) in enumerate(zip(val_pairs, shortlists)):
        src_ids = torch.tensor([src_seq], dtype=torch.long)
        enc_out = model.encode(src_ids, src_mask=None)
        sl_ids, sl_w = model._prepare_shortlist(sl_tensor, ensure_blank=True)
        assert sl_ids is not None and sl_w is not None

        h1, _ = model._ctc_step1_hidden(enc_out, src_mask=None)
        logits1 = F.linear(h1, sl_w)
        draft_emb = model._ctc_refine_feedback_emb(logits1, shortlist_w=sl_w)

        h2 = model.refine_fuse(torch.cat([h1, draft_emb], dim=-1))
        rope = model._get_rope(h2.size(1), h2.device)
        for layer in model.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        h2_norm = model.refine_norm(h2)
        logits2 = F.linear(h2_norm, sl_w)

        l1_i = logits1[0].float()
        l2_i = logits2[0].float()
        r2_rel = l2_i.argmax(dim=-1)
        if collected is not None:
            collected.append(r2_rel.clone())

        sl_list = sl_ids.tolist()
        assert sl_list[0] == model.cfg.pad_id, f"Expected blank_id={model.cfg.pad_id} at index 0, got {sl_list[0]}"
        tok_to_rel = {t: r for r, t in enumerate(sl_list)}
        if all(t in tok_to_rel for t in gold):
            remapped_tgt = torch.tensor([[tok_to_rel[t] for t in gold]], dtype=torch.long)
            in_lens = torch.tensor([l1_i.size(0)], dtype=torch.long)
            tgt_lens = torch.tensor([len(gold)], dtype=torch.long)
            lp1 = F.log_softmax(l1_i, dim=-1).unsqueeze(1)
            lp2 = F.log_softmax(l2_i, dim=-1).unsqueeze(1)
            total_loss1 += ctc_loss_fn(lp1, remapped_tgt, in_lens, tgt_lens).item()
            total_loss2 += ctc_loss_fn(lp2, remapped_tgt, in_lens, tgt_lens).item()
            loss_samples += 1

        if ref_sl_s2_argmax is not None:
            s2_top1_match += int((r2_rel == ref_sl_s2_argmax[idx]).sum().item())
            s2_tok_cnt += l2_i.size(0)

        raw1 = sl_ids[l1_i.argmax(dim=-1)].tolist()
        raw2 = sl_ids[r2_rel].tolist()
        p1 = DeepThinNMT.ctc_collapse(raw1, blank_id=model.cfg.pad_id)
        p2 = DeepThinNMT.ctc_collapse(raw2, blank_id=model.cfg.pad_id)

        gold_c = Counter(gold)
        gold_adj = count_adjacent_repeats(gold)
        _update_acc(s1_acc, p1, gold, gold_c, gold_adj)
        _update_acc(s2_acc, p2, gold, gold_c, gold_adj)

    f1_1, em_1, ed_1, rep_1, mae_1 = _finalize_acc(s1_acc, n_samples)
    f1_2, em_2, ed_2, rep_2, mae_2 = _finalize_acc(s2_acc, n_samples)
    res = EvalResult(
        loss1=total_loss1 / max(1, loss_samples),
        loss2=total_loss2 / max(1, loss_samples),
        f1_s1=f1_1,
        f1_s2=f1_2,
        em_s1=em_1,
        em_s2=em_2,
        edit_acc_s1=ed_1,
        edit_acc_s2=ed_2,
        adj_rep_err_s1=rep_1,
        adj_rep_err_s2=rep_2,
        len_mae_s1=mae_1,
        len_mae_s2=mae_2,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_sl_s2_argmax is not None else 100.0,
    )
    return res, collected


# ---------------------------------------------------------------------------
# 3. Training Runner (with EMA + Refine Loss Warmup)
# ---------------------------------------------------------------------------

def run_training_steps(
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA,
    train_batches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    start_step: int,
    end_step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
    refine_loss_weight: float,
    refine_loss_warmup_ratio: float,
    val_pairs_intermediate: Sequence[Tuple[List[int], List[int]]],
    val_pairs_final: Sequence[Tuple[List[int], List[int]]],
    log_steps: Sequence[int] = (),
) -> Tuple[List[Dict[str, float]], float]:
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, reduction="mean", zero_infinity=True)
    log_set = set(log_steps)
    logs: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    model.train()

    for step in range(start_step, end_step + 1):
        cur_lr = get_lr(step, total_steps, base_lr, warmup_steps, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        cur_w2 = get_refine_loss_weight(step - 1, total_steps, refine_loss_weight, refine_loss_warmup_ratio)

        src, src_mask, tgt, src_lens, tgt_lens = train_batches[step - 1]
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * model.cfg.ctc_upsample
        l1 = ctc_loss_fn(F.log_softmax(logits1.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        l2 = ctc_loss_fn(F.log_softmax(logits2.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        loss = l1 + cur_w2 * l2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)

        if step in log_set:
            eval_subset = val_pairs_final if step == total_steps else val_pairs_intermediate
            ema.apply_shadow(model)
            eval_res, _ = evaluate_full_vocab(model, eval_subset, ref_s2_argmax=None)
            ema.restore(model)
            elapsed = time.perf_counter() - t0
            logs.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "w2": cur_w2,
                    "n_val": len(eval_subset),
                    "l1_ctc": eval_res.loss1,
                    "l2_ctc": eval_res.loss2,
                    "em_s1": eval_res.em_s1,
                    "em_s2": eval_res.em_s2,
                    "edit_acc_s1": eval_res.edit_acc_s1,
                    "edit_acc_s2": eval_res.edit_acc_s2,
                    "f1_s2": eval_res.f1_s2,
                    "adj_rep_err_s2": eval_res.adj_rep_err_s2,
                    "len_mae_s2": eval_res.len_mae_s2,
                    "elapsed_s": elapsed,
                }
            )
            print(
                f"  [Step {step:4d}/{total_steps} | val={len(eval_subset)}] lr={cur_lr:.6f} w2={cur_w2:.3f} | "
                f"L1={eval_res.loss1:.4f} L2={eval_res.loss2:.4f} | "
                f"S1/S2 EM={eval_res.em_s1:5.2f}%/{eval_res.em_s2:5.2f}% | "
                f"S2 1-WER={eval_res.edit_acc_s2:6.2f}% | F1={eval_res.f1_s2:6.2f}% | "
                f"AdjRep={eval_res.adj_rep_err_s2:.3f}% | LenMAE={eval_res.len_mae_s2:.3f} ({elapsed:.1f}s)",
                flush=True,
            )
            model.train()

    elapsed_total = time.perf_counter() - t0
    model.eval()
    return logs, elapsed_total


# ---------------------------------------------------------------------------
# 4. Real Batch=1 CPU Latency Benchmark via `model.translate_greedy`
# ---------------------------------------------------------------------------

@dataclass
class LatencyMetrics:
    label: str
    enc_mean_ms: float
    dec_mean_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    avg_out_toks: float
    tok_per_sec: float


@torch.inference_mode()
def benchmark_translate_greedy(
    model: DeepThinNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    shortlists: Optional[Sequence[torch.Tensor]],
    label: str,
    warmup_n: int = 10,
    timed_n: int = 100,
) -> LatencyMetrics:
    model.eval()
    n_eval = min(timed_n, len(val_pairs))
    src_tensors = [torch.tensor([s], dtype=torch.long) for s, _ in val_pairs[:n_eval]]

    # Warmup
    for i in range(min(warmup_n, len(src_tensors))):
        sl = shortlists[i] if shortlists is not None else None
        model.translate_greedy(src_tensors[i], shortlist_ids=sl)

    enc_ms_list: List[float] = []
    dec_ms_list: List[float] = []
    tot_ms_list: List[float] = []
    total_out_toks = 0

    for i, src_t in enumerate(src_tensors):
        sl = shortlists[i] if shortlists is not None else None
        t0 = time.perf_counter()
        out_toks, t_enc, t_dec = model.translate_greedy(src_t, shortlist_ids=sl)
        t_tot = time.perf_counter() - t0
        enc_ms_list.append(t_enc * 1000.0)
        dec_ms_list.append(t_dec * 1000.0)
        tot_ms_list.append(t_tot * 1000.0)
        total_out_toks += len(out_toks)

    total_time_s = sum(tot_ms_list) / 1000.0
    mean_ms = float(np.mean(tot_ms_list))
    p50_ms = float(np.percentile(tot_ms_list, 50))
    p95_ms = float(np.percentile(tot_ms_list, 95))
    avg_out_toks = total_out_toks / max(1, len(src_tensors))
    tok_per_sec = total_out_toks / max(1e-9, total_time_s)

    return LatencyMetrics(
        label=label,
        enc_mean_ms=float(np.mean(enc_ms_list)),
        dec_mean_ms=float(np.mean(dec_ms_list)),
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        avg_out_toks=avg_out_toks,
        tok_per_sec=tok_per_sec,
    )


# ---------------------------------------------------------------------------
# 5. Per-Model Runner
# ---------------------------------------------------------------------------

def run_single_model(
    model_name: str,
    share_enc_layers: bool,
    train_batches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    val_shortlists: Sequence[torch.Tensor],
    sl_avg_size: float,
    seed: int = 42,
    total_steps: int = 2500,
    branch_step: int = 2125,
    lr: float = 3e-3,
    warmup_steps: int = 150,
    min_lr_ratio: float = 0.05,
    ema_decay: float = 0.995,
    refine_loss_weight: float = 0.5,
    refine_loss_warmup_ratio: float = 0.30,
) -> Dict[str, object]:
    print("\n" + "=" * 116, flush=True)
    print(f"MODEL: {model_name} (share_enc_layers={share_enc_layers})", flush=True)
    print("=" * 116, flush=True)

    cfg = NMTConfig(
        decoder_type="ctc_refine",
        share_enc_layers=share_enc_layers,
        ctc_refine_topk=4,
        ctc_refine_layers=1,
        vocab_size=1024,
        d_model=160,
        n_heads=4,
        d_ff=320,
        enc_layers=6,
        dec_layers=1,
        ctc_upsample=2,
        dropout=0.05,
    )

    torch.manual_seed(seed)
    trunk_model = DeepThinNMT(cfg)
    size_info = estimate_model_size(trunk_model)
    n_plain_base, _, _ = count_linear_types(trunk_model)
    unique_params = count_unique_parameters(trunk_model)

    print(
        f"[Model] {model_name} | unique_params={unique_params:,} | "
        f"FP32={size_info['fp32_mb']:.2f} MB | Est. INT8={size_info['int8_mb']:.2f} MB | "
        f"unique_linear_layers={n_plain_base}",
        flush=True,
    )

    trunk_opt = torch.optim.AdamW(trunk_model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    trunk_ema = ModelEMA(trunk_model, decay=ema_decay)

    val_500 = val_pairs[:500]

    # Phase 1: Shared FP32 Trunk (steps 1..2125)
    print(f"\n[Phase 1] Training Shared FP32 Trunk (steps 1..{branch_step})...", flush=True)
    trunk_logs, trunk_time = run_training_steps(
        model=trunk_model,
        optimizer=trunk_opt,
        ema=trunk_ema,
        train_batches=train_batches,
        start_step=1,
        end_step=branch_step,
        total_steps=total_steps,
        base_lr=lr,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        refine_loss_weight=refine_loss_weight,
        refine_loss_warmup_ratio=refine_loss_warmup_ratio,
        val_pairs_intermediate=val_500,
        val_pairs_final=val_pairs,
        log_steps=(500, 1000, 1500, branch_step),
    )
    print(f"  Done Shared FP32 Trunk in {trunk_time:.1f}s", flush=True)

    # Phase 2 - Branch 1: FP32 (steps 2126..2500)
    print(f"\n[Phase 2 - Branch FP32] Continuing FP32 (steps {branch_step + 1}..{total_steps})...", flush=True)
    fp32_model, fp32_opt, fp32_ema = clone_checkpoint(trunk_model, trunk_opt, trunk_ema, lr=lr)
    fp32_branch_logs, fp32_branch_time = run_training_steps(
        model=fp32_model,
        optimizer=fp32_opt,
        ema=fp32_ema,
        train_batches=train_batches,
        start_step=branch_step + 1,
        end_step=total_steps,
        total_steps=total_steps,
        base_lr=lr,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        refine_loss_weight=refine_loss_weight,
        refine_loss_warmup_ratio=refine_loss_warmup_ratio,
        val_pairs_intermediate=val_500,
        val_pairs_final=val_pairs,
        log_steps=(total_steps,),
    )
    print(f"  Done Branch FP32 in {fp32_branch_time:.1f}s", flush=True)

    # Phase 2 - Branch 2: W+A STE QAT (steps 2126..2500)
    print(
        f"\n[Phase 2 - Branch W+A QAT] enable_qat(True, quantize_activations=True) "
        f"(steps {branch_step + 1}..{total_steps})...",
        flush=True,
    )
    qat_model, qat_opt, qat_ema = clone_checkpoint(trunk_model, trunk_opt, trunk_ema, lr=lr)
    qat_opt_pids = {id(p) for pg in qat_opt.param_groups for p in pg["params"]}
    n_wrapped = qat_model.enable_qat(True, quantize_activations=True)
    assert n_wrapped == n_plain_base, f"Expected {n_plain_base} wrapped, got {n_wrapped}"
    assert {id(p) for p in qat_model.parameters()} == qat_opt_pids, "AdamW param identity broken after enable_qat!"
    qat_branch_logs, qat_branch_time = run_training_steps(
        model=qat_model,
        optimizer=qat_opt,
        ema=qat_ema,
        train_batches=train_batches,
        start_step=branch_step + 1,
        end_step=total_steps,
        total_steps=total_steps,
        base_lr=lr,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        refine_loss_weight=refine_loss_weight,
        refine_loss_warmup_ratio=refine_loss_warmup_ratio,
        val_pairs_intermediate=val_500,
        val_pairs_final=val_pairs,
        log_steps=(total_steps,),
    )
    print(f"  Done Branch W+A QAT in {qat_branch_time:.1f}s", flush=True)

    # Apply EMA permanently to exported copies & quantize to Dynamic INT8
    fp32_ema_model = make_ema_eval_model(fp32_model, fp32_ema)
    qat_ema_unwrapped = make_ema_eval_model(qat_model, qat_ema)
    n_unwrapped = qat_ema_unwrapped.unwrap_qat()
    assert n_unwrapped == n_plain_base, f"Expected {n_plain_base} unwrapped, got {n_unwrapped}"
    assert count_linear_types(qat_ema_unwrapped) == (n_plain_base, 0, 0), "Unwrap left QATLinear layers!"

    ptq_int8_model = quantize_dynamic_int8(fp32_ema_model)
    qat_int8_model = quantize_dynamic_int8(qat_ema_unwrapped)
    assert count_linear_types(ptq_int8_model) == (0, 0, n_plain_base), "PTQ INT8 quantization incomplete!"
    assert count_linear_types(qat_int8_model) == (0, 0, n_plain_base), "QAT INT8 quantization incomplete!"
    print(
        f"[Export Verified] EMA applied | unique Linear={n_plain_base} -> QAT Wrapped={n_wrapped} -> "
        f"Unwrapped={n_unwrapped} -> Dynamic INT8={n_plain_base} (100% quantized)",
        flush=True,
    )

    # Phase 3: Full 1,000-sentence Validation Evaluation (Full Vocab & Shortlist)
    print("\n[Phase 3] Evaluating Step-2,500 EMA models on all 1,000 held-out val sentences...", flush=True)
    res_fp32_full, ref_full_s2 = evaluate_full_vocab(fp32_ema_model, val_pairs, collect_s2_argmax=True)
    res_ptq_full, _ = evaluate_full_vocab(ptq_int8_model, val_pairs, ref_s2_argmax=ref_full_s2)
    res_qat_int8_full, _ = evaluate_full_vocab(qat_int8_model, val_pairs, ref_s2_argmax=ref_full_s2)

    res_fp32_sl, ref_sl_s2 = evaluate_shortlist(fp32_ema_model, val_pairs, val_shortlists, collect_s2_argmax=True)
    res_ptq_sl, _ = evaluate_shortlist(ptq_int8_model, val_pairs, val_shortlists, ref_sl_s2_argmax=ref_sl_s2)
    res_qat_int8_sl, _ = evaluate_shortlist(qat_int8_model, val_pairs, val_shortlists, ref_sl_s2_argmax=ref_sl_s2)

    # Phase 4: Single-thread batch=1 CPU latency (10 warmup + 100 timed)
    print("[Phase 4] Benchmarking single-thread batch=1 CPU latency (10 warmup + 100 timed)...", flush=True)
    lat_fp32_full = benchmark_translate_greedy(fp32_ema_model, val_pairs, None, "FP32 (Full Vocab)", warmup_n=10, timed_n=100)
    lat_fp32_sl = benchmark_translate_greedy(fp32_ema_model, val_pairs, val_shortlists, "FP32 (Shortlist)", warmup_n=10, timed_n=100)
    lat_ptq_full = benchmark_translate_greedy(ptq_int8_model, val_pairs, None, "PTQ Dynamic INT8 (Full Vocab)", warmup_n=10, timed_n=100)
    lat_ptq_sl = benchmark_translate_greedy(ptq_int8_model, val_pairs, val_shortlists, "PTQ Dynamic INT8 (Shortlist)", warmup_n=10, timed_n=100)
    lat_qat_full = benchmark_translate_greedy(qat_int8_model, val_pairs, None, "W+A QAT -> Dynamic INT8 (Full Vocab)", warmup_n=10, timed_n=100)
    lat_qat_sl = benchmark_translate_greedy(qat_int8_model, val_pairs, val_shortlists, "W+A QAT -> Dynamic INT8 (Shortlist)", warmup_n=10, timed_n=100)

    # Print per-model tables
    print(f"\n### Convergence Curve — {model_name} (EMA shadow weights; 500 val @ 500..2125, 1,000 val @ 2500)")
    print("| Step | Branch | L1 CTC | L2 CTC | S1 EM (%) | S2 EM (%) | S2 1-WER (%) | S2 Token F1 (%) | S2 AdjRep (%) | S2 LenMAE | Elapsed (s) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in trunk_logs:
        print(
            f"| {int(row['step']):,} | Shared FP32 Trunk | {row['l1_ctc']:.4f} | {row['l2_ctc']:.4f} | "
            f"{row['em_s1']:.2f}% | {row['em_s2']:.2f}% | {row['edit_acc_s2']:.2f}% | {row['f1_s2']:.2f}% | "
            f"{row['adj_rep_err_s2']:.3f}% | {row['len_mae_s2']:.3f} | {row['elapsed_s']:.1f} |"
        )
    for bname, blist in (("Branch FP32", fp32_branch_logs), ("Branch W+A QAT", qat_branch_logs)):
        row = blist[-1]
        print(
            f"| {int(row['step']):,} | {bname} | {row['l1_ctc']:.4f} | {row['l2_ctc']:.4f} | "
            f"{row['em_s1']:.2f}% | {row['em_s2']:.2f}% | {row['edit_acc_s2']:.2f}% | {row['f1_s2']:.2f}% | "
            f"{row['adj_rep_err_s2']:.3f}% | {row['len_mae_s2']:.3f} | {trunk_time + row['elapsed_s']:.1f} |"
        )

    print(f"\n### Step-2,500 Final Evaluation (1,000 Val Sentences) & Batch=1 Latency — {model_name}")
    print("| Regime | Decoding | L1 CTC | L2 CTC | S1 EM (%) | S2 EM (%) | S2 1-WER (%) | S2 F1 (%) | S2 AdjRep (%) | S2 LenMAE | Top-1 Agree (%) | ms/sent | P50 (ms) | tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    final_rows = [
        ("FP32", "Full Vocab (V=1024)", res_fp32_full, lat_fp32_full),
        ("PTQ Dynamic INT8", "Full Vocab (V=1024)", res_ptq_full, lat_ptq_full),
        ("W+A QAT -> Dynamic INT8", "Full Vocab (V=1024)", res_qat_int8_full, lat_qat_full),
        ("FP32", f"Shortlist (avg {sl_avg_size:.1f})", res_fp32_sl, lat_fp32_sl),
        ("PTQ Dynamic INT8", f"Shortlist (avg {sl_avg_size:.1f})", res_ptq_sl, lat_ptq_sl),
        ("W+A QAT -> Dynamic INT8", f"Shortlist (avg {sl_avg_size:.1f})", res_qat_int8_sl, lat_qat_sl),
    ]
    for regime, dec_mode, r, lm in final_rows:
        print(
            f"| {regime} | {dec_mode} | {r.loss1:.4f} | {r.loss2:.4f} | "
            f"{r.em_s1:.2f}% | {r.em_s2:.2f}% | {r.edit_acc_s2:.2f}% | {r.f1_s2:.2f}% | "
            f"{r.adj_rep_err_s2:.3f}% | {r.len_mae_s2:.3f} | {r.s2_top1_agree:.2f}% | "
            f"{lm.mean_ms:.3f} | {lm.p50_ms:.3f} | {lm.tok_per_sec:,.1f} |"
        )

    return {
        "model_name": model_name,
        "share_enc_layers": share_enc_layers,
        "unique_params": unique_params,
        "int8_mb": size_info["int8_mb"],
        "fp32_mb": size_info["fp32_mb"],
        "trunk_time": trunk_time,
        "fp32_branch_time": fp32_branch_time,
        "qat_branch_time": qat_branch_time,
    }


# ---------------------------------------------------------------------------
# 6. Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(1)

    SEED = 42
    N_TRAIN = 25000
    N_VAL = 1000
    VOCAB_SIZE = 1024
    TOTAL_STEPS = 2500
    BRANCH_STEP = 2125  # 85% shared FP32 trunk; 15% (375 steps) branches
    BATCH_SIZE = 32
    LR = 3e-3
    WARMUP_STEPS = 150
    MIN_LR_RATIO = 0.05
    EMA_DECAY = 0.995
    REFINE_LOSS_WEIGHT = 0.5
    REFINE_LOSS_WARMUP_RATIO = 0.30

    print("=" * 116, flush=True)
    print("Scale-Up Sandbox Tournament (Part 2): 2-Step CTC-Refine (Full 6L Enc vs Shared 6L Enc)")
    print("=" * 116, flush=True)
    print(
        f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | "
        f"threads={torch.get_num_threads()} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}",
        flush=True,
    )

    # 1. Shared hard bilingual dataset
    train_pairs, val_pairs, ds_stats = build_hard_bilingual_dataset(
        n_train=N_TRAIN, n_val=N_VAL, vocab_size=VOCAB_SIZE, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs):,}, Val={len(val_pairs):,}, V={VOCAB_SIZE} | "
        f"val avg_src_len={ds_stats['avg_src_len']:.2f} (max {int(ds_stats['max_src_len'])}), "
        f"avg_tgt_len={ds_stats['avg_tgt_len']:.2f} (max {int(ds_stats['max_tgt_len'])})",
        flush=True,
    )

    # 2. Shared lexical shortlist
    sl_builder, sl_stats = build_shared_shortlist(
        train_pairs, val_pairs, vocab_size=VOCAB_SIZE, top_k=16, global_top_k=32
    )
    val_shortlists = [
        torch.tensor(sl_builder.build_sentence_shortlist(s), dtype=torch.long)
        for s, _ in val_pairs
    ]
    assert all(0 in sl.tolist() for sl in val_shortlists), "blank_id=0 missing from shortlist!"
    print(
        f"[Shortlist] top_k=16, global_top_k=32, scoring=pmi_cond | "
        f"avg_size={sl_stats.avg_sentence_shortlist_size:.1f}/{VOCAB_SIZE} "
        f"({sl_stats.projection_reduction_ratio:.2f}x proj reduction) | "
        f"tok_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%",
        flush=True,
    )

    # 3. Deterministic 2,500-step batch stream (shared identically by both models)
    rng = random.Random(SEED)
    indices = list(range(len(train_pairs)))
    train_batches = []
    while len(train_batches) < TOTAL_STEPS:
        rng.shuffle(indices)
        for i in range(0, len(indices) - BATCH_SIZE + 1, BATCH_SIZE):
            batch_pairs = [train_pairs[idx] for idx in indices[i : i + BATCH_SIZE]]
            train_batches.append(collate_pairs(batch_pairs, pad_id=0))
            if len(train_batches) >= TOTAL_STEPS:
                break

    print(
        f"[Schedule] total_steps={TOTAL_STEPS}, branch_step={BRANCH_STEP} (85%/15%), bs={BATCH_SIZE}, "
        f"lr={LR}, warmup={WARMUP_STEPS}, min_lr_ratio={MIN_LR_RATIO}, ema_decay={EMA_DECAY}, "
        f"refine_w={REFINE_LOSS_WEIGHT}, refine_warmup={REFINE_LOSS_WARMUP_RATIO}",
        flush=True,
    )

    t_all = time.perf_counter()
    summaries = []
    for name, share_enc in (
        ("2-Step CTC-Refine (Full 6L Enc)", False),
        ("2-Step CTC-Refine (Shared 6L Enc)", True),
    ):
        summaries.append(
            run_single_model(
                model_name=name,
                share_enc_layers=share_enc,
                train_batches=train_batches,
                val_pairs=val_pairs,
                val_shortlists=val_shortlists,
                sl_avg_size=sl_stats.avg_sentence_shortlist_size,
                seed=SEED,
                total_steps=TOTAL_STEPS,
                branch_step=BRANCH_STEP,
                lr=LR,
                warmup_steps=WARMUP_STEPS,
                min_lr_ratio=MIN_LR_RATIO,
                ema_decay=EMA_DECAY,
                refine_loss_weight=REFINE_LOSS_WEIGHT,
                refine_loss_warmup_ratio=REFINE_LOSS_WARMUP_RATIO,
            )
        )

    total_wall = time.perf_counter() - t_all
    print("\n" + "=" * 116, flush=True)
    print(f"[ALL DONE] Total wall time for both models: {total_wall:.1f}s ({total_wall / 60.0:.2f} min)", flush=True)
    for s in summaries:
        print(
            f"  - {s['model_name']}: params={s['unique_params']:,}, Est. INT8={s['int8_mb']:.2f} MB | "
            f"trunk={s['trunk_time']:.1f}s, fp32_tail={s['fp32_branch_time']:.1f}s, qat_tail={s['qat_branch_time']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
