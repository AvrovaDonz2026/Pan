#!/usr/bin/env python3
"""
3,000-Step Controlled CPU PoC: `h1.detach()` fix for Step-2 gradient interference
in 2-Step CTC-Refine (B-det, ctc_refine_topk=4).

Identical to `poc_tournament_3k_refine.py` in dataset, hyperparameters, LR schedule,
shortlist, late 15% W+A STE QAT branch at step 2,550, and evaluation/latency benchmark,
EXCEPT `forward_ctc_refine` detaches `h1` before `refine_fuse`:
    h2 = self.refine_fuse(torch.cat([h1.detach(), draft_emb], dim=-1))

Scope: Standalone script (`poc_refine_fix_detach.py`). Does NOT modify any repo files.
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

from model import DeepThinNMT, NMTConfig, QATLinear, count_unique_parameters
from poc_refine_feedback import (
    build_synthetic_translation_dataset,
    collate_pairs,
    count_adjacent_repeats,
    levenshtein_distance,
)
from shortlist_and_quant import LexicalShortlistBuilder


# ---------------------------------------------------------------------------
# 0. Subclass with ONLY the `h1.detach()` change in `forward_ctc_refine`
# ---------------------------------------------------------------------------

class DeepThinNMTDetachH1(DeepThinNMT):
    """
    Production DeepThinNMT subclass that detaches `h1` before `refine_fuse`
    to prevent Step-2 gradients from interfering with Step-1 CTC representations.
    Preserves tied `lm_head.weight is embed.weight`, `enable_qat()`, `unwrap_qat()`,
    and `translate_ctc_refine_greedy()`.
    """

    def forward_ctc_refine(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        h1, logits1, up_mask = self._ctc_step1(enc_out, src_mask=src_mask)

        # Step 1 detached Top-k soft probability feedback + detached h1 into Step 2 refinement
        draft_emb = self._ctc_refine_feedback_emb(logits1)
        h2 = self.refine_fuse(torch.cat([h1.detach(), draft_emb], dim=-1))

        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=up_mask, rope=rope)
        logits2 = self.lm_head(self.refine_norm(h2))
        return logits1, logits2


# ---------------------------------------------------------------------------
# 1. Utilities: LR Schedule, Quantization, Checkpoint Cloning
# ---------------------------------------------------------------------------

def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def count_linear_types(model: nn.Module) -> Tuple[int, int, int]:
    """Return (n_plain_fp32_linear, n_qat_linear, n_dynamic_int8_linear)."""
    n_plain = 0
    n_qat = 0
    n_int8 = 0
    qdyn_cls = torch.ao.nn.quantized.dynamic.Linear
    for mod in model.modules():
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
    lr: float,
) -> Tuple[DeepThinNMT, torch.optim.AdamW]:
    """Deep-copy model + AdamW optimizer state while preserving tied embedding identity."""
    m_copy = copy.deepcopy(model).to("cpu")
    assert m_copy.lm_head.weight is m_copy.embed.weight, "Weight tying broken on checkpoint clone!"
    opt_copy = torch.optim.AdamW(m_copy.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    opt_copy.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return m_copy, opt_copy


# ---------------------------------------------------------------------------
# 2. Evaluation: Full Vocab & Shortlist (Production DeepThinNMT)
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
    s1_mean_abs: float = 0.0
    s2_mean_abs: float = 0.0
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
    ref_logits: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    collect_logits: bool = False,
    batch_size: int = 64,
) -> Tuple[EvalResult, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    n_samples = 0
    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s1_abs_sum = 0.0
    s1_elem_cnt = 0
    s2_abs_sum = 0.0
    s2_elem_cnt = 0
    s2_top1_match = 0
    s2_tok_cnt = 0

    collected: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if collect_logits else None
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
            l1_i = logits1[i, :valid_up].float()
            l2_i = logits2[i, :valid_up].float()

            if collected is not None:
                collected.append((l1_i.clone(), l2_i.clone()))

            if ref_logits is not None:
                ref_l1, ref_l2 = ref_logits[global_idx]
                d1 = (l1_i - ref_l1).abs()
                d2 = (l2_i - ref_l2).abs()
                s1_abs_sum += float(d1.sum().item())
                s1_elem_cnt += d1.numel()
                s2_abs_sum += float(d2.sum().item())
                s2_elem_cnt += d2.numel()
                s2_top1_match += int((l2_i.argmax(dim=-1) == ref_l2.argmax(dim=-1)).sum().item())
                s2_tok_cnt += valid_up

            p1 = DeepThinNMT.ctc_collapse(raw1[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            p2 = DeepThinNMT.ctc_collapse(raw2[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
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
        s1_mean_abs=(s1_abs_sum / max(1, s1_elem_cnt)) if ref_logits is not None else 0.0,
        s2_mean_abs=(s2_abs_sum / max(1, s2_elem_cnt)) if ref_logits is not None else 0.0,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_logits is not None else 100.0,
    )
    return res, collected


@torch.inference_mode()
def evaluate_shortlist(
    model: DeepThinNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    shortlists: Sequence[torch.Tensor],
    ref_sl_logits: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    collect_logits: bool = False,
) -> Tuple[EvalResult, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
    """
    Evaluate production `DeepThinNMT` batch=1 shortlist path (matching `translate_ctc_refine_greedy`
    byte-for-byte, while also computing remapped L1/L2 CTC loss and optional logit drift).
    """
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    loss_samples = 0
    n_samples = len(val_pairs)
    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s1_abs_sum = 0.0
    s1_elem_cnt = 0
    s2_abs_sum = 0.0
    s2_elem_cnt = 0
    s2_top1_match = 0
    s2_tok_cnt = 0

    collected: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if collect_logits else None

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
        if collected is not None:
            collected.append((l1_i.clone(), l2_i.clone()))

        # Remapped CTC loss over shortlist indices (pad_id=0 is index 0 in sl_ids)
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

        if ref_sl_logits is not None:
            ref_l1, ref_l2 = ref_sl_logits[idx]
            d1 = (l1_i - ref_l1).abs()
            d2 = (l2_i - ref_l2).abs()
            s1_abs_sum += float(d1.sum().item())
            s1_elem_cnt += d1.numel()
            s2_abs_sum += float(d2.sum().item())
            s2_elem_cnt += d2.numel()
            s2_top1_match += int((l2_i.argmax(dim=-1) == ref_l2.argmax(dim=-1)).sum().item())
            s2_tok_cnt += l2_i.size(0)

        raw1 = sl_ids[logits1.argmax(dim=-1)[0]].tolist()
        raw2 = sl_ids[logits2.argmax(dim=-1)[0]].tolist()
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
        s1_mean_abs=(s1_abs_sum / max(1, s1_elem_cnt)) if ref_sl_logits is not None else 0.0,
        s2_mean_abs=(s2_abs_sum / max(1, s2_elem_cnt)) if ref_sl_logits is not None else 0.0,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_sl_logits is not None else 100.0,
    )
    return res, collected


# ---------------------------------------------------------------------------
# 3. Training Runner
# ---------------------------------------------------------------------------

def run_training_steps(
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    train_batches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    start_step: int,
    end_step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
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

        src, src_mask, tgt, src_lens, tgt_lens = train_batches[step - 1]
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * model.cfg.ctc_upsample
        l1 = ctc_loss_fn(F.log_softmax(logits1.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        l2 = ctc_loss_fn(F.log_softmax(logits2.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        loss = l1 + l2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step in log_set:
            eval_res, _ = evaluate_full_vocab(model, val_pairs, ref_logits=None)
            elapsed = time.perf_counter() - t0
            logs.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "l1_ctc": eval_res.loss1,
                    "l2_ctc": eval_res.loss2,
                    "edit_acc_s1": eval_res.edit_acc_s1,
                    "f1_s1": eval_res.f1_s1,
                    "em_s1": eval_res.em_s1,
                    "adj_rep_err_s1": eval_res.adj_rep_err_s1,
                    "len_mae_s1": eval_res.len_mae_s1,
                    "edit_acc_s2": eval_res.edit_acc_s2,
                    "f1_s2": eval_res.f1_s2,
                    "em_s2": eval_res.em_s2,
                    "adj_rep_err_s2": eval_res.adj_rep_err_s2,
                    "len_mae_s2": eval_res.len_mae_s2,
                    "elapsed_s": elapsed,
                }
            )
            print(
                f"  [Step {step:4d}/{total_steps}] lr={cur_lr:.6f} | L1={eval_res.loss1:.4f} L2={eval_res.loss2:.4f} | "
                f"S1(EM={eval_res.em_s1:5.2f}%, 1-WER={eval_res.edit_acc_s1:6.2f}%, F1={eval_res.f1_s1:6.2f}%, "
                f"AdjRep={eval_res.adj_rep_err_s1:.3f}%, LenMAE={eval_res.len_mae_s1:.3f}) | "
                f"S2(EM={eval_res.em_s2:5.2f}%, 1-WER={eval_res.edit_acc_s2:6.2f}%, F1={eval_res.f1_s2:6.2f}%, "
                f"AdjRep={eval_res.adj_rep_err_s2:.3f}%, LenMAE={eval_res.len_mae_s2:.3f}) ({elapsed:.1f}s)",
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
    warmup_n: int = 25,
) -> LatencyMetrics:
    model.eval()
    src_tensors = [torch.tensor([s], dtype=torch.long) for s, _ in val_pairs]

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
# 5. Main Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(1)

    SEED = 42
    N_TRAIN = 12000
    N_VAL = 500
    TOTAL_STEPS = 3000
    BRANCH_STEP = 2550  # 85% shared FP32 trunk; 15% (450 steps) branches
    BATCH_SIZE = 48
    LR = 4e-3
    WARMUP_STEPS = 150
    MIN_LR_RATIO = 0.025

    print("=" * 124, flush=True)
    print("3,000-Step Controlled CPU PoC: 2-Step CTC-Refine (B-det, topk=4) + `h1.detach()` Fix")
    print("=" * 124, flush=True)
    print(
        f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | "
        f"threads={torch.get_num_threads()} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}",
        flush=True,
    )

    # 1. Exact synthetic bilingual dataset (12,000 train / 500 val, seed=42, V=256)
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=N_TRAIN, n_val=N_VAL, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs):,}, Val={len(val_pairs):,}, V=256 (Zipfian) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f})",
        flush=True,
    )

    # Deterministic 3,000-step batch stream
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

    # 2. Lexical Shortlist Builder (top_k=16, global_top_k=24, scoring="pmi_cond", blank_id=0 forced in)
    sl_builder = LexicalShortlistBuilder(
        vocab_size=256,
        top_k=16,
        global_top_k=24,
        special_ids=(0, 1, 2, 3),
        scoring="pmi_cond",
    ).fit(train_pairs)
    sl_stats = sl_builder.evaluate_coverage(val_pairs, num_train_pairs=len(train_pairs))
    val_shortlists = [
        torch.tensor(sl_builder.build_sentence_shortlist(s), dtype=torch.long)
        for s, _ in val_pairs
    ]
    assert all(0 in sl.tolist() for sl in val_shortlists), "blank_id=0 missing from shortlist!"
    print(
        f"[Shortlist] top_k=16, global_top_k=24, scoring=pmi_cond, blank_id=0 forced | "
        f"avg_size={sl_stats.avg_sentence_shortlist_size:.1f}/256 "
        f"({sl_stats.projection_reduction_ratio:.2f}x proj reduction) | "
        f"token_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%",
        flush=True,
    )

    # 3. Subclass DeepThinNMTDetachH1 initialization
    cfg = NMTConfig(
        decoder_type="ctc_refine",
        ctc_refine_topk=4,
        ctc_refine_layers=1,
        d_model=128,
        n_heads=4,
        d_ff=256,
        enc_layers=4,
        dec_layers=1,
        ctc_upsample=2,
        vocab_size=256,
        dropout=0.0,
    )
    torch.manual_seed(SEED)
    trunk_model = DeepThinNMTDetachH1(cfg)
    assert trunk_model.lm_head.weight is trunk_model.embed.weight, "Weight tying broken on init!"
    n_plain_base, _, _ = count_linear_types(trunk_model)
    print(
        f"[Model] DeepThinNMTDetachH1 (ctc_refine, topk={cfg.ctc_refine_topk}, refine_layers={cfg.ctc_refine_layers}, h1.detach()=True) | "
        f"4L Enc + 1L CTC + 1L Refine, d_model={cfg.d_model}, n_heads={cfg.n_heads}, d_ff={cfg.d_ff}, "
        f"upsample={cfg.ctc_upsample}, V={cfg.vocab_size} | unique_params={count_unique_parameters(trunk_model):,} | "
        f"linear_layers={n_plain_base}",
        flush=True,
    )
    print(
        f"[Schedule] total_steps={TOTAL_STEPS}, branch_step={BRANCH_STEP} (85%/15%), bs={BATCH_SIZE}, "
        f"lr={LR}, warmup={WARMUP_STEPS}, min_lr_ratio={MIN_LR_RATIO} "
        f"(LR@2551={get_lr(BRANCH_STEP + 1, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO):.6f}, "
        f"LR@3000={get_lr(TOTAL_STEPS, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO):.6f})",
        flush=True,
    )

    # 4. Phase 1: Shared FP32 Trunk (steps 1..2,550)
    print("\n[Phase 1] Training Shared FP32 Trunk (steps 1..2,550)...", flush=True)
    trunk_opt = torch.optim.AdamW(trunk_model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    trunk_logs, trunk_time = run_training_steps(
        trunk_model,
        trunk_opt,
        train_batches,
        start_step=1,
        end_step=BRANCH_STEP,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(500, 1000, 2000, 2550),
    )
    print(f"  Done Shared FP32 Trunk in {trunk_time:.1f}s", flush=True)

    # 5. Phase 2 - Branch FP32 (steps 2,551..3,000)
    print("\n[Phase 2 - Branch FP32] Continuing FP32 (steps 2,551..3,000)...", flush=True)
    fp32_model, fp32_opt = clone_checkpoint(trunk_model, trunk_opt, lr=LR)
    fp32_branch_logs, fp32_branch_time = run_training_steps(
        fp32_model,
        fp32_opt,
        train_batches,
        start_step=BRANCH_STEP + 1,
        end_step=TOTAL_STEPS,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(3000,),
    )
    print(f"  Done Branch FP32 in {fp32_branch_time:.1f}s", flush=True)

    # 6. Phase 2 - Branch W+A QAT (steps 2,551..3,000)
    print("\n[Phase 2 - Branch W+A QAT] Production enable_qat(True, quantize_activations=True) (steps 2,551..3,000)...", flush=True)
    qat_model, qat_opt = clone_checkpoint(trunk_model, trunk_opt, lr=LR)
    qat_opt_pids = {id(p) for pg in qat_opt.param_groups for p in pg["params"]}
    n_wrapped = qat_model.enable_qat(True, quantize_activations=True)
    assert n_wrapped == n_plain_base, f"Expected {n_plain_base} wrapped, got {n_wrapped}"
    assert {id(p) for p in qat_model.parameters()} == qat_opt_pids, "AdamW param identity broken after enable_qat!"
    qat_branch_logs, qat_branch_time = run_training_steps(
        qat_model,
        qat_opt,
        train_batches,
        start_step=BRANCH_STEP + 1,
        end_step=TOTAL_STEPS,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(3000,),
    )
    print(f"  Done Branch W+A QAT in {qat_branch_time:.1f}s", flush=True)

    # 7. Unwrap QAT & Quantize Both Branches to Dynamic INT8
    qat_unwrapped = copy.deepcopy(qat_model).to("cpu").eval()
    n_unwrapped = qat_unwrapped.unwrap_qat()
    assert n_unwrapped == n_plain_base, f"Expected {n_plain_base} unwrapped, got {n_unwrapped}"
    assert count_linear_types(qat_unwrapped) == (n_plain_base, 0, 0), "Unwrap left QATLinear layers!"

    ptq_int8_model = quantize_dynamic_int8(fp32_model)
    qat_int8_model = quantize_dynamic_int8(qat_unwrapped)
    assert count_linear_types(ptq_int8_model) == (0, 0, n_plain_base), "PTQ INT8 quantization incomplete!"
    assert count_linear_types(qat_int8_model) == (0, 0, n_plain_base), "QAT INT8 quantization incomplete!"
    print(
        f"\n[Export Verified] Plain Linear={n_plain_base} -> QAT Wrapped={n_wrapped} -> "
        f"Unwrapped={n_unwrapped} -> Dynamic INT8 Linear={n_plain_base} (100% quantized)",
        flush=True,
    )

    # 8. Step-3,000 Validation Evaluation (Full Vocab & Shortlist)
    print("\n[Phase 3] Evaluating all regimes on 500 held-out val sentences...", flush=True)
    res_fp32_full, ref_full_logits = evaluate_full_vocab(fp32_model, val_pairs, collect_logits=True)
    res_ptq_full, _ = evaluate_full_vocab(ptq_int8_model, val_pairs, ref_logits=ref_full_logits)
    res_qat_fp32_full, _ = evaluate_full_vocab(qat_unwrapped, val_pairs, ref_logits=ref_full_logits)
    res_qat_int8_full, _ = evaluate_full_vocab(qat_int8_model, val_pairs, ref_logits=ref_full_logits)

    res_fp32_sl, ref_sl_logits = evaluate_shortlist(fp32_model, val_pairs, val_shortlists, collect_logits=True)
    res_ptq_sl, _ = evaluate_shortlist(ptq_int8_model, val_pairs, val_shortlists, ref_sl_logits=ref_sl_logits)
    res_qat_fp32_sl, _ = evaluate_shortlist(qat_unwrapped, val_pairs, val_shortlists, ref_sl_logits=ref_sl_logits)
    res_qat_int8_sl, _ = evaluate_shortlist(qat_int8_model, val_pairs, val_shortlists, ref_sl_logits=ref_sl_logits)

    # Sanity check: verify `translate_greedy` matches `evaluate_shortlist` on first 20 val sentences
    for i in range(20):
        src_t = torch.tensor([val_pairs[i][0]], dtype=torch.long)
        pred_tg, _, _ = qat_int8_model.translate_greedy(src_t, shortlist_ids=val_shortlists[i])
        enc_out = qat_int8_model.encode(src_t, src_mask=None)
        sl_ids, sl_w = qat_int8_model._prepare_shortlist(val_shortlists[i], ensure_blank=True)
        h1, _ = qat_int8_model._ctc_step1_hidden(enc_out, src_mask=None)
        l1 = F.linear(h1, sl_w)
        fb = qat_int8_model._ctc_refine_feedback_emb(l1, shortlist_w=sl_w)
        h2 = qat_int8_model.refine_fuse(torch.cat([h1, fb], dim=-1))
        rope = qat_int8_model._get_rope(h2.size(1), h2.device)
        for layer in qat_int8_model.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        l2 = F.linear(qat_int8_model.refine_norm(h2), sl_w)
        pred_man = DeepThinNMT.ctc_collapse(sl_ids[l2.argmax(dim=-1)[0]].tolist(), blank_id=0)
        assert pred_tg == pred_man, f"Mismatch on val[{i}]: translate_greedy={pred_tg} vs manual={pred_man}"

    # 9. Batch=1 CPU Inference Latency via `model.translate_greedy`
    print("[Phase 4] Benchmarking real batch=1 CPU inference latency (500 val sentences, 1 thread)...", flush=True)
    lat_fp32_full = benchmark_translate_greedy(fp32_model, val_pairs, None, "FP32 (Full Vocab)")
    lat_fp32_sl = benchmark_translate_greedy(fp32_model, val_pairs, val_shortlists, "FP32 (Shortlist)")
    lat_ptq_full = benchmark_translate_greedy(ptq_int8_model, val_pairs, None, "PTQ Dynamic INT8 (Full Vocab)")
    lat_ptq_sl = benchmark_translate_greedy(ptq_int8_model, val_pairs, val_shortlists, "PTQ Dynamic INT8 (Shortlist)")
    lat_qat_full = benchmark_translate_greedy(qat_int8_model, val_pairs, None, "W+A QAT Dynamic INT8 (Full Vocab)")
    lat_qat_sl = benchmark_translate_greedy(qat_int8_model, val_pairs, val_shortlists, "W+A QAT Dynamic INT8 (Shortlist)")

    # 10. Print Exact Verified Markdown Tables (BOTH S1 and S2)
    print("\n" + "=" * 124)
    print("### Table 1: Convergence Curve (S1 & S2 — Shared FP32 Trunk Steps 1..2,550 + Step-3,000 Branches, Full Vocab)")
    print("=" * 124)
    print(
        "| Step | Branch | LR | L1 CTC | L2 CTC | "
        "S1 EM (%) | S1 1-WER (%) | S1 F1 (%) | S1 AdjRep (%) | S1 LenMAE | "
        "S2 EM (%) | S2 1-WER (%) | S2 F1 (%) | S2 AdjRep (%) | S2 LenMAE | Elapsed (s) |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in trunk_logs:
        print(
            f"| {int(row['step']):,} | Shared FP32 Trunk | {row['lr']:.6f} | {row['l1_ctc']:.4f} | {row['l2_ctc']:.4f} | "
            f"{row['em_s1']:.2f}% | {row['edit_acc_s1']:.2f}% | {row['f1_s1']:.2f}% | {row['adj_rep_err_s1']:.3f}% | {row['len_mae_s1']:.3f} | "
            f"{row['em_s2']:.2f}% | {row['edit_acc_s2']:.2f}% | {row['f1_s2']:.2f}% | {row['adj_rep_err_s2']:.3f}% | {row['len_mae_s2']:.3f} | "
            f"{row['elapsed_s']:.1f} |"
        )
    for bname, blist in (("Branch FP32", fp32_branch_logs), ("Branch W+A QAT (FakeQuant)", qat_branch_logs)):
        row = blist[-1]
        print(
            f"| {int(row['step']):,} | {bname} | {row['lr']:.6f} | {row['l1_ctc']:.4f} | {row['l2_ctc']:.4f} | "
            f"{row['em_s1']:.2f}% | {row['edit_acc_s1']:.2f}% | {row['f1_s1']:.2f}% | {row['adj_rep_err_s1']:.3f}% | {row['len_mae_s1']:.3f} | "
            f"{row['em_s2']:.2f}% | {row['edit_acc_s2']:.2f}% | {row['f1_s2']:.2f}% | {row['adj_rep_err_s2']:.3f}% | {row['len_mae_s2']:.3f} | "
            f"{trunk_time + row['elapsed_s']:.1f} |"
        )
    # Also include Step-3000 QAT-unwrapped FP32 row directly in Table 1 for convenience
    lr_3000 = get_lr(TOTAL_STEPS, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO)
    print(
        f"| {TOTAL_STEPS:,} | Branch W+A QAT (Unwrapped FP32) | {lr_3000:.6f} | {res_qat_fp32_full.loss1:.4f} | {res_qat_fp32_full.loss2:.4f} | "
        f"{res_qat_fp32_full.em_s1:.2f}% | {res_qat_fp32_full.edit_acc_s1:.2f}% | {res_qat_fp32_full.f1_s1:.2f}% | "
        f"{res_qat_fp32_full.adj_rep_err_s1:.3f}% | {res_qat_fp32_full.len_mae_s1:.3f} | "
        f"{res_qat_fp32_full.em_s2:.2f}% | {res_qat_fp32_full.edit_acc_s2:.2f}% | {res_qat_fp32_full.f1_s2:.2f}% | "
        f"{res_qat_fp32_full.adj_rep_err_s2:.3f}% | {res_qat_fp32_full.len_mae_s2:.3f} | {trunk_time + qat_branch_time:.1f} |"
    )

    print("\n" + "=" * 124)
    print("### Table 2: Step-3,000 Comparison — FP32 vs PTQ Dynamic INT8 vs W+A QAT Dynamic INT8 (500 Val Sentences)")
    print("=" * 124)
    print(
        "| Regime | Decoding | L1 CTC | L2 CTC | S1 EM (%) | S1 1-WER (%) | "
        "S2 1-WER (%) | S2 Token F1 (%) | S2 EM (%) | S2 AdjRep (%) | S2 LenMAE | S2 Top-1 Agree (%) |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows_t2 = [
        ("FP32 Baseline", "Full Vocab (V=256)", res_fp32_full),
        ("PTQ Dynamic INT8", "Full Vocab (V=256)", res_ptq_full),
        ("W+A QAT (Unwrapped FP32)", "Full Vocab (V=256)", res_qat_fp32_full),
        ("W+A QAT Dynamic INT8", "Full Vocab (V=256)", res_qat_int8_full),
        ("FP32 Baseline", f"Shortlist (avg {sl_stats.avg_sentence_shortlist_size:.1f})", res_fp32_sl),
        ("PTQ Dynamic INT8", f"Shortlist (avg {sl_stats.avg_sentence_shortlist_size:.1f})", res_ptq_sl),
        ("W+A QAT (Unwrapped FP32)", f"Shortlist (avg {sl_stats.avg_sentence_shortlist_size:.1f})", res_qat_fp32_sl),
        ("W+A QAT Dynamic INT8", f"Shortlist (avg {sl_stats.avg_sentence_shortlist_size:.1f})", res_qat_int8_sl),
    ]
    for regime, dec_mode, r in rows_t2:
        print(
            f"| {regime} | {dec_mode} | {r.loss1:.4f} | {r.loss2:.4f} | "
            f"{r.em_s1:.2f}% | {r.edit_acc_s1:.2f}% | "
            f"{r.edit_acc_s2:.2f}% | {r.f1_s2:.2f}% | {r.em_s2:.2f}% | "
            f"{r.adj_rep_err_s2:.3f}% | {r.len_mae_s2:.3f} | {r.s2_top1_agree:.2f}% |"
        )

    print("\n" + "=" * 124)
    print("### Table 3: Real `batch=1` CPU Inference Latency (`model.translate_greedy`, 500 Val Sentences, 1 Thread)")
    print("=" * 124)
    print("| Regime | Enc Mean (ms) | Dec Mean (ms) | Mean (ms/sent) | P50 (ms/sent) | P95 (ms/sent) | Avg Out Toks | Throughput (tok/s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lm in (lat_fp32_full, lat_fp32_sl, lat_ptq_full, lat_ptq_sl, lat_qat_full, lat_qat_sl):
        print(
            f"| {lm.label} | {lm.enc_mean_ms:.3f} | {lm.dec_mean_ms:.3f} | "
            f"{lm.mean_ms:.3f} | {lm.p50_ms:.3f} | {lm.p95_ms:.3f} | "
            f"{lm.avg_out_toks:.2f} | {lm.tok_per_sec:,.1f} |"
        )

    print(
        f"\n[Summary] Total wall time: trunk={trunk_time:.1f}s, fp32_tail={fp32_branch_time:.1f}s, "
        f"qat_tail={qat_branch_time:.1f}s | Shortlist cov={sl_stats.token_coverage_pct:.2f}% tok / "
        f"{sl_stats.sentence_full_coverage_pct:.2f}% sent (avg {sl_stats.avg_sentence_shortlist_size:.1f}/256).",
        flush=True,
    )


if __name__ == "__main__":
    main()
