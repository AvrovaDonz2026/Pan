#!/usr/bin/env python3
"""
CPU PoC #3: INT8 QAT Quantization Gap & Layer Sensitivity Analysis (`poc_qat_gap.py`)

Evaluates quantization gap and per-layer sensitivity for `2-Step CTC-Refine`
(`B_det`: Top-4 soft probability embedding with `logits1.detach()`):

  1. Reuses exact synthetic bilingual dataset (`seed=42`, V=256, 4,000 train / 400 val)
     and architecture (`4L Enc + 1L CTC + 1L Refine`, d_model=128, n_heads=4, d_ff=256,
     ctc_upsample=2, 350 steps, bs=48, lr=4e-3, identical initial state_dict & batch stream)
     from `poc_refine_feedback.py`.
  2. Compares 3 quantization regimes on the 400-sentence held-out validation set:
       - FP32 Baseline (350 steps FP32 -> eval FP32)
       - PTQ Dynamic INT8 (FP32 ckpt -> `quantize_dynamic(..., {nn.Linear}, qint8)`),
         evaluated on both Full Vocab and Lexical Shortlist (`shortlist_ids` active)
       - QAT -> Dynamic INT8 (steps 1..210 FP32, steps 211..350 `enable_qat(True)` under
         cosine LR tail -> eval QAT-FP32 unwrapped, QAT-FP32 fake-quant, and converted
         Dynamic INT8 after unwrapping `QATLinear` back to plain `nn.Linear`), both Full
         Vocab and Lexical Shortlist.
  3. Layer Sensitivity Ablation on PTQ & QAT Dynamic INT8:
       - Step-1 & Step-2 logit drift (`mean |Δlogit|`, `max |Δlogit|`, Top-1 argmax
         agreement `%` vs FP32) and validation quality (`L2 CTC Loss`, `1-WER`,
         `Token F1`, `Adj. Rep. Err`, `EM`).
       - Targeted keep-FP32 sensitivity checks keeping one group in FP32 at a time:
         `lm_head`, `refine_fuse`, `ctc_upsample_proj`, `refine_layers`,
         `encoder_layers`, and `ctc_layers` (covering 100% of all 39 Linear layers).
       - Per-group weight/channel scale statistics to diagnose root causes of drift.
"""

from __future__ import annotations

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
    CTCRefineVariantNMT,
    build_synthetic_translation_dataset,
    collate_pairs,
    count_adjacent_repeats,
    levenshtein_distance,
)
from shortlist_and_quant import LexicalShortlistBuilder


# ---------------------------------------------------------------------------
# 1. QAT Unwrapping & Selective Keep-FP32 Dynamic INT8 Quantization
# ---------------------------------------------------------------------------

def unwrap_qat_to_linear(model: nn.Module) -> nn.Module:
    """
    Return a deepcopy of `model` with all `QATLinear` submodules unwrapped back to
    plain `nn.Linear` while preserving exact weight/bias values and `lm_head` <-> `embed`
    weight tying, and setting `qat_enabled = False`.
    """
    m = copy.deepcopy(model).to("cpu").eval()

    def _replace(mod: nn.Module) -> int:
        n = 0
        for name, child in list(mod.named_children()):
            if isinstance(child, QATLinear):
                plain = nn.Linear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                plain.weight = child.weight
                plain.bias = child.bias
                setattr(mod, name, plain)
                n += 1
            else:
                n += _replace(child)
        return n

    _replace(m)
    if hasattr(m, "qat_enabled"):
        m.qat_enabled = False
    if hasattr(m, "lm_head") and hasattr(m, "embed"):
        m.lm_head.weight = m.embed.weight
        assert m.lm_head.weight is m.embed.weight, "Weight tying broken after QAT unwrap!"
    return m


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


def quantize_dynamic_with_keep_fp32(
    fp32_model: nn.Module,
    keep_fp32_groups: Sequence[str] = (),
) -> nn.Module:
    """
    Quantize all `nn.Linear` submodules to Dynamic INT8, then restore any named
    top-level attribute group(s) in `keep_fp32_groups` back to their exact FP32
    submodules from `fp32_model`.
    """
    base = copy.deepcopy(fp32_model).to("cpu").eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(base, {nn.Linear}, dtype=torch.qint8)

    for grp in keep_fp32_groups:
        if not hasattr(fp32_model, grp):
            raise ValueError(f"Unknown module group '{grp}'")
        setattr(q_model, grp, copy.deepcopy(getattr(fp32_model, grp)))
        if grp == "lm_head" and hasattr(q_model, "embed"):
            q_model.lm_head.weight = q_model.embed.weight

    return q_model.eval()


# ---------------------------------------------------------------------------
# 2. Training Helper (FP32 Baseline & QAT 60%/40% Schedule)
# ---------------------------------------------------------------------------

def train_b_det(
    cfg: NMTConfig,
    base_state_dict: Dict[str, torch.Tensor],
    train_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int = 350,
    lr: float = 4e-3,
    warmup_steps: int = 30,
    qat_start_step: Optional[int] = None,
    seed: int = 42,
) -> Tuple[CTCRefineVariantNMT, float, float]:
    """
    Train `B_det` (Top-4 soft probability embed, detached) with identical init & batch stream.
    If `qat_start_step` is set (e.g., 211), calls `model.enable_qat(True)` right before that step.
    Returns `(model, train_time_s, lr_at_qat_start)`.
    """
    torch.manual_seed(seed)
    model = CTCRefineVariantNMT(cfg, variant="B_det", topk=4)
    model.load_state_dict(copy.deepcopy(base_state_dict), strict=True)
    assert model.lm_head.weight is model.embed.weight

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    opt_param_ids = {id(p) for pg in optimizer.param_groups for p in pg["params"]}
    ctc_loss_fn = nn.CTCLoss(blank=cfg.pad_id, reduction="mean", zero_infinity=True)

    lr_at_qat_start = 0.0
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * (step / max(1, warmup_steps))
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if qat_start_step is not None and step == qat_start_step:
            n_wrapped = model.enable_qat(True)
            assert n_wrapped > 0
            # Verify parameter identity so AdamW state stays attached to every parameter
            cur_param_ids = {id(p) for p in model.parameters()}
            assert cur_param_ids == opt_param_ids, "Optimizer parameter identity broke on enable_qat!"
            lr_at_qat_start = cur_lr

        src, src_mask, tgt, src_lens, tgt_lens = train_batches[(step - 1) % len(train_batches)]
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * cfg.ctc_upsample
        l1 = ctc_loss_fn(F.log_softmax(logits1.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        l2 = ctc_loss_fn(F.log_softmax(logits2.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        loss = l1 + l2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    train_time = time.perf_counter() - t0
    return model.eval(), train_time, lr_at_qat_start


# ---------------------------------------------------------------------------
# 3. Evaluation with Exact Logit Drift & Optional Shortlist Support
# ---------------------------------------------------------------------------

@dataclass
class DetailedEvalResult:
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
    # Logit drift vs reference FP32 logits (NaN if no reference provided)
    s1_mean_abs: float = 0.0
    s1_max_abs: float = 0.0
    s1_top1_agree: float = 100.0
    s2_mean_abs: float = 0.0
    s2_max_abs: float = 0.0
    s2_top1_agree: float = 100.0


@torch.inference_mode()
def collect_full_vocab_logits(
    model: CTCRefineVariantNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    batch_size: int = 64,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Return list of `(logits1[T_up, V], logits2[T_up, V])` per validation sentence (valid timesteps only)."""
    model.eval()
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        src, src_mask, _, src_lens, _ = collate_pairs(batch, pad_id=model.cfg.pad_id)
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)
        in_lens = src_lens * model.cfg.ctc_upsample
        for i in range(len(batch)):
            valid_up = int(in_lens[i].item())
            out.append((logits1[i, :valid_up].float().clone(), logits2[i, :valid_up].float().clone()))
    return out


@torch.inference_mode()
def evaluate_full_vocab_with_drift(
    model: CTCRefineVariantNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    ref_logits: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    batch_size: int = 64,
) -> DetailedEvalResult:
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    n_samples = 0

    def _init_acc():
        return {
            "tp": 0,
            "pred_tot": 0,
            "gold_tot": 0,
            "em": 0,
            "edit_dist": 0,
            "excess_adj_rep": 0,
            "len_abs_err": 0,
        }

    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s1_abs_sum = 0.0
    s1_max_abs = 0.0
    s1_elem_cnt = 0
    s1_top1_match = 0
    s1_tok_cnt = 0

    s2_abs_sum = 0.0
    s2_max_abs = 0.0
    s2_elem_cnt = 0
    s2_top1_match = 0
    s2_tok_cnt = 0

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

            if ref_logits is not None:
                ref_l1, ref_l2 = ref_logits[global_idx]
                d1 = (l1_i - ref_l1).abs()
                d2 = (l2_i - ref_l2).abs()
                s1_abs_sum += float(d1.sum().item())
                s1_max_abs = max(s1_max_abs, float(d1.max().item()))
                s1_elem_cnt += d1.numel()
                s1_top1_match += int((l1_i.argmax(dim=-1) == ref_l1.argmax(dim=-1)).sum().item())
                s1_tok_cnt += valid_up

                s2_abs_sum += float(d2.sum().item())
                s2_max_abs = max(s2_max_abs, float(d2.max().item()))
                s2_elem_cnt += d2.numel()
                s2_top1_match += int((l2_i.argmax(dim=-1) == ref_l2.argmax(dim=-1)).sum().item())
                s2_tok_cnt += valid_up

            p1 = DeepThinNMT.ctc_collapse(raw1[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            p2 = DeepThinNMT.ctc_collapse(raw2[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            gold_c = Counter(gold)
            gold_adj = count_adjacent_repeats(gold)

            for pred, acc in ((p1, s1_acc), (p2, s2_acc)):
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

            global_idx += 1

    def _finalize(acc: Dict[str, int]):
        prec = acc["tp"] / max(1, acc["pred_tot"])
        rec = acc["tp"] / max(1, acc["gold_tot"])
        f1 = (2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0
        em = (acc["em"] / max(1, n_samples)) * 100.0
        edit_acc = (1.0 - acc["edit_dist"] / max(1, acc["gold_tot"])) * 100.0
        adj_rep_err = (acc["excess_adj_rep"] / max(1, acc["gold_tot"])) * 100.0
        len_mae = acc["len_abs_err"] / max(1, n_samples)
        return f1, em, edit_acc, adj_rep_err, len_mae

    f1_1, em_1, ed_1, rep_1, mae_1 = _finalize(s1_acc)
    f1_2, em_2, ed_2, rep_2, mae_2 = _finalize(s2_acc)

    return DetailedEvalResult(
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
        s1_max_abs=s1_max_abs if ref_logits is not None else 0.0,
        s1_top1_agree=(100.0 * s1_top1_match / max(1, s1_tok_cnt)) if ref_logits is not None else 100.0,
        s2_mean_abs=(s2_abs_sum / max(1, s2_elem_cnt)) if ref_logits is not None else 0.0,
        s2_max_abs=s2_max_abs if ref_logits is not None else 0.0,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_logits is not None else 100.0,
    )


@torch.inference_mode()
def evaluate_shortlist_with_drift(
    model: CTCRefineVariantNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    shortlists: Sequence[torch.Tensor],
    ref_sl_logits: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[DetailedEvalResult, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Evaluate batch=1 inference with per-sentence `shortlist_ids` active (exact `B_det`
    shortlist path using `F.linear(h, sl_w)` and `F.embedding(rel_idx, sl_w)`).
    Also returns collected `(logits1_sl, logits2_sl)` for drift reference.
    """
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    total_loss1 = 0.0
    total_loss2 = 0.0
    loss_samples = 0
    n_samples = len(val_pairs)

    def _init_acc():
        return {
            "tp": 0,
            "pred_tot": 0,
            "gold_tot": 0,
            "em": 0,
            "edit_dist": 0,
            "excess_adj_rep": 0,
            "len_abs_err": 0,
        }

    s1_acc = _init_acc()
    s2_acc = _init_acc()

    s1_abs_sum = 0.0
    s1_max_abs = 0.0
    s1_elem_cnt = 0
    s1_top1_match = 0
    s1_tok_cnt = 0

    s2_abs_sum = 0.0
    s2_max_abs = 0.0
    s2_elem_cnt = 0
    s2_top1_match = 0
    s2_tok_cnt = 0

    collected: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for idx, ((src_seq, gold), sl_tensor) in enumerate(zip(val_pairs, shortlists)):
        src_ids = torch.tensor([src_seq], dtype=torch.long)
        enc_out = model.encode(src_ids, src_mask=None)
        sl_ids, sl_w = model._prepare_shortlist(sl_tensor, ensure_blank=True)
        assert sl_ids is not None and sl_w is not None

        h1, _ = model._ctc_step1_hidden(enc_out, src_mask=None)
        logits1 = F.linear(h1, sl_w)  # [1, T_up, K]

        k = min(model.topk, logits1.size(-1))
        vals, rel_idx = torch.topk(logits1, k=k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        topk_emb = F.embedding(rel_idx, sl_w)
        fb_emb = (probs.unsqueeze(-1) * topk_emb).sum(dim=-2)

        h2 = model.refine_fuse(torch.cat([h1, fb_emb], dim=-1))
        rope = model._get_rope(h2.size(1), h2.device)
        for layer in model.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        h2_refined = model.refine_norm(h2)
        logits2 = F.linear(h2_refined, sl_w)  # [1, T_up, K]

        l1_i = logits1[0].float()
        l2_i = logits2[0].float()
        collected.append((l1_i.clone(), l2_i.clone()))

        # Remapped CTC loss over shortlist indices (blank is index 0 since pad_id=0 is first)
        sl_list = sl_ids.tolist()
        tok_to_rel = {t: r for r, t in enumerate(sl_list)}
        if all(t in tok_to_rel for t in gold):
            remapped_tgt = torch.tensor([[tok_to_rel[t] for t in gold]], dtype=torch.long)
            in_lens = torch.tensor([l1_i.size(0)], dtype=torch.long)
            tgt_lens = torch.tensor([len(gold)], dtype=torch.long)
            lp1 = F.log_softmax(l1_i, dim=-1).unsqueeze(1)  # [T_up, 1, K]
            lp2 = F.log_softmax(l2_i, dim=-1).unsqueeze(1)
            total_loss1 += ctc_loss_fn(lp1, remapped_tgt, in_lens, tgt_lens).item()
            total_loss2 += ctc_loss_fn(lp2, remapped_tgt, in_lens, tgt_lens).item()
            loss_samples += 1

        if ref_sl_logits is not None:
            ref_l1, ref_l2 = ref_sl_logits[idx]
            d1 = (l1_i - ref_l1).abs()
            d2 = (l2_i - ref_l2).abs()
            s1_abs_sum += float(d1.sum().item())
            s1_max_abs = max(s1_max_abs, float(d1.max().item()))
            s1_elem_cnt += d1.numel()
            s1_top1_match += int((l1_i.argmax(dim=-1) == ref_l1.argmax(dim=-1)).sum().item())
            s1_tok_cnt += l1_i.size(0)

            s2_abs_sum += float(d2.sum().item())
            s2_max_abs = max(s2_max_abs, float(d2.max().item()))
            s2_elem_cnt += d2.numel()
            s2_top1_match += int((l2_i.argmax(dim=-1) == ref_l2.argmax(dim=-1)).sum().item())
            s2_tok_cnt += l2_i.size(0)

        raw1 = sl_ids[l1_i.argmax(dim=-1)].tolist()
        raw2 = sl_ids[l2_i.argmax(dim=-1)].tolist()
        p1 = DeepThinNMT.ctc_collapse(raw1, blank_id=model.cfg.pad_id)
        p2 = DeepThinNMT.ctc_collapse(raw2, blank_id=model.cfg.pad_id)
        gold_c = Counter(gold)
        gold_adj = count_adjacent_repeats(gold)

        for pred, acc in ((p1, s1_acc), (p2, s2_acc)):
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

    def _finalize(acc: Dict[str, int]):
        prec = acc["tp"] / max(1, acc["pred_tot"])
        rec = acc["tp"] / max(1, acc["gold_tot"])
        f1 = (2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0
        em = (acc["em"] / max(1, n_samples)) * 100.0
        edit_acc = (1.0 - acc["edit_dist"] / max(1, acc["gold_tot"])) * 100.0
        adj_rep_err = (acc["excess_adj_rep"] / max(1, acc["gold_tot"])) * 100.0
        len_mae = acc["len_abs_err"] / max(1, n_samples)
        return f1, em, edit_acc, adj_rep_err, len_mae

    f1_1, em_1, ed_1, rep_1, mae_1 = _finalize(s1_acc)
    f1_2, em_2, ed_2, rep_2, mae_2 = _finalize(s2_acc)

    res = DetailedEvalResult(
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
        s1_max_abs=s1_max_abs if ref_sl_logits is not None else 0.0,
        s1_top1_agree=(100.0 * s1_top1_match / max(1, s1_tok_cnt)) if ref_sl_logits is not None else 100.0,
        s2_mean_abs=(s2_abs_sum / max(1, s2_elem_cnt)) if ref_sl_logits is not None else 0.0,
        s2_max_abs=s2_max_abs if ref_sl_logits is not None else 0.0,
        s2_top1_agree=(100.0 * s2_top1_match / max(1, s2_tok_cnt)) if ref_sl_logits is not None else 100.0,
    )
    return res, collected


# ---------------------------------------------------------------------------
# 4. Per-Group Weight Quantization Diagnostic (Per-Tensor vs Per-Channel)
# ---------------------------------------------------------------------------

def analyze_weight_quant_diagnostics(model: nn.Module, groups: Sequence[str]) -> List[Dict[str, float]]:
    """
    Compare per-tensor vs per-channel symmetric INT8 weight rounding error and
    channel-max dispersion (`max_ch / median_ch`) for each module group.
    """
    rows: List[Dict[str, float]] = []
    for grp in groups:
        sub = getattr(model, grp)
        weights = [m.weight.detach().float() for m in sub.modules() if isinstance(m, nn.Linear)]
        if isinstance(sub, nn.Linear):
            weights = [sub.weight.detach().float()]

        n_lin = len(weights)
        n_params = sum(w.numel() for w in weights)
        pt_rel_errs = []
        pc_rel_errs = []
        ch_ratios = []
        max_abs_vals = []

        for w in weights:
            w_norm = float(w.norm().item()) + 1e-12
            max_abs = float(w.abs().max().item())
            max_abs_vals.append(max_abs)

            # Per-tensor symmetric INT8
            s_pt = max(max_abs / 127.0, 1e-8)
            w_pt = torch.clamp(torch.round(w / s_pt), -127.0, 127.0) * s_pt
            pt_rel_errs.append(float((w - w_pt).norm().item()) / w_norm * 100.0)

            # Per-channel symmetric INT8
            ch_max = w.abs().amax(dim=1, keepdim=True)
            s_pc = (ch_max / 127.0).clamp(min=1e-8)
            w_pc = torch.clamp(torch.round(w / s_pc), -127.0, 127.0) * s_pc
            pc_rel_errs.append(float((w - w_pc).norm().item()) / w_norm * 100.0)

            nonzero_ch = ch_max.squeeze(1)
            nonzero_ch = nonzero_ch[nonzero_ch > 1e-8]
            if nonzero_ch.numel() > 0:
                ch_ratios.append(float((nonzero_ch.max() / nonzero_ch.median()).item()))

        rows.append(
            {
                "group": grp,
                "n_lin": n_lin,
                "n_params": n_params,
                "max_abs": max(max_abs_vals) if max_abs_vals else 0.0,
                "ch_max_over_med": float(np.mean(ch_ratios)) if ch_ratios else 1.0,
                "pt_rel_err_pct": float(np.mean(pt_rel_errs)) if pt_rel_errs else 0.0,
                "pc_rel_err_pct": float(np.mean(pc_rel_errs)) if pc_rel_errs else 0.0,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(2)
    SEED = 42
    STEPS = 350
    QAT_START = 211  # Steps 1..210 (60%) FP32, Steps 211..350 (40%) QAT
    BATCH_SIZE = 48
    LR = 4e-3
    WARMUP = 30

    print("=" * 104)
    print("CPU PoC #3: INT8 QAT Quantization Gap & Layer Sensitivity Analysis (2-Step CTC-Refine, B-det)")
    print("=" * 104)
    print(f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | threads=2")

    # 1. Exact dataset & fixed batch stream from poc_refine_feedback.py
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=4000, n_val=400, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs)}, Val={len(val_pairs)}, V=256 (Zipfian) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f})"
    )

    rng = random.Random(SEED)
    indices = list(range(len(train_pairs)))
    train_batches = []
    while len(train_batches) < STEPS:
        rng.shuffle(indices)
        for i in range(0, len(indices) - BATCH_SIZE + 1, BATCH_SIZE):
            batch_pairs = [train_pairs[idx] for idx in indices[i : i + BATCH_SIZE]]
            train_batches.append(collate_pairs(batch_pairs, pad_id=0))
            if len(train_batches) >= STEPS:
                break

    # Build sentence-level lexical shortlist on train_pairs
    sl_builder = LexicalShortlistBuilder(
        vocab_size=256,
        top_k=12,
        global_top_k=16,
        special_ids=(0, 1, 2, 3),
        scoring="pmi_cond",
    ).fit(train_pairs)
    sl_stats = sl_builder.evaluate_coverage(val_pairs, num_train_pairs=len(train_pairs))
    val_shortlists = [
        torch.tensor(sl_builder.build_sentence_shortlist(s), dtype=torch.long)
        for s, _ in val_pairs
    ]
    print(
        f"[Shortlist] top_k=12, global_top_k=16 | avg_size={sl_stats.avg_sentence_shortlist_size:.1f}/256 "
        f"({sl_stats.projection_reduction_ratio:.2f}x proj reduction) | "
        f"token_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%"
    )

    # 2. Shared initial model state (B-det, 4L Enc + 1L CTC + 1L Refine)
    cfg_small = NMTConfig(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        d_ff=256,
        enc_layers=4,
        dec_layers=1,
        ctc_refine_layers=1,
        ctc_upsample=2,
        decoder_type="ctc_refine",
        dropout=0.0,
    )
    torch.manual_seed(SEED)
    base_model = CTCRefineVariantNMT(cfg_small, variant="B_det", topk=4)
    base_state = copy.deepcopy(base_model.state_dict())
    n_plain_base, _, _ = count_linear_types(base_model)
    print(
        f"[Backbone] B-det (Top-4 Soft Embed, detached) | 4L Enc + 1L CTC + 1L Refine | "
        f"d_model=128, n_heads=4, d_ff=256, ctc_upsample=2 | params={count_unique_parameters(base_model):,} | "
        f"total_linear_layers={n_plain_base} | steps={STEPS}, bs={BATCH_SIZE}, lr={LR}"
    )

    # 3. Train FP32 Baseline and QAT (60% FP32 + 40% QAT)
    print("\n[Training] Running FP32 Baseline (steps 1..350)...")
    fp32_model, fp32_train_s, _ = train_b_det(
        cfg_small, base_state, train_batches, steps=STEPS, lr=LR, warmup_steps=WARMUP, qat_start_step=None, seed=SEED
    )
    print(f"  Done FP32 Baseline in {fp32_train_s:.2f}s")

    print(f"[Training] Running QAT Regime (steps 1..{QAT_START - 1} FP32 -> steps {QAT_START}..{STEPS} QAT)...")
    qat_fq_model, qat_train_s, lr_at_qat = train_b_det(
        cfg_small, base_state, train_batches, steps=STEPS, lr=LR, warmup_steps=WARMUP, qat_start_step=QAT_START, seed=SEED
    )
    print(f"  Done QAT Model in {qat_train_s:.2f}s (LR at QAT enable step {QAT_START}: {lr_at_qat:.6f})")

    # Prepare converted models & verify linear layer counts
    ptq_int8_model = quantize_dynamic_with_keep_fp32(fp32_model, keep_fp32_groups=())
    qat_fp32_unwrapped = unwrap_qat_to_linear(qat_fq_model)
    qat_int8_model = quantize_dynamic_with_keep_fp32(qat_fp32_unwrapped, keep_fp32_groups=())

    print("\n[Verification] Linear Module Counts (plain_FP32, QATLinear, DynamicQuantizedLinear):")
    for label, mod in [
        ("FP32 Baseline", fp32_model),
        ("PTQ Dynamic INT8", ptq_int8_model),
        ("QAT-FP32 (Fake-Quant)", qat_fq_model),
        ("QAT-FP32 (Unwrapped)", qat_fp32_unwrapped),
        ("QAT -> Dynamic INT8", qat_int8_model),
    ]:
        c_plain, c_qat, c_int8 = count_linear_types(mod)
        print(f"  {label:<24}: plain={c_plain:2d}, qat={c_qat:2d}, int8={c_int8:2d}")

    # Collect FP32 reference logits (Full Vocab and Shortlist)
    ref_fp32_full = collect_full_vocab_logits(fp32_model, val_pairs)
    ref_qat_fp32_full = collect_full_vocab_logits(qat_fp32_unwrapped, val_pairs)

    # 4. Evaluate All Regimes (Full Vocab)
    regime_evals_full: List[Tuple[str, str, DetailedEvalResult]] = [
        ("FP32 Baseline", "self", evaluate_full_vocab_with_drift(fp32_model, val_pairs, ref_logits=ref_fp32_full)),
        ("PTQ Dynamic INT8", "vs FP32 Base", evaluate_full_vocab_with_drift(ptq_int8_model, val_pairs, ref_logits=ref_fp32_full)),
        ("QAT-FP32 (Unwrapped)", "self", evaluate_full_vocab_with_drift(qat_fp32_unwrapped, val_pairs, ref_logits=ref_qat_fp32_full)),
        ("QAT-FP32 (Fake-Quant)", "vs QAT-FP32", evaluate_full_vocab_with_drift(qat_fq_model, val_pairs, ref_logits=ref_qat_fp32_full)),
        ("QAT -> Dynamic INT8", "vs QAT-FP32", evaluate_full_vocab_with_drift(qat_int8_model, val_pairs, ref_logits=ref_qat_fp32_full)),
    ]

    # 5. Evaluate All Regimes (Shortlist Active)
    fp32_sl_res, ref_fp32_sl = evaluate_shortlist_with_drift(fp32_model, val_pairs, val_shortlists, ref_sl_logits=None)
    ptq_sl_res, _ = evaluate_shortlist_with_drift(ptq_int8_model, val_pairs, val_shortlists, ref_sl_logits=ref_fp32_sl)
    qat_unw_sl_res, ref_qat_sl = evaluate_shortlist_with_drift(qat_fp32_unwrapped, val_pairs, val_shortlists, ref_sl_logits=None)
    qat_fq_sl_res, _ = evaluate_shortlist_with_drift(qat_fq_model, val_pairs, val_shortlists, ref_sl_logits=ref_qat_sl)
    qat_int8_sl_res, _ = evaluate_shortlist_with_drift(qat_int8_model, val_pairs, val_shortlists, ref_sl_logits=ref_qat_sl)

    regime_evals_sl: List[Tuple[str, str, DetailedEvalResult]] = [
        ("FP32 Baseline (SL)", "self", fp32_sl_res),
        ("PTQ Dynamic INT8 (SL)", "vs FP32 SL", ptq_sl_res),
        ("QAT-FP32 Unwrapped (SL)", "self", qat_unw_sl_res),
        ("QAT-FP32 Fake-Quant (SL)", "vs QAT-FP32 SL", qat_fq_sl_res),
        ("QAT -> Dynamic INT8 (SL)", "vs QAT-FP32 SL", qat_int8_sl_res),
    ]

    print("\n" + "=" * 104)
    print("TABLE 1: Quantization Regime Comparison — Full Vocab vs Lexical Shortlist (400 Held-Out Sentences)")
    print("=" * 104)
    print(
        f"| {'Regime':<24} | {'Eval Mode':<10} | {'L1 CTC':>6} | {'L2 CTC':>6} | {'1-WER (%)':>9} | "
        f"{'Tok F1 (%)':>10} | {'EM (%)':>6} | {'AdjRepErr':>9} | {'S1 |Δ| (Max)':>13} | {'S1 Top1%':>8} | "
        f"{'S2 |Δ| (Max)':>13} | {'S2 Top1%':>8} |"
    )
    print("|" + "-" * 26 + "|" + "-" * 12 + "|" + ("-" * 8 + "|") * 2 + "-" * 11 + "|" + "-" * 12 + "|" + "-" * 8 + "|" + "-" * 11 + "|" + ("-" * 15 + "|" + "-" * 10 + "|") * 2)
    for name, _, r in regime_evals_full:
        print(
            f"| {name:<24} | {'Full (256)':<10} | {r.loss1:6.4f} | {r.loss2:6.4f} | {r.edit_acc_s2:9.2f} | "
            f"{r.f1_s2:10.2f} | {r.em_s2:6.2f} | {r.adj_rep_err_s2:8.3f}% | "
            f"{r.s1_mean_abs:5.3f} ({r.s1_max_abs:5.2f}) | {r.s1_top1_agree:7.2f}% | "
            f"{r.s2_mean_abs:5.3f} ({r.s2_max_abs:5.2f}) | {r.s2_top1_agree:7.2f}% |"
        )
    for name, _, r in regime_evals_sl:
        print(
            f"| {name:<24} | {'Shortlist':<10} | {r.loss1:6.4f} | {r.loss2:6.4f} | {r.edit_acc_s2:9.2f} | "
            f"{r.f1_s2:10.2f} | {r.em_s2:6.2f} | {r.adj_rep_err_s2:8.3f}% | "
            f"{r.s1_mean_abs:5.3f} ({r.s1_max_abs:5.2f}) | {r.s1_top1_agree:7.2f}% | "
            f"{r.s2_mean_abs:5.3f} ({r.s2_max_abs:5.2f}) | {r.s2_top1_agree:7.2f}% |"
        )

    # 6. Layer Sensitivity Ablation (Keep One Group in FP32 at a Time)
    ablation_groups = [
        ("All INT8 (None FP32)", ()),
        ("Keep lm_head FP32", ("lm_head",)),
        ("Keep refine_fuse FP32", ("refine_fuse",)),
        ("Keep ctc_upsample_proj FP32", ("ctc_upsample_proj",)),
        ("Keep refine_layers FP32", ("refine_layers",)),
        ("Keep encoder_layers FP32", ("encoder_layers",)),
        ("Keep ctc_layers FP32", ("ctc_layers",)),
    ]

    def _run_ablation_suite(title: str, base_fp32: CTCRefineVariantNMT, ref_logits: List[Tuple[torch.Tensor, torch.Tensor]]):
        print("\n" + "=" * 104)
        print(title)
        print("=" * 104)
        print(
            f"| {'Config':<28} | {'FP32/INT8':>9} | {'L2 CTC':>6} | {'1-WER (%)':>9} | {'Tok F1 (%)':>10} | "
            f"{'EM (%)':>6} | {'AdjRepErr':>9} | {'S1 mean|Δ|':>10} | {'S1 max|Δ|':>9} | {'S1 Top1%':>8} | "
            f"{'S2 mean|Δ|':>10} | {'S2 max|Δ|':>9} | {'S2 Top1%':>8} |"
        )
        print(
            "|" + "-" * 30 + "|" + "-" * 11 + "|" + "-" * 8 + "|" + "-" * 11 + "|" + "-" * 12 + "|" +
            "-" * 8 + "|" + "-" * 11 + "|" + "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|" +
            "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|"
        )
        for label, keep_grps in ablation_groups:
            qm = quantize_dynamic_with_keep_fp32(base_fp32, keep_fp32_groups=keep_grps)
            n_fp32, _, n_i8 = count_linear_types(qm)
            r = evaluate_full_vocab_with_drift(qm, val_pairs, ref_logits=ref_logits)
            print(
                f"| {label:<28} | {n_fp32:2d} / {n_i8:2d}   | {r.loss2:6.4f} | {r.edit_acc_s2:9.2f} | {r.f1_s2:10.2f} | "
                f"{r.em_s2:6.2f} | {r.adj_rep_err_s2:8.3f}% | {r.s1_mean_abs:10.4f} | {r.s1_max_abs:9.4f} | {r.s1_top1_agree:7.2f}% | "
                f"{r.s2_mean_abs:10.4f} | {r.s2_max_abs:9.4f} | {r.s2_top1_agree:7.2f}% |"
            )

    _run_ablation_suite(
        "TABLE 2A: Layer Sensitivity Ablation on PTQ Dynamic INT8 (vs FP32 Baseline)",
        fp32_model,
        ref_fp32_full,
    )
    _run_ablation_suite(
        "TABLE 2B: Layer Sensitivity Ablation on QAT -> Dynamic INT8 (vs QAT-FP32 Unwrapped)",
        qat_fp32_unwrapped,
        ref_qat_fp32_full,
    )

    # 7. Per-Group Weight Quantization Diagnostic (Per-Tensor vs Per-Channel)
    diag_groups = ["lm_head", "refine_fuse", "ctc_upsample_proj", "refine_layers", "ctc_layers", "encoder_layers"]
    print("\n" + "=" * 104)
    print("TABLE 3: Weight Quantization Diagnostics (Per-Tensor vs Per-Channel INT8 Rounding Error)")
    print("=" * 104)
    for model_tag, m in [("FP32 Baseline", fp32_model), ("QAT-FP32 Unwrapped", qat_fp32_unwrapped)]:
        print(f"\n[{model_tag}]")
        print(
            f"| {'Layer Group':<18} | {'#Lin':>4} | {'Params':>8} | {'Max|W|':>7} | "
            f"{'Ch Max/Med':>10} | {'Per-Tensor RelErr':>17} | {'Per-Channel RelErr':>18} |"
        )
        print("|" + "-" * 20 + "|" + "-" * 6 + "|" + "-" * 10 + "|" + "-" * 9 + "|" + "-" * 12 + "|" + "-" * 19 + "|" + "-" * 20 + "|")
        for row in analyze_weight_quant_diagnostics(m, diag_groups):
            print(
                f"| {row['group']:<18} | {row['n_lin']:4d} | {row['n_params']:8,d} | {row['max_abs']:7.4f} | "
                f"{row['ch_max_over_med']:10.2f}x | {row['pt_rel_err_pct']:16.3f}% | {row['pc_rel_err_pct']:17.3f}% |"
            )


if __name__ == "__main__":
    main()
