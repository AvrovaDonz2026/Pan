#!/usr/bin/env python3
"""
Converged CPU PoC #3 (1,500 steps): FP32 vs PTQ Dynamic INT8 vs Late Weight-Only QAT
vs Late Weight+Activation STE QAT at high convergence (`poc_qat_gap_long.py`).

Protocol:
  - Exact synthetic bilingual dataset (seed=42, V=256, 4,000 train / 400 val) and
    B-det (Top-4 detached soft feedback) 4L Enc + 1L CTC + 1L Refine backbone
    (d_model=128, n_heads=4, d_ff=256, ctc_upsample=2) from poc_refine_feedback.py / poc_qat_gap.py.
  - Single-threaded CPU execution: torch.set_num_threads(1), OMP_WAIT_POLICY=PASSIVE.
  - Branching 1,500-step schedule (bs=48, AdamW, lr=4e-3, 100-step warmup + cosine decay
    to min_lr_ratio=0.025):
      * Shared FP32 trunk: steps 1..1,275 (85%), logging val metrics at steps 350, 750, 1275
        and capturing weight/activation outlier stats at step 350.
      * From the exact step-1,275 checkpoint (cloned model + optimizer state, identical
        final-225-step batch stream for steps 1,276..1,500):
          - Branch 1 (FP32 Baseline): continue FP32 -> eval FP32 & PTQ Dynamic INT8
          - Branch 2 (Late Weight-Only QAT): per-channel weight INT8 STE -> unwrap -> Dynamic INT8
          - Branch 3 (Late W+A STE QAT): per-channel weight INT8 STE + per-tensor dynamic
            asymmetric quint8 activation STE -> unwrap -> Dynamic INT8
  - Reports weight Max|W| & activation outlier growth (step 1,500 vs step 350) plus full
    Full-Vocab and Shortlist tables with S1/S2 mean|Δ|, max|Δ|, Top-1%, L2 CTC, 1-WER,
    Token F1, Exact Match %, and Adj. Rep. Err %.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import math
import random
import sys
import time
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
    NMTConfig,
    QATLinear,
    count_unique_parameters,
    fake_quant_per_channel_int8,
)
from poc_qat_gap import (
    DetailedEvalResult,
    analyze_weight_quant_diagnostics,
    collect_full_vocab_logits,
    count_linear_types,
    evaluate_full_vocab_with_drift,
    evaluate_shortlist_with_drift,
    quantize_dynamic_with_keep_fp32,
    unwrap_qat_to_linear,
)
from poc_refine_feedback import (
    CTCRefineVariantNMT,
    build_synthetic_translation_dataset,
    collate_pairs,
)
from shortlist_and_quant import LexicalShortlistBuilder


# ---------------------------------------------------------------------------
# 1. Weight + Activation STE QAT Layer (matches PyTorch quantize_dynamic)
# ---------------------------------------------------------------------------

def fake_quant_per_tensor_quint8_dynamic(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Per-tensor dynamic asymmetric quint8 ([0, 255]) fake quantization with STE,
    matching PyTorch `torch.ao.nn.quantized.dynamic.Linear` input activation quantization:
      min_val = min(0, x.min()), max_val = max(0, x.max())
      scale   = max((max_val - min_val) / 255.0, eps)
      zp      = clamp(round(-min_val / scale), 0, 255)
      x_q     = (clamp(round(x / scale) + zp, 0, 255) - zp) * scale
    """
    x_det = x.detach()
    min_val = torch.minimum(x_det.amin(), torch.zeros((), device=x.device, dtype=x.dtype))
    max_val = torch.maximum(x_det.amax(), torch.zeros((), device=x.device, dtype=x.dtype))
    scale = ((max_val - min_val) / 255.0).clamp(min=eps)
    zero_point = torch.clamp(torch.round(-min_val / scale), 0.0, 255.0)
    q = torch.clamp(torch.round(x / scale) + zero_point, 0.0, 255.0)
    x_dq = (q - zero_point) * scale
    return x + (x_dq - x).detach()


class QATWeightActLinear(QATLinear):
    """
    Subclass of `QATLinear` applying both per-channel symmetric INT8 weight STE and
    per-tensor dynamic asymmetric quint8 activation STE on linear inputs.
    Preserves exact Parameter identity (`weight`, `bias`) for tied embeddings & AdamW state.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            x = fake_quant_per_tensor_quint8_dynamic(input)
            w = fake_quant_per_channel_int8(self.weight)
        else:
            x = input
            w = self.weight
        return F.linear(x, w, self.bias)


def enable_weight_act_qat(module: nn.Module, enabled: bool = True) -> int:
    """Recursively wrap `nn.Linear` submodules with `QATWeightActLinear` preserving Parameter identity."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATWeightActLinear):
            child.qat_enabled = enabled
            count += 1
        elif isinstance(child, nn.Linear):
            setattr(module, name, QATWeightActLinear.from_linear(child, qat_enabled=enabled))
            count += 1
        else:
            count += enable_weight_act_qat(child, enabled=enabled)
    if hasattr(module, "lm_head") and hasattr(module, "embed"):
        assert module.lm_head.weight is module.embed.weight, "Weight tying broken after W+A QAT wrapping!"
    if hasattr(module, "qat_enabled"):
        module.qat_enabled = enabled
    return count


# ---------------------------------------------------------------------------
# 2. LR Schedule & Outlier Diagnostics
# ---------------------------------------------------------------------------

def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.inference_mode()
def analyze_activation_outliers(
    model: CTCRefineVariantNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    groups: Sequence[str],
    batch_size: int = 64,
) -> Dict[str, Dict[str, float]]:
    """
    Collect linear-input activation outlier statistics across the validation set for each
    module group and globally:
      - max_abs: global maximum |X|
      - p999_abs: 99.9th percentile |X|
      - rms: root-mean-square magnitude
      - peak_to_rms: max_abs / rms (outlier sharpness)
      - act_quint8_rel_err_pct: mean relative L2 quantization error under per-tensor quint8 (%)
    """
    model.eval()
    group_stats: Dict[str, Dict[str, List[float]]] = {
        g: {"max_abs": [], "sq_sum": [], "count": [], "rel_err": [], "samples": []}
        for g in list(groups) + ["ALL"]
    }

    hooks = []

    def _make_hook(grp_name: str):
        def _pre_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...]):
            x = inputs[0].detach().float()
            abs_x = x.abs()
            mx = float(abs_x.max().item())
            sq = float((x * x).sum().item())
            cnt = int(x.numel())

            # Per-tensor dynamic quint8 rounding error (matching quantize_dynamic)
            x_min = min(0.0, float(x.min().item()))
            x_max = max(0.0, float(x.max().item()))
            scale = max((x_max - x_min) / 255.0, 1e-8)
            zp = float(min(255.0, max(0.0, round(-x_min / scale))))
            q = torch.clamp(torch.round(x / scale) + zp, 0.0, 255.0)
            x_dq = (q - zp) * scale
            rel_err = float((x - x_dq).norm().item()) / (float(x.norm().item()) + 1e-12) * 100.0

            # Subsample up to 4096 values per call for accurate p99.9 estimation
            flat = abs_x.reshape(-1)
            if flat.numel() > 4096:
                stride = max(1, flat.numel() // 4096)
                samp = flat[::stride][:4096].cpu().numpy()
            else:
                samp = flat.cpu().numpy()

            for key in (grp_name, "ALL"):
                group_stats[key]["max_abs"].append(mx)
                group_stats[key]["sq_sum"].append(sq)
                group_stats[key]["count"].append(cnt)
                group_stats[key]["rel_err"].append(rel_err)
                group_stats[key]["samples"].append(samp)

        return _pre_hook

    for grp in groups:
        sub = getattr(model, grp)
        if isinstance(sub, nn.Linear):
            hooks.append(sub.register_forward_pre_hook(_make_hook(grp)))
        else:
            for mod in sub.modules():
                if isinstance(mod, nn.Linear):
                    hooks.append(mod.register_forward_pre_hook(_make_hook(grp)))

    try:
        for start in range(0, len(val_pairs), batch_size):
            batch = val_pairs[start : start + batch_size]
            src, src_mask, _, _, _ = collate_pairs(batch, pad_id=model.cfg.pad_id)
            model.forward_ctc_refine(src, src_mask=src_mask)
    finally:
        for h in hooks:
            h.remove()

    summary: Dict[str, Dict[str, float]] = {}
    for key, d in group_stats.items():
        tot_sq = sum(d["sq_sum"])
        tot_cnt = max(1, sum(d["count"]))
        rms = math.sqrt(tot_sq / tot_cnt)
        mx = max(d["max_abs"]) if d["max_abs"] else 0.0
        all_s = np.concatenate(d["samples"]) if d["samples"] else np.array([0.0])
        p999 = float(np.percentile(all_s, 99.9))
        summary[key] = {
            "max_abs": mx,
            "p999_abs": p999,
            "rms": rms,
            "peak_to_rms": mx / max(rms, 1e-12),
            "act_quint8_rel_err_pct": float(np.mean(d["rel_err"])) if d["rel_err"] else 0.0,
        }
    return summary


# ---------------------------------------------------------------------------
# 3. Training Step Helper & Branch Runner
# ---------------------------------------------------------------------------

def run_training_steps(
    model: CTCRefineVariantNMT,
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
    snapshot_step_350: bool = False,
) -> Tuple[List[Dict[str, float]], Optional[CTCRefineVariantNMT], float]:
    """Run steps `start_step..end_step` inclusive; optionally log val metrics and snapshot step 350."""
    ctc_loss_fn = nn.CTCLoss(blank=model.cfg.pad_id, reduction="mean", zero_infinity=True)
    log_set = set(log_steps)
    logs: List[Dict[str, float]] = []
    model_at_350: Optional[CTCRefineVariantNMT] = None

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
            eval_res = evaluate_full_vocab_with_drift(model, val_pairs, ref_logits=None)
            elapsed = time.perf_counter() - t0
            logs.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "l1_ctc": eval_res.loss1,
                    "l2_ctc": eval_res.loss2,
                    "edit_acc_s2": eval_res.edit_acc_s2,
                    "f1_s2": eval_res.f1_s2,
                    "em_s2": eval_res.em_s2,
                    "adj_rep_err_s2": eval_res.adj_rep_err_s2,
                    "elapsed_s": elapsed,
                }
            )
            print(
                f"  [Step {step:4d}/{total_steps}] lr={cur_lr:.6f} | L2 CTC={eval_res.loss2:.4f} | "
                f"1-WER={eval_res.edit_acc_s2:6.2f}% | Tok F1={eval_res.f1_s2:6.2f}% | "
                f"EM={eval_res.em_s2:5.2f}% | AdjRepErr={eval_res.adj_rep_err_s2:.3f}% ({elapsed:.1f}s)",
                flush=True,
            )
            if snapshot_step_350 and step == 350:
                model_at_350 = copy.deepcopy(model).to("cpu").eval()
            model.train()

    elapsed_total = time.perf_counter() - t0
    model.eval()
    return logs, model_at_350, elapsed_total


def clone_checkpoint(
    model: CTCRefineVariantNMT,
    optimizer: torch.optim.Optimizer,
    lr: float,
) -> Tuple[CTCRefineVariantNMT, torch.optim.AdamW]:
    """Deep-copy model and AdamW optimizer state cleanly while preserving weight tying."""
    m_copy = copy.deepcopy(model).to("cpu")
    assert m_copy.lm_head.weight is m_copy.embed.weight, "Weight tying broken on checkpoint clone!"
    opt_copy = torch.optim.AdamW(m_copy.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    opt_copy.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return m_copy, opt_copy


# ---------------------------------------------------------------------------
# 4. Main Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(1)

    SEED = 42
    TOTAL_STEPS = 1500
    BRANCH_STEP = 1275  # Steps 1..1275 (85%) shared FP32 trunk; Steps 1276..1500 (15%) 3 branches
    BATCH_SIZE = 48
    LR = 4e-3
    WARMUP_STEPS = 100
    MIN_LR_RATIO = 0.025
    GROUPS = ("encoder_layers", "ctc_layers", "ctc_upsample_proj", "refine_fuse", "refine_layers", "lm_head")

    print("=" * 118, flush=True)
    print("Converged CPU PoC #3 (1,500 steps): FP32 vs PTQ INT8 vs Late Weight-Only QAT vs Late W+A STE QAT")
    print("=" * 118, flush=True)
    print(
        f"[Runtime] PyTorch {torch.__version__} | qengine={torch.backends.quantized.engine} | "
        f"threads={torch.get_num_threads()} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}",
        flush=True,
    )

    # 1. Exact synthetic bilingual dataset & 1,500-step deterministic batch stream
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=4000, n_val=400, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs)}, Val={len(val_pairs)}, V=256 (Zipfian) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f})",
        flush=True,
    )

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

    # Sentence-level lexical shortlist (same config as poc_qat_gap.py)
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
        f"token_cov={sl_stats.token_coverage_pct:.2f}% | sent_full_cov={sl_stats.sentence_full_coverage_pct:.2f}%",
        flush=True,
    )

    # 2. Backbone initialization (B-det, 4L Enc + 1L CTC + 1L Refine)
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
    trunk_model = CTCRefineVariantNMT(cfg_small, variant="B_det", topk=4)
    n_plain_base, _, _ = count_linear_types(trunk_model)
    print(
        f"[Backbone] B-det (Top-4 Soft Embed, detached) | 4L Enc + 1L CTC + 1L Refine | "
        f"d_model=128, n_heads=4, d_ff=256, ctc_upsample=2 | params={count_unique_parameters(trunk_model):,} | "
        f"total_linear_layers={n_plain_base}",
        flush=True,
    )
    print(
        f"[Schedule] total_steps={TOTAL_STEPS}, branch_step={BRANCH_STEP} (85%/15%), bs={BATCH_SIZE}, "
        f"lr={LR}, warmup={WARMUP_STEPS}, min_lr_ratio={MIN_LR_RATIO} "
        f"(LR@1276={get_lr(BRANCH_STEP + 1, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO):.6f}, "
        f"LR@1500={get_lr(TOTAL_STEPS, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO):.6f})",
        flush=True,
    )

    # 3. Shared FP32 Trunk (Steps 1..1,275)
    print("\n[Phase 1] Training Shared FP32 Trunk (steps 1..1,275)...", flush=True)
    trunk_opt = torch.optim.AdamW(trunk_model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    trunk_logs, model_at_350, trunk_time = run_training_steps(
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
        log_steps=(350, 750, 1275),
        snapshot_step_350=True,
    )
    assert model_at_350 is not None
    print(f"  Done Shared FP32 Trunk in {trunk_time:.1f}s", flush=True)

    # 4. Branch 1: FP32 Baseline (steps 1,276..1,500)
    print("\n[Phase 2 - Branch 1] FP32 Baseline (steps 1,276..1,500)...", flush=True)
    b1_model, b1_opt = clone_checkpoint(trunk_model, trunk_opt, lr=LR)
    _, _, b1_time = run_training_steps(
        b1_model,
        b1_opt,
        train_batches,
        start_step=BRANCH_STEP + 1,
        end_step=TOTAL_STEPS,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(1500,),
    )
    print(f"  Done Branch 1 (FP32) in {b1_time:.1f}s", flush=True)

    # 5. Branch 2: Late Weight-Only QAT (steps 1,276..1,500)
    print("\n[Phase 2 - Branch 2] Late Weight-Only QAT (steps 1,276..1,500)...", flush=True)
    b2_model, b2_opt = clone_checkpoint(trunk_model, trunk_opt, lr=LR)
    b2_opt_pids = {id(p) for pg in b2_opt.param_groups for p in pg["params"]}
    n_wrapped_b2 = b2_model.enable_qat(True)
    assert n_wrapped_b2 == n_plain_base, f"Expected {n_plain_base} wrapped, got {n_wrapped_b2}"
    assert {id(p) for p in b2_model.parameters()} == b2_opt_pids, "B2 AdamW param identity broken!"
    _, _, b2_time = run_training_steps(
        b2_model,
        b2_opt,
        train_batches,
        start_step=BRANCH_STEP + 1,
        end_step=TOTAL_STEPS,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(1500,),
    )
    print(f"  Done Branch 2 (Late Weight-Only QAT) in {b2_time:.1f}s", flush=True)

    # 6. Branch 3: Late Weight + Activation STE QAT (steps 1,276..1,500)
    print("\n[Phase 2 - Branch 3] Late Weight + Activation STE QAT (steps 1,276..1,500)...", flush=True)
    b3_model, b3_opt = clone_checkpoint(trunk_model, trunk_opt, lr=LR)
    b3_opt_pids = {id(p) for pg in b3_opt.param_groups for p in pg["params"]}
    n_wrapped_b3 = enable_weight_act_qat(b3_model, True)
    assert n_wrapped_b3 == n_plain_base, f"Expected {n_plain_base} wrapped, got {n_wrapped_b3}"
    assert {id(p) for p in b3_model.parameters()} == b3_opt_pids, "B3 AdamW param identity broken!"
    _, _, b3_time = run_training_steps(
        b3_model,
        b3_opt,
        train_batches,
        start_step=BRANCH_STEP + 1,
        end_step=TOTAL_STEPS,
        total_steps=TOTAL_STEPS,
        base_lr=LR,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        val_pairs=val_pairs,
        log_steps=(1500,),
    )
    print(f"  Done Branch 3 (Late W+A STE QAT) in {b3_time:.1f}s", flush=True)

    # 7. Unwrap & Convert to Dynamic INT8
    ptq_int8 = quantize_dynamic_with_keep_fp32(b1_model, keep_fp32_groups=())

    b2_fp32_unwrapped = unwrap_qat_to_linear(b2_model)
    b2_int8 = quantize_dynamic_with_keep_fp32(b2_fp32_unwrapped, keep_fp32_groups=())

    b3_fp32_unwrapped = unwrap_qat_to_linear(b3_model)
    b3_int8 = quantize_dynamic_with_keep_fp32(b3_fp32_unwrapped, keep_fp32_groups=())

    print("\n[Verification] Linear Module Counts (plain_FP32, QATLinear/WA, DynamicQuantizedLinear):", flush=True)
    for label, mod in [
        ("B1: FP32 Baseline", b1_model),
        ("B1: PTQ Dynamic INT8", ptq_int8),
        ("B2: W-QAT Fake-Quant", b2_model),
        ("B2: W-QAT Unwrapped FP32", b2_fp32_unwrapped),
        ("B2: W-QAT -> Dynamic INT8", b2_int8),
        ("B3: W+A-QAT Fake-Quant", b3_model),
        ("B3: W+A-QAT Unwrapped FP32", b3_fp32_unwrapped),
        ("B3: W+A-QAT -> Dynamic INT8", b3_int8),
    ]:
        c_p, c_q, c_i = count_linear_types(mod)
        print(f"  {label:<28}: plain={c_p:2d}, qat={c_q:2d}, int8={c_i:2d}", flush=True)

    # 8. Evaluate All Regimes (Full Vocab)
    ref_b1_full = collect_full_vocab_logits(b1_model, val_pairs)
    ref_b2_full = collect_full_vocab_logits(b2_fp32_unwrapped, val_pairs)
    ref_b3_full = collect_full_vocab_logits(b3_fp32_unwrapped, val_pairs)

    full_rows: List[Tuple[str, str, DetailedEvalResult]] = [
        ("FP32 Baseline (B1)", "self", evaluate_full_vocab_with_drift(b1_model, val_pairs, ref_logits=ref_b1_full)),
        ("PTQ Dynamic INT8 (B1)", "vs B1 FP32", evaluate_full_vocab_with_drift(ptq_int8, val_pairs, ref_logits=ref_b1_full)),
        ("W-QAT Unwrapped FP32 (B2)", "self", evaluate_full_vocab_with_drift(b2_fp32_unwrapped, val_pairs, ref_logits=ref_b2_full)),
        ("W-QAT Fake-Quant (B2)", "vs B2 FP32", evaluate_full_vocab_with_drift(b2_model, val_pairs, ref_logits=ref_b2_full)),
        ("W-QAT -> Dyn INT8 (B2)", "vs B2 FP32", evaluate_full_vocab_with_drift(b2_int8, val_pairs, ref_logits=ref_b2_full)),
        ("W+A-QAT Unwrapped FP32 (B3)", "self", evaluate_full_vocab_with_drift(b3_fp32_unwrapped, val_pairs, ref_logits=ref_b3_full)),
        ("W+A-QAT Fake-Quant (B3)", "vs B3 FP32", evaluate_full_vocab_with_drift(b3_model, val_pairs, ref_logits=ref_b3_full)),
        ("W+A-QAT -> Dyn INT8 (B3)", "vs B3 FP32", evaluate_full_vocab_with_drift(b3_int8, val_pairs, ref_logits=ref_b3_full)),
    ]

    # 9. Evaluate All Regimes (Shortlist Active)
    b1_sl_res, ref_b1_sl = evaluate_shortlist_with_drift(b1_model, val_pairs, val_shortlists, ref_sl_logits=None)
    ptq_sl_res, _ = evaluate_shortlist_with_drift(ptq_int8, val_pairs, val_shortlists, ref_sl_logits=ref_b1_sl)

    b2_unw_sl, ref_b2_sl = evaluate_shortlist_with_drift(b2_fp32_unwrapped, val_pairs, val_shortlists, ref_sl_logits=None)
    b2_fq_sl, _ = evaluate_shortlist_with_drift(b2_model, val_pairs, val_shortlists, ref_sl_logits=ref_b2_sl)
    b2_int8_sl, _ = evaluate_shortlist_with_drift(b2_int8, val_pairs, val_shortlists, ref_sl_logits=ref_b2_sl)

    b3_unw_sl, ref_b3_sl = evaluate_shortlist_with_drift(b3_fp32_unwrapped, val_pairs, val_shortlists, ref_sl_logits=None)
    b3_fq_sl, _ = evaluate_shortlist_with_drift(b3_model, val_pairs, val_shortlists, ref_sl_logits=ref_b3_sl)
    b3_int8_sl, _ = evaluate_shortlist_with_drift(b3_int8, val_pairs, val_shortlists, ref_sl_logits=ref_b3_sl)

    sl_rows: List[Tuple[str, str, DetailedEvalResult]] = [
        ("FP32 Baseline (B1, SL)", "self", b1_sl_res),
        ("PTQ Dynamic INT8 (B1, SL)", "vs B1 SL", ptq_sl_res),
        ("W-QAT Unwrapped (B2, SL)", "self", b2_unw_sl),
        ("W-QAT Fake-Quant (B2, SL)", "vs B2 SL", b2_fq_sl),
        ("W-QAT -> Dyn INT8 (B2, SL)", "vs B2 SL", b2_int8_sl),
        ("W+A-QAT Unwrapped (B3, SL)", "self", b3_unw_sl),
        ("W+A-QAT Fake-Quant (B3, SL)", "vs B3 SL", b3_fq_sl),
        ("W+A-QAT -> Dyn INT8 (B3, SL)", "vs B3 SL", b3_int8_sl),
    ]

    # 10. Print Tables
    print("\n" + "=" * 118)
    print("TABLE 0: Shared FP32 Trunk Convergence Trajectory (Steps 1..1,275 -> Branch 1 Step 1,500)")
    print("=" * 118)
    print(f"| {'Step':>6} | {'LR':>10} | {'L1 CTC':>7} | {'L2 CTC':>7} | {'1-WER (%)':>9} | {'Tok F1 (%)':>10} | {'EM (%)':>7} | {'AdjRepErr':>9} |")
    print("|" + "-" * 8 + "|" + "-" * 12 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 11 + "|" + "-" * 12 + "|" + "-" * 9 + "|" + "-" * 11 + "|")
    for row in trunk_logs:
        print(
            f"| {row['step']:6d} | {row['lr']:10.6f} | {row['l1_ctc']:7.4f} | {row['l2_ctc']:7.4f} | "
            f"{row['edit_acc_s2']:9.2f} | {row['f1_s2']:10.2f} | {row['em_s2']:7.2f} | {row['adj_rep_err_s2']:8.3f}% |"
        )
    b1_end = full_rows[0][2]
    print(
        f"| {1500:6d} | {get_lr(1500, TOTAL_STEPS, LR, WARMUP_STEPS, MIN_LR_RATIO):10.6f} | "
        f"{b1_end.loss1:7.4f} | {b1_end.loss2:7.4f} | {b1_end.edit_acc_s2:9.2f} | "
        f"{b1_end.f1_s2:10.2f} | {b1_end.em_s2:7.2f} | {b1_end.adj_rep_err_s2:8.3f}% |"
    )

    def _print_regime_table(title: str, rows: List[Tuple[str, str, DetailedEvalResult]]):
        print("\n" + "=" * 136)
        print(title)
        print("=" * 136)
        print(
            f"| {'Regime':<28} | {'Drift Ref':<10} | {'L2 CTC':>7} | {'1-WER (%)':>9} | {'Tok F1 (%)':>10} | "
            f"{'EM (%)':>6} | {'AdjRepErr':>9} | {'S1 mean|Δ|':>10} | {'S1 max|Δ|':>9} | {'S1 Top1%':>8} | "
            f"{'S2 mean|Δ|':>10} | {'S2 max|Δ|':>9} | {'S2 Top1%':>8} |"
        )
        print(
            "|" + "-" * 30 + "|" + "-" * 12 + "|" + "-" * 9 + "|" + "-" * 11 + "|" + "-" * 12 + "|" +
            "-" * 8 + "|" + "-" * 11 + "|" + "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|" +
            "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|"
        )
        for name, ref_lbl, r in rows:
            print(
                f"| {name:<28} | {ref_lbl:<10} | {r.loss2:7.4f} | {r.edit_acc_s2:9.2f} | {r.f1_s2:10.2f} | "
                f"{r.em_s2:6.2f} | {r.adj_rep_err_s2:8.3f}% | {r.s1_mean_abs:10.4f} | {r.s1_max_abs:9.3f} | "
                f"{r.s1_top1_agree:7.2f}% | {r.s2_mean_abs:10.4f} | {r.s2_max_abs:9.3f} | {r.s2_top1_agree:7.2f}% |"
            )

    _print_regime_table("TABLE 1A: Full Vocab (V=256) Regime Comparison at Step 1,500 (400 Held-Out Sentences)", full_rows)
    _print_regime_table("TABLE 1B: Lexical Shortlist Regime Comparison at Step 1,500 (400 Held-Out Sentences)", sl_rows)

    # 11. Weight Max|W| & Activation Outlier Growth: Step 350 vs Step 1,500 (B1 FP32, B2 W-QAT, B3 W+A-QAT)
    w_350 = {r["group"]: r for r in analyze_weight_quant_diagnostics(model_at_350, GROUPS)}
    w_1500_b1 = {r["group"]: r for r in analyze_weight_quant_diagnostics(b1_model, GROUPS)}
    w_1500_b2 = {r["group"]: r for r in analyze_weight_quant_diagnostics(b2_fp32_unwrapped, GROUPS)}
    w_1500_b3 = {r["group"]: r for r in analyze_weight_quant_diagnostics(b3_fp32_unwrapped, GROUPS)}

    a_350 = analyze_activation_outliers(model_at_350, val_pairs, GROUPS)
    a_1500_b1 = analyze_activation_outliers(b1_model, val_pairs, GROUPS)
    a_1500_b2 = analyze_activation_outliers(b2_fp32_unwrapped, val_pairs, GROUPS)
    a_1500_b3 = analyze_activation_outliers(b3_fp32_unwrapped, val_pairs, GROUPS)

    print("\n" + "=" * 124)
    print("TABLE 2A: Weight Max|W| & Quantization Error Growth — Step 350 vs Step 1,500")
    print("=" * 124)
    print(
        f"| {'Group':<18} | {'Step350 Max|W|':>14} | {'B1-1500 Max|W|':>14} | {'Growth':>7} | "
        f"{'B2-1500 Max|W|':>14} | {'B3-1500 Max|W|':>14} | {'350->1500 PC Err%':>17} | {'350->1500 ChMax/Med':>19} |"
    )
    print(
        "|" + "-" * 20 + "|" + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 9 + "|" +
        "-" * 16 + "|" + "-" * 16 + "|" + "-" * 19 + "|" + "-" * 21 + "|"
    )
    for g in GROUPS:
        r350, r1, r2, r3 = w_350[g], w_1500_b1[g], w_1500_b2[g], w_1500_b3[g]
        growth = r1["max_abs"] / max(r350["max_abs"], 1e-12)
        print(
            f"| {g:<18} | {r350['max_abs']:14.4f} | {r1['max_abs']:14.4f} | {growth:6.2f}x | "
            f"{r2['max_abs']:14.4f} | {r3['max_abs']:14.4f} | "
            f"{r350['pc_rel_err_pct']:6.3f}% -> {r1['pc_rel_err_pct']:6.3f}% | "
            f"{r350['ch_max_over_med']:7.2f}x -> {r1['ch_max_over_med']:7.2f}x |"
        )
    gmax_350 = max(w_350[g]["max_abs"] for g in GROUPS)
    gmax_b1 = max(w_1500_b1[g]["max_abs"] for g in GROUPS)
    gmax_b2 = max(w_1500_b2[g]["max_abs"] for g in GROUPS)
    gmax_b3 = max(w_1500_b3[g]["max_abs"] for g in GROUPS)
    print(
        f"| {'GLOBAL MAX':<18} | {gmax_350:14.4f} | {gmax_b1:14.4f} | {gmax_b1 / max(gmax_350, 1e-12):6.2f}x | "
        f"{gmax_b2:14.4f} | {gmax_b3:14.4f} | {'—':>17} | {'—':>19} |"
    )

    print("\n" + "=" * 136)
    print("TABLE 2B: Linear-Input Activation Outlier Growth — Step 350 vs Step 1,500 (Val Set)")
    print("=" * 136)
    print(
        f"| {'Group':<18} | {'350 Max|X|':>10} | {'B1 Max|X|':>10} | {'Growth':>7} | {'B2 Max|X|':>10} | "
        f"{'B3 Max|X|':>10} | {'350->B1 P99.9|X|':>18} | {'350->B1 Peak/RMS':>18} | {'350->B1->B3 q8 Err%':>21} |"
    )
    print(
        "|" + "-" * 20 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 9 + "|" + "-" * 12 + "|" +
        "-" * 12 + "|" + "-" * 20 + "|" + "-" * 20 + "|" + "-" * 23 + "|"
    )
    for g in list(GROUPS) + ["ALL"]:
        s350, s1, s2, s3 = a_350[g], a_1500_b1[g], a_1500_b2[g], a_1500_b3[g]
        growth = s1["max_abs"] / max(s350["max_abs"], 1e-12)
        print(
            f"| {g:<18} | {s350['max_abs']:10.3f} | {s1['max_abs']:10.3f} | {growth:6.2f}x | {s2['max_abs']:10.3f} | "
            f"{s3['max_abs']:10.3f} | {s350['p999_abs']:7.3f} -> {s1['p999_abs']:7.3f} | "
            f"{s350['peak_to_rms']:6.2f}x -> {s1['peak_to_rms']:6.2f}x | "
            f"{s350['act_quint8_rel_err_pct']:5.3f}->{s1['act_quint8_rel_err_pct']:5.3f}->{s3['act_quint8_rel_err_pct']:5.3f}% |"
        )

    print(f"\n[Done] Total wall time: trunk={trunk_time:.1f}s, B1={b1_time:.1f}s, B2={b2_time:.1f}s, B3={b3_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
