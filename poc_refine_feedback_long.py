#!/usr/bin/env python3
"""
Converged CPU PoC #2 (1,500 steps): 2-Step CTC-Refine Step-2 Feedback Comparison
(`poc_refine_feedback_long.py`)

Reuses the exact synthetic bilingual dataset (seed=42, V=256, 4,000 train / 400 val)
and 4L Enc + 1L CTC + 1L Refine (d_model=128, n_heads=4, d_ff=256, ctc_upsample=2)
backbone from `poc_refine_feedback.py` without modifying any existing repo files.

Compares three Step-2 feedback variants from identical initial `state_dict` and
identical batch stream over 1,500 steps (bs=48, AdamW, lr=4e-3, 100-step warmup +
cosine decay to min_lr_ratio=0.025, loss = L1_ctc + L2_ctc):
  - Variant A     : Hard argmax (`logits1.detach()`).
  - Variant B-det : Top-4 soft probability embedding (`logits1.detach()`).
  - Variant C     : Top-4 soft + detached confidence residual gate
                    (`conf * h1 + (1 - conf) * h2_refined`).

Evaluates on the 400-sentence held-out validation set at steps 350, 750, 1100, 1500.
"""

from __future__ import annotations

import os

# Set passive wait policy and single-threaded BLAS/OpenMP before importing torch
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from model import NMTConfig, count_unique_parameters
from poc_refine_feedback import (
    CTCRefineVariantNMT,
    EvalMetrics,
    build_synthetic_translation_dataset,
    collate_pairs,
    evaluate_model,
)


def train_variant_with_checkpoints(
    variant: str,
    cfg: NMTConfig,
    base_state_dict: Dict[str, torch.Tensor],
    train_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    steps: int = 1500,
    eval_steps: Sequence[int] = (350, 750, 1100, 1500),
    lr: float = 4e-3,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.025,
    seed: int = 42,
) -> Dict[int, EvalMetrics]:
    torch.manual_seed(seed)
    model = CTCRefineVariantNMT(cfg, variant=variant, topk=4)
    model.load_state_dict(copy.deepcopy(base_state_dict), strict=True)
    assert model.lm_head.weight is model.embed.weight

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01
    )
    ctc_loss_fn = nn.CTCLoss(blank=cfg.pad_id, reduction="mean", zero_infinity=True)
    eval_step_set = set(eval_steps)
    ckpt_metrics: Dict[int, EvalMetrics] = {}

    cum_train_time = 0.0
    model.train()
    for step in range(1, steps + 1):
        t_step0 = time.perf_counter()

        if step <= warmup_steps:
            cur_lr = lr * (step / max(1, warmup_steps))
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = lr * (
                min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        src, src_mask, tgt, src_lens, tgt_lens = train_batches[(step - 1) % len(train_batches)]
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * cfg.ctc_upsample
        l1 = ctc_loss_fn(
            F.log_softmax(logits1.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens
        )
        l2 = ctc_loss_fn(
            F.log_softmax(logits2.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens
        )
        loss = l1 + l2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        cum_train_time += time.perf_counter() - t_step0

        if step in eval_step_set:
            m = evaluate_model(model, val_pairs, ctc_loss_fn)
            m.train_time_s = cum_train_time
            ckpt_metrics[step] = m
            print(
                f"  [{variant:<5} | step {step:4d}] train={cum_train_time:6.1f}s | lr={cur_lr:.5f} | "
                f"L1={m.loss1:.4f} L2={m.loss2:.4f} (d={m.loss_delta:+.4f}) | "
                f"1-WER={m.edit_acc_s1:5.2f}->{m.edit_acc_s2:5.2f}% | "
                f"F1={m.f1_s1:5.2f}->{m.f1_s2:5.2f}% | "
                f"EM={m.em_s1:5.2f}->{m.em_s2:5.2f}% | "
                f"RepErr={m.adj_rep_err_s1:.3f}->{m.adj_rep_err_s2:.3f}% | "
                f"LenMAE={m.len_mae_s1:.3f}->{m.len_mae_s2:.3f}",
                flush=True,
            )
            model.train()

    return ckpt_metrics


def main() -> None:
    torch.set_num_threads(1)

    SEED = 42
    STEPS = 1500
    EVAL_STEPS = (350, 750, 1100, 1500)
    BATCH_SIZE = 48
    LR = 4e-3
    WARMUP_STEPS = 100
    MIN_LR_RATIO = 0.025

    print("=" * 112, flush=True)
    print(
        "Converged CPU PoC #2 (1,500 steps): 2-Step CTC-Refine Step-2 Feedback Comparison",
        flush=True,
    )
    print(
        f"OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')} | "
        f"torch.get_num_threads()={torch.get_num_threads()}",
        flush=True,
    )
    print("=" * 112, flush=True)

    # 1. Exact synthetic bilingual dataset from poc_refine_feedback.py
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=4000, n_val=400, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs)}, Val={len(val_pairs)}, V=256 (Zipfian) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f}), "
        f"avg |len_tgt - len_src|={ds_stats['avg_abs_len_diff']:.2f}",
        flush=True,
    )

    # Identical fixed-order batch stream across all variants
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

    # 2. Shared initial model state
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
    base_model = CTCRefineVariantNMT(cfg_small, variant="A", topk=4)
    base_state = copy.deepcopy(base_model.state_dict())
    print(
        f"[Backbone] 4L Enc + 1L CTC + 1L Refine | d_model=128, n_heads=4, d_ff=256, "
        f"ctc_upsample=2 | params={count_unique_parameters(base_model):,} | "
        f"steps={STEPS}, bs={BATCH_SIZE}, lr={LR}, warmup={WARMUP_STEPS}, min_lr_ratio={MIN_LR_RATIO}",
        flush=True,
    )

    variants = [
        ("A", "Variant A (Hard argmax, detached)"),
        ("B_det", "Variant B-det (Top-4 soft, detached)"),
        ("C", "Variant C (Top-4 soft + conf residual gate)"),
    ]

    all_results: Dict[str, Dict[int, EvalMetrics]] = {}
    t_all = time.perf_counter()
    for code, label in variants:
        print(f"\n--- Training {label} ---", flush=True)
        all_results[code] = train_variant_with_checkpoints(
            variant=code,
            cfg=cfg_small,
            base_state_dict=base_state,
            train_batches=train_batches,
            val_pairs=val_pairs,
            steps=STEPS,
            eval_steps=EVAL_STEPS,
            lr=LR,
            warmup_steps=WARMUP_STEPS,
            min_lr_ratio=MIN_LR_RATIO,
            seed=SEED,
        )

    total_wall = time.perf_counter() - t_all
    print(f"\n[Total Wall Time] {total_wall:.1f}s across {len(variants)} variants", flush=True)

    # 3. Print Complete Convergence Curve Table
    print("\n=== Complete Convergence Curve Table (400 Held-Out Sentences, S1 -> S2) ===")
    header = (
        f"| {'Step':>4} | {'Variant':<7} | {'L1 CTC':>7} | {'L2 CTC':>7} | {'dLoss':>7} | "
        f"{'1-WER S1->S2 (%)':>17} | {'Token F1 S1->S2 (%)':>19} | {'EM S1->S2 (%)':>15} | "
        f"{'AdjRepErr S1->S2 (%)':>20} | {'LenMAE S1->S2':>15} | {'Train(s)':>8} |"
    )
    sep = (
        "|" + "-" * 6 + "|" + "-" * 9 + "|" + ("-" * 9 + "|") * 3
        + "-" * 19 + "|" + "-" * 21 + "|" + "-" * 17 + "|" + "-" * 22 + "|" + "-" * 17 + "|" + "-" * 10 + "|"
    )
    print(header)
    print(sep)
    for step in EVAL_STEPS:
        for code, _ in variants:
            m = all_results[code][step]
            disp = "B-det" if code == "B_det" else code
            print(
                f"| {step:4d} | {disp:<7} | {m.loss1:7.4f} | {m.loss2:7.4f} | {m.loss_delta:+7.4f} | "
                f"{m.edit_acc_s1:6.2f} -> {m.edit_acc_s2:6.2f} | "
                f"{m.f1_s1:6.2f} -> {m.f1_s2:6.2f} | "
                f"{m.em_s1:5.2f} -> {m.em_s2:5.2f} | "
                f"{m.adj_rep_err_s1:7.3f} -> {m.adj_rep_err_s2:7.3f} | "
                f"{m.len_mae_s1:5.3f} -> {m.len_mae_s2:5.3f} | {m.train_time_s:8.1f} |"
            )

    # 4. Print Final Step-1,500 Comparison Table + Pairwise Gaps
    print("\n=== Final Step-1,500 Comparison Table (400 Held-Out Sentences) ===")
    print(header)
    print(sep)
    for code, _ in variants:
        m = all_results[code][1500]
        disp = "B-det" if code == "B_det" else code
        print(
            f"| {1500:4d} | {disp:<7} | {m.loss1:7.4f} | {m.loss2:7.4f} | {m.loss_delta:+7.4f} | "
            f"{m.edit_acc_s1:6.2f} -> {m.edit_acc_s2:6.2f} | "
            f"{m.f1_s1:6.2f} -> {m.f1_s2:6.2f} | "
            f"{m.em_s1:5.2f} -> {m.em_s2:5.2f} | "
            f"{m.adj_rep_err_s1:7.3f} -> {m.adj_rep_err_s2:7.3f} | "
            f"{m.len_mae_s1:5.3f} -> {m.len_mae_s2:5.3f} | {m.train_time_s:8.1f} |"
        )

    # Print B-det lead evolution across checkpoints
    print("\n=== B-det Step-2 Lead Evolution (B-det minus A, and B-det minus C) ===")
    for step in EVAL_STEPS:
        ma = all_results["A"][step]
        mb = all_results["B_det"][step]
        mc = all_results["C"][step]
        print(
            f"  Step {step:4d} | "
            f"vs A: dL2={mb.loss2 - ma.loss2:+.4f}, d(1-WER)={mb.edit_acc_s2 - ma.edit_acc_s2:+.2f}pp, "
            f"dF1={mb.f1_s2 - ma.f1_s2:+.2f}pp, dEM={mb.em_s2 - ma.em_s2:+.2f}pp, "
            f"dRep={mb.adj_rep_err_s2 - ma.adj_rep_err_s2:+.3f}pp, dLenMAE={mb.len_mae_s2 - ma.len_mae_s2:+.3f} | "
            f"vs C: dL2={mb.loss2 - mc.loss2:+.4f}, d(1-WER)={mb.edit_acc_s2 - mc.edit_acc_s2:+.2f}pp, "
            f"dF1={mb.f1_s2 - mc.f1_s2:+.2f}pp, dEM={mb.em_s2 - mc.em_s2:+.2f}pp, "
            f"dRep={mb.adj_rep_err_s2 - mc.adj_rep_err_s2:+.3f}pp, dLenMAE={mb.len_mae_s2 - mc.len_mae_s2:+.3f}"
        )

    # Save structured JSON summary in current workspace (not modifying pan_repo other than script)
    out_json = {
        "config": {
            "seed": SEED,
            "steps": STEPS,
            "eval_steps": list(EVAL_STEPS),
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "warmup_steps": WARMUP_STEPS,
            "min_lr_ratio": MIN_LR_RATIO,
            "num_threads": torch.get_num_threads(),
            "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        },
        "results": {
            code: {str(step): vars(m) for step, m in step_dict.items()}
            for code, step_dict in all_results.items()
        },
    }
    summary_path = Path("/working_dir/c_be7176c7dbf636b6/poc_refine_feedback_long_results.json")
    summary_path.write_text(json.dumps(out_json, indent=2))
    print(f"\n[Saved JSON summary] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
