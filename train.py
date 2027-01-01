#!/usr/bin/env python3
"""
Pan Lightweight NMT Training & Smoke-Testing Entrypoint (`train.py`)

Supports:
  - `--mode smoke` : Built-in synthetic phrase reordering task for fast convergence checks.
  - `--mode train` : Real parallel corpus training (TSV / JSONL) with SentencePiece `.model`
                     or zero-dependency automatic fallback to UTF-8 ByteLevelTokenizer.
  - Modern training stack:
      * Fixed-sentence or padded-token-budget batches
      * Cosine or warmup-stable-decay schedule with module-specific LR scales
      * Label Smoothing (CE for SSRU; optional uniform smoothing for CTC / CTC-Refine)
      * Gradient accumulation (`--grad_accum`)
      * Optional EMA weights (`--ema` / `--ema_decay`)
      * Checkpoint save & resume (`--save_dir` / `--resume`)
      * Quantization-Aware Training (`--qat`)
      * Automatic CUDA BF16/FP16 AMP (with GradScaler for FP16) & CPU BF16 (`--bf16`)
  - Single-command Colab execution:
      `colab run --gpu T4 train.py -- --mode train --train_data data.tsv --decoder ssru ...`
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

# Ensure sibling `model.py` is always importable regardless of working directory
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from model import (  # noqa: E402
    DeepThinNMT,
    NMTConfig,
    VALID_DECODER_TYPES,
    estimate_model_size,
)


# ---------------------------------------------------------------------------
# 1. Tokenizers (SentencePiece with Zero-Dependency Byte-Level Fallback)
# ---------------------------------------------------------------------------

class ByteLevelTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (vocab_size = 260, 0 UNK for any language)."""

    def __init__(self, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2, unk_id: int = 3):
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.offset = 4
        self.vocab_size = 256 + self.offset

    def encode(self, text: str) -> List[int]:
        return [b + self.offset for b in text.encode("utf-8")]

    def decode(self, ids: List[int]) -> str:
        raw = bytes([i - self.offset for i in ids if self.offset <= i < self.vocab_size])
        return raw.decode("utf-8", errors="replace")


class SentencePieceWrapper:
    """Thin wrapper around SentencePieceProcessor with consistent special IDs."""

    def __init__(self, model_path: str):
        import sentencepiece as spm  # type: ignore

        self.sp = spm.SentencePieceProcessor()
        if not self.sp.load(model_path):
            raise RuntimeError(f"Failed to load SentencePiece model from {model_path}")
        self.vocab_size = int(self.sp.get_piece_size())
        self.pad_id = int(self.sp.pad_id()) if self.sp.pad_id() >= 0 else 0
        self.bos_id = int(self.sp.bos_id()) if self.sp.bos_id() >= 0 else 1
        self.eos_id = int(self.sp.eos_id()) if self.sp.eos_id() >= 0 else 2
        self.unk_id = int(self.sp.unk_id()) if self.sp.unk_id() >= 0 else 3

    def encode(self, text: str) -> List[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids: List[int]) -> str:
        return str(self.sp.decode(ids))


def build_tokenizer(spm_model: Optional[str]):
    if spm_model:
        try:
            tok = SentencePieceWrapper(spm_model)
            print(f"[Tokenizer] Loaded SentencePiece model: {spm_model} (vocab_size={tok.vocab_size})")
            return tok
        except ImportError:
            print("[Tokenizer] `sentencepiece` not installed; falling back to built-in ByteLevelTokenizer (vocab=260).")
        except Exception as exc:
            print(f"[Tokenizer] Could not load `{spm_model}` ({exc}); falling back to ByteLevelTokenizer (vocab=260).")
    else:
        print("[Tokenizer] No --spm_model provided; using built-in ByteLevelTokenizer (vocab=260).")
    return ByteLevelTokenizer()


# ---------------------------------------------------------------------------
# 2. Datasets, LengthBucketSampler & Collate
# ---------------------------------------------------------------------------

class SyntheticReorderDataset(Dataset):
    """
    Synthetic phrase-reordering + token-shift task (simulating global structural reordering).
    Used for fast CPU/GPU convergence smoke tests.
    """

    def __init__(
        self,
        n_samples: int = 1024,
        vocab_size: int = 128,
        min_len: int = 8,
        max_len: int = 16,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        self.pairs: List[Tuple[List[int], List[int]]] = []
        low_tok = 4
        high_tok = vocab_size - 2
        span = high_tok - low_tok + 1
        for _ in range(n_samples):
            length = rng.randint(min_len, max_len)
            src = [rng.randint(low_tok, high_tok) for _ in range(length)]
            mid = length // 2
            reordered = src[mid:] + src[:mid]
            tgt = [((tok - low_tok + 7) % span) + low_tok for tok in reordered]
            self.pairs.append((src, tgt))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


class ParallelTextDataset(Dataset):
    """Loads parallel sentence pairs from TSV (`src\\ttgt`) or JSONL (`{"src": ..., "tgt": ...}`)."""

    def __init__(
        self,
        path: str,
        tokenizer,
        max_len: int = 256,
        src_key: str = "src",
        tgt_key: str = "tgt",
        ctc_upsample: Optional[int] = None,
        truncate: bool = False,
    ):
        self.pairs: List[Tuple[List[int], List[int]]] = []
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Parallel corpus file not found: {path}")

        is_jsonl = file_path.suffix.lower() in {".jsonl", ".json"}
        skipped = overlong = unalignable = 0
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if is_jsonl:
                    obj = json.loads(line)
                    src_txt = str(obj.get(src_key, "")).strip()
                    tgt_txt = str(obj.get(tgt_key, "")).strip()
                else:
                    parts = line.split("\t")
                    if len(parts) < 2:
                        skipped += 1
                        continue
                    src_txt, tgt_txt = parts[0].strip(), parts[1].strip()

                if not src_txt or not tgt_txt:
                    skipped += 1
                    continue

                src_ids = tokenizer.encode(src_txt)
                tgt_ids = tokenizer.encode(tgt_txt)
                if max(len(src_ids), len(tgt_ids)) > max_len:
                    overlong += 1
                    if not truncate:
                        continue
                    src_ids, tgt_ids = src_ids[:max_len], tgt_ids[:max_len]
                if not src_ids or not tgt_ids:
                    skipped += 1
                    continue
                if ctc_upsample is not None:
                    # CTC needs a separating blank between adjacent equal labels.
                    repeats = sum(a == b for a, b in zip(tgt_ids, tgt_ids[1:]))
                    if len(tgt_ids) + repeats > len(src_ids) * ctc_upsample:
                        unalignable += 1
                        continue
                self.pairs.append((src_ids, tgt_ids))

        print(f"[Dataset] Loaded {len(self.pairs):,} pairs from {path} "
              f"(invalid={skipped}, {'truncated' if truncate else 'overlong'}={overlong}, "
              f"ctc_unalignable={unalignable}).")
        if not self.pairs:
            raise ValueError(f"No valid parallel pairs loaded from {path}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.pairs[idx]


class LengthBucketSampler(Sampler[List[int]]):
    """Groups examples of similar lengths into batches to minimize padding overhead."""

    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add small jitter before sorting when shuffling so bucket boundaries vary across epochs
        if self.shuffle:
            indices = sorted(
                range(len(self.lengths)),
                key=lambda i: self.lengths[i] + rng.uniform(-1.5, 1.5),
            )
        else:
            indices = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])

        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        yield from islice(batches, self.start_batch, None)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class TokenBudgetSampler(Sampler[List[int]]):
    """Bound padded positions per side. Shuffling ties keeps the step count exact."""

    def __init__(self, lengths: List[int], max_tokens: int, shuffle: bool = True, seed: int = 42):
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0
        self.buckets: Dict[int, List[int]] = {}
        for i, length in enumerate(lengths):
            if not 0 < length <= max_tokens:
                raise ValueError(f"Sample {i} requires {length} positions, --max_tokens={max_tokens}")
            self.buckets.setdefault(length, []).append(i)
        # Longest first: the first row determines a batch's maximum padded length.
        self.lengths = sorted(self.buckets, reverse=True)
        ordered = sorted(lengths, reverse=True)
        self.sizes = []
        pos = 0
        while pos < len(ordered):
            size = min(max_tokens // ordered[pos], len(ordered) - pos)
            self.sizes.append(size)
            pos += size
        # Split a short tail with its neighbour. Both fit the older, longer
        # bucket's capacity, so no samples are lost and the budget still holds.
        if len(self.sizes) >= 2 and self.sizes[-1] < self.sizes[-2]:
            count = sum(self.sizes[-2:])
            self.sizes[-2:] = [count // 2, count - count // 2]

    def __len__(self) -> int:
        return len(self.sizes)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = []
        for length in self.lengths:
            group = self.buckets[length].copy()
            if self.shuffle:
                rng.shuffle(group)
            indices.extend(group)
        rows = iter(indices)
        batches = [list(islice(rows, size)) for size in self.sizes]
        if self.shuffle:
            rng.shuffle(batches)
        yield from islice(batches, self.start_batch, None)


def make_batch_sampler(dataset, cfg: NMTConfig, args, shuffle: bool):
    if args.max_tokens:
        lengths = [
            max(len(s), len(t) + 1) if cfg.decoder_type == "ssru" else len(s) * cfg.ctc_upsample
            for s, t in dataset
        ]
        return TokenBudgetSampler(lengths, args.max_tokens, shuffle, args.seed)
    lengths = [len(s) + len(t) for s, t in dataset]
    return LengthBucketSampler(lengths, args.batch_size, shuffle, args.seed)


def collate_nmt(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
):
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    b = len(batch)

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


# ---------------------------------------------------------------------------
# 3. LR Schedule, EMA, Loss Computation & Checkpointing
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_wsd_schedule(optimizer, warmup_steps, total_steps, min_lr_ratio, decay_ratio):
    """LambdaLR index 0 sets the first update; the last update uses the floor."""
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("WSD requires 0 <= warmup_steps < total_steps")
    decay_steps = min(math.ceil(total_steps * decay_ratio), total_steps - warmup_steps)
    stable_end = total_steps - decay_steps

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if step < stable_end:
            return 1.0
        progress = min(1.0, (step - stable_end + 1) / decay_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class ModelEMA:
    """Exponential Moving Average of model parameters with warmup decay & QAT key sync."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates: int = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def effective_decay(self) -> float:
        """Warm up decay from ~0.18 -> self.decay so early steps are not stuck near random init."""
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    def sync_keys(self, model: nn.Module) -> None:
        """Remap shadow keys if modules were wrapped/unwrapped (e.g., nn.Linear <-> QATLinear)."""
        new_shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name in self.shadow:
                new_shadow[name] = self.shadow[name]
            else:
                alt_plain = name.replace(".linear.", ".")
                alt_qat = name.rsplit(".", 1)[0] + ".linear." + name.rsplit(".", 1)[-1] if "." in name else name
                if alt_plain in self.shadow:
                    new_shadow[name] = self.shadow[alt_plain]
                elif alt_qat in self.shadow:
                    new_shadow[name] = self.shadow[alt_qat]
                else:
                    new_shadow[name] = param.detach().clone()
        self.shadow = new_shadow

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self.effective_decay()
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(param.device, dtype=param.dtype))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, object], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow = state.get("shadow", {})
        if isinstance(loaded_shadow, dict):
            self.shadow = {k: v.to(device) for k, v in loaded_shadow.items()}


def compute_ctc_loss(
    logits: torch.Tensor,
    tgt_raw: torch.Tensor,
    src_lens: torch.Tensor,
    tgt_lens: torch.Tensor,
    ctc_upsample: int,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)  # [B, T_up, V]
    in_lens = (src_lens * ctc_upsample).to(logits.device)
    lengths = tgt_lens.to(logits.device)
    loss = ctc_loss_fn(log_probs.transpose(0, 1), tgt_raw, in_lens, lengths)
    if loss.ndim:
        # reduction="none": normalize the joint NLL by all target tokens.
        loss = loss.sum() / lengths.sum()
    if label_smoothing > 0.0:
        # Uniform smoothing term over valid upsampled frames
        t_up = log_probs.size(1)
        frame_mask = torch.arange(t_up, device=logits.device).unsqueeze(0) < in_lens.unsqueeze(1)
        per_pair = -(log_probs.mean(dim=-1) * frame_mask).sum(1) / in_lens.clamp_min(1)
        smooth_loss = (per_pair * lengths).sum() / lengths.sum()
        loss = (1.0 - label_smoothing) * loss + label_smoothing * smooth_loss
    return loss


def get_refine_loss_weight(
    step: int,
    total_steps: int,
    target_weight: float,
    warmup_ratio: float,
) -> float:
    """Linearly warm up Step-2 CTC-Refine loss weight from 0 -> target_weight over warmup_ratio."""
    if warmup_ratio <= 0.0 or total_steps <= 0:
        return target_weight
    warmup_steps = max(1, int(total_steps * min(1.0, warmup_ratio)))
    return target_weight * min(1.0, (step + 1) / float(warmup_steps))


def compute_z_loss(
    logits: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
    src_lens: Optional[torch.Tensor] = None,
    tgt_lens: Optional[torch.Tensor] = None,
    ctc_upsample: int = 1,
) -> torch.Tensor:
    """Compute token-weighted auxiliary logit Z-loss logsumexp(logits)^2 in FP32."""
    lse = torch.logsumexp(logits.float(), dim=-1)
    if target_mask is not None:
        return (lse.square() * target_mask).sum() / target_mask.sum().clamp_min(1)
    assert src_lens is not None and tgt_lens is not None
    in_lens = (src_lens * ctc_upsample).to(logits.device)
    lengths = tgt_lens.to(logits.device)
    frame_mask = torch.arange(logits.size(1), device=logits.device).unsqueeze(0) < in_lens.unsqueeze(1)
    per_pair = (lse.square() * frame_mask).sum(1) / in_lens.clamp_min(1)
    return (per_pair * lengths).sum() / lengths.sum().clamp_min(1)


def compute_batch_loss(
    model: DeepThinNMT,
    batch,
    device: torch.device,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float,
    refine_loss_weight: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    log_stats: bool = False,
    z_loss_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    src, src_mask, tgt_in, tgt_out, tgt_raw, src_lens, tgt_lens = batch
    src = src.to(device, non_blocking=True)
    src_mask = src_mask.to(device, non_blocking=True)
    tgt_in = tgt_in.to(device, non_blocking=True)
    tgt_out = tgt_out.to(device, non_blocking=True)
    tgt_raw = tgt_raw.to(device, non_blocking=True)

    metrics: Dict[str, float] = {}
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        if model.cfg.decoder_type == "ssru":
            logits = model(src, tgt_in, src_mask=src_mask)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=model.cfg.pad_id,
                label_smoothing=label_smoothing,
            )
            if z_loss_weight > 0.0:
                z_loss = compute_z_loss(logits, target_mask=tgt_out.ne(model.cfg.pad_id))
                loss = loss + z_loss_weight * z_loss
                metrics["z_loss"] = float(z_loss.detach().item())
        elif model.cfg.decoder_type == "ctc":
            logits = model(src, src_mask=src_mask)
            loss = compute_ctc_loss(
                logits, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
            if z_loss_weight > 0.0:
                z_loss = compute_z_loss(
                    logits, src_lens=src_lens, tgt_lens=tgt_lens, ctc_upsample=model.cfg.ctc_upsample
                )
                loss = loss + z_loss_weight * z_loss
                metrics["z_loss"] = float(z_loss.detach().item())
        elif model.cfg.decoder_type == "ctc_refine":
            logits1, logits2 = model(src, src_mask=src_mask)
            loss1 = compute_ctc_loss(
                logits1, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
            loss2 = compute_ctc_loss(
                logits2, tgt_raw, src_lens, tgt_lens, model.cfg.ctc_upsample, ctc_loss_fn, label_smoothing
            )
            loss = loss1 + refine_loss_weight * loss2
            if z_loss_weight > 0.0:
                z1 = compute_z_loss(
                    logits1, src_lens=src_lens, tgt_lens=tgt_lens, ctc_upsample=model.cfg.ctc_upsample
                )
                z2 = compute_z_loss(
                    logits2, src_lens=src_lens, tgt_lens=tgt_lens, ctc_upsample=model.cfg.ctc_upsample
                )
                z_loss = z1 + refine_loss_weight * z2
                loss = loss + z_loss_weight * z_loss
                metrics["z_loss"] = float(z_loss.detach().item())
            logits = logits2
            metrics["loss_step1"] = float(loss1.detach().item())
            metrics["loss_step2"] = float(loss2.detach().item())
        else:
            raise ValueError(f"Unsupported decoder_type: {model.cfg.decoder_type}")

    metrics["loss"] = float(loss.detach().item())
    if log_stats or not math.isfinite(metrics["loss"]):
        lo, hi = torch.aminmax(logits.detach())
        metrics["max_abs_logit"] = max(abs(lo.item()), abs(hi.item()))
    return loss, metrics


def active_tokens(batch, cfg: NMTConfig) -> int:
    # Count on the host before transferring a microbatch to the device.
    targets = batch[3] if cfg.decoder_type == "ssru" else batch[4]
    return int(targets.ne(cfg.pad_id).sum().item())


def accumulation_windows(loader, cfg: NMTConfig, grad_accum: int):
    """Buffer only CPU batches so the final partial window is weighted correctly."""
    batches = iter(loader)
    while window := list(islice(batches, grad_accum)):
        counts = [active_tokens(batch, cfg) for batch in window]
        if not all(counts):
            raise ValueError("Batch contains no active target tokens")
        yield window, counts


def build_optimizer(model, args, resume_ckpt):
    # A pre-grouping checkpoint must retain its original parameter order and moments.
    previous = (resume_ckpt or {}).get("optimizer_state_dict")
    if previous and not args.reset_scheduler and len(previous["param_groups"]) == 1:
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    groups = {}
    for name, param in model.named_parameters():  # tied embedding appears exactly once
        if param is model.embed.weight:
            scale = args.embed_lr_scale
        elif name.startswith(("encoder_layers.", "encoder_norms.", "enc_norm.")):
            scale = args.encoder_lr_scale
        else:  # Includes cross-attention, CTC/refinement and output temperature.
            scale = args.decoder_lr_scale
        decay = param.ndim >= 2 and param is not model.embed.weight
        groups.setdefault((scale, decay), []).append(param)

    # Keep decay before no-decay for legacy two-group Adam states. The first
    # group is always the encoder so scheduler/logging conventions stay stable.
    param_groups = []
    for scale in dict.fromkeys((args.encoder_lr_scale, args.decoder_lr_scale, args.embed_lr_scale)):
        for decay in (True, False):
            if (scale, decay) in groups:
                param_groups.append({"params": groups[scale, decay], "lr": args.lr * scale,
                                     "weight_decay": args.weight_decay if decay else 0.0})
    return torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))


def gradient_norms(model: nn.Module) -> Dict[str, float]:
    groups: Dict[str, List[torch.Tensor]] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        parts = name.split(".")
        group = parts[2] if parts[0] == "decoder_layers" else parts[0]
        groups.setdefault(group, []).append(param.grad.detach().norm())
    return {key: torch.stack(values).norm().item() for key, values in groups.items()}


def record_failure(save_dir, epoch, step, window, metrics, reason):
    details = {
        "epoch": epoch, "step": step, "reason": reason, "metrics": metrics,
        "src_lengths": [batch[5].tolist() for batch in window],
        "tgt_lengths": [batch[6].tolist() for batch in window],
    }
    print(f"[Warning] {reason} at epoch={epoch}, step={step}: {metrics}", flush=True)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        tmp = save_dir / "failure_forensics.pt.tmp"
        torch.save(details, tmp)
        tmp.replace(save_dir / "failure_forensics.pt")


def save_checkpoint(
    path: Path,
    model: DeepThinNMT,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    ema: Optional[ModelEMA],
    step: int,
    epoch: int,
    best_loss: float,
    args: argparse.Namespace,
    *,
    scaler=None,
    epoch_progress=None,
    health_state=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "step": step,
        "epoch": epoch,
        "best_loss": best_loss,
        "qat_enabled": model.qat_enabled,
        "qat_quantize_activations": getattr(model, "qat_quantize_activations", True),
        "args": vars(args),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if model.embed.weight.is_cuda else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch_progress": epoch_progress,
        "health_state": health_state,
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    try:
        tmp_path.replace(path)
    except OSError:
        torch.save(payload, path)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@torch.inference_mode()
def evaluate_loader(
    model: DeepThinNMT,
    loader: DataLoader,
    device: torch.device,
    ctc_loss_fn: nn.CTCLoss,
    label_smoothing: float,
    refine_loss_weight: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        loss, _ = compute_batch_loss(
            model, batch, device, ctc_loss_fn, label_smoothing, refine_loss_weight,
            amp_enabled, amp_dtype, z_loss_weight=0.0,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss: {loss.item()}")
        tokens = active_tokens(batch, model.cfg)
        total_loss += float(loss.item()) * tokens
        total_tokens += tokens
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


@torch.inference_mode()
def run_smoke_sanity_check(model: DeepThinNMT, dataset: Dataset, device: torch.device, n_eval: int = 8) -> None:
    was_training = model.training
    model.eval()
    total_tok, correct_tok, exact_cnt = 0, 0, 0
    k = min(n_eval, len(dataset))
    for idx in range(k):
        src_i, tgt_i = dataset[idx]
        src_t = torch.tensor([src_i], device=device, dtype=torch.long)
        pred, _, _ = model.translate_greedy(src_t, max_new_tokens=len(tgt_i) + 4)
        if pred == tgt_i:
            exact_cnt += 1
        correct_tok += sum(1 for a, b in zip(pred, tgt_i) if a == b)
        total_tok += len(tgt_i)
    if was_training:
        model.train()
    print(
        f"  [Sanity Check ({k} samples)] Exact match: {exact_cnt}/{k} | "
        f"Token acc: {correct_tok / max(1, total_tok) * 100:.1f}%"
    )


# ---------------------------------------------------------------------------
# 4. Main Training Loop & CLI
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_amp(device: torch.device, args: argparse.Namespace) -> Tuple[bool, torch.dtype, bool]:
    """Returns `(amp_enabled, amp_dtype, use_grad_scaler)`."""
    if args.no_amp:
        return False, torch.float32, False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if device.type == "cpu" and args.bf16:
        return True, torch.bfloat16, False
    return False, torch.float32, False


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pan Lightweight NMT Trainer (SSRU / CTC / CTC-Refine + QAT)")
    # Mode & data
    p.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    p.add_argument("--train_data", type=str, default=None, help="Path to parallel TSV or JSONL file (--mode train)")
    p.add_argument("--valid_data", type=str, default=None, help="Optional validation TSV or JSONL file")
    p.add_argument("--src_key", type=str, default="src", help="JSONL source field name")
    p.add_argument("--tgt_key", type=str, default="tgt", help="JSONL target field name")
    p.add_argument("--spm_model", type=str, default=None, help="Optional SentencePiece .model path")
    p.add_argument("--smoke_samples", type=int, default=1024)
    p.add_argument("--smoke_vocab", type=int, default=128)

    # Architecture
    p.add_argument("--decoder", choices=list(VALID_DECODER_TYPES), default="ssru")
    p.add_argument("--vocab_size", type=int, default=16384, help="Vocab size (overridden by tokenizer in train mode)")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=10)
    p.add_argument("--dec_layers", type=int, default=1)
    p.add_argument("--share_enc_layers", action="store_true", help="Share weights every 2 encoder layers")
    p.add_argument("--qk_norm", action=argparse.BooleanOptionalAction, default=True,
                   help="Normalize queries and keys per head for new models (default: enabled)")
    p.add_argument("--learnable_qk", action=argparse.BooleanOptionalAction, default=True,
                   help="Learn per-head QK gains when QK normalization is enabled")
    p.add_argument("--rms_tied_head", action=argparse.BooleanOptionalAction, default=True,
                   help="Normalize output rows and learn a shared logit scale")
    p.add_argument("--ssru_soft_bound", action=argparse.BooleanOptionalAction, default=True,
                   help="Smoothly bound the RMS of each SSRU update")
    p.add_argument("--decoder_res_scale", action=argparse.BooleanOptionalAction, default=True,
                   help="Scale each SSRU decoder residual by 1/sqrt(3 * dec_layers)")
    p.add_argument("--depth_scaled_init", action=argparse.BooleanOptionalAction, default=True,
                   help="Apply depth-scaled output projection init for new models")
    p.add_argument("--unshared_enc_norms", action=argparse.BooleanOptionalAction, default=True,
                   help="Use per-logical-layer RMSNorm when --share_enc_layers is enabled")
    p.add_argument("--qat_per_token", action=argparse.BooleanOptionalAction, default=True,
                   help="Use an independent activation quantization grid per token")
    p.add_argument("--ctc_upsample", type=int, default=2)
    p.add_argument("--ctc_refine_layers", type=int, default=1)
    p.add_argument(
        "--ctc_refine_topk",
        type=int,
        default=4,
        help="Top-k soft probability feedback for ctc_refine Step 2 (1=hard argmax, default=4 detached soft)",
    )
    p.add_argument("--max_len", type=int, default=256, help="Skip pairs exceeding this length on either side")
    p.add_argument("--dropout", type=float, default=0.05)

    # Optimization
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_tokens", "--max-tokens", type=int, default=0,
                   help="Budget padded positions per side in place of --batch_size (0: fixed sentence count)")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--encoder_lr_scale", type=float, default=1.0)
    p.add_argument("--decoder_lr_scale", type=float, default=1.0)
    p.add_argument("--embed_lr_scale", type=float, default=1.0)
    p.add_argument("--lr_schedule", choices=("cosine", "wsd"), default="cosine")
    p.add_argument("--wsd_decay_ratio", type=float, default=0.2,
                   help="Fraction of all steps reserved for WSD cosine decay")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=None, help="Default: warm up for 5%% of scheduled steps")
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument(
        "--z_loss_weight",
        type=float,
        default=0.0,
        help="Optional auxiliary logit Z-loss weight (e.g. 1e-4) to bound logsumexp(logits)^2",
    )
    p.add_argument(
        "--refine_loss_weight",
        type=float,
        default=0.5,
        help="Target Step-2 loss weight for ctc_refine (default: 0.5 per 3k-step PoC)",
    )
    p.add_argument(
        "--refine_loss_warmup_ratio",
        type=float,
        default=0.30,
        help="Fraction of total steps to linearly warm up refine_loss_weight 0 -> target (default: 0.30; 0.0 = constant)",
    )
    p.add_argument("--grad_clip", type=float, default=1.0)

    # EMA, QAT, AMP & Checkpoints
    p.add_argument("--ema", action="store_true", help="Enable EMA weights (default decay=0.999)")
    p.add_argument("--ema_decay", type=float, default=0.0, help="Explicit EMA decay (>0 enables EMA)")
    p.add_argument("--qat", action="store_true", help="Enable Weight + Activation STE QAT")
    p.add_argument(
        "--qat_start_ratio",
        type=float,
        default=0.85,
        help="Fraction of total steps after which to activate QAT when --qat is enabled (default: 0.85 = last 15%% low-LR tail; 0.0 = from step 1)",
    )
    p.add_argument(
        "--qat_weight_only",
        action="store_true",
        help="Disable dynamic quint8 activation fake-quantization in QATLinear (weight-only STE)",
    )
    p.add_argument(
        "--qat_act_start_ratio",
        type=float,
        default=None,
        help="Optional fraction of total steps to enable activation fake-quantization after weight-only QAT (requires --qat without --qat_weight_only)",
    )
    p.add_argument(
        "--health_gate_min_step",
        type=int,
        default=0,
        help="Enable early health stop-gate starting at this optimizer step (0 disables loss-spike check)",
    )
    p.add_argument(
        "--health_gate_loss_mult",
        type=float,
        default=2.5,
        help="Trigger health stop-gate if step loss exceeds best EMA step loss by this multiplier",
    )
    p.add_argument(
        "--health_gate_max_loss",
        type=float,
        default=0.0,
        help="Hard upper ceiling on step loss for health stop-gate (0 disables)",
    )
    p.add_argument(
        "--health_gate_patience",
        type=int,
        default=5,
        help="Consecutive unhealthy steps before triggering early health stop-gate",
    )
    p.add_argument("--bf16", action="store_true", help="Enable CPU BF16 autocast")
    p.add_argument("--no_amp", action="store_true", help="Disable AMP and force FP32")
    p.add_argument("--compile", action="store_true", help="Compile DeepThinNMT with torch.compile for fused operator execution")
    p.add_argument(
        "--compile_mode",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="default",
        help="Mode passed to torch.compile when --compile is enabled",
    )
    p.add_argument("--save_dir", type=str, default=None, help="Directory to save checkpoints (latest.pt / best.pt)")
    p.add_argument("--save_every", type=int, default=0, help="Save periodic checkpoint every N optimizer steps")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument("--reset_scheduler", action="store_true", help="Load model (+EMA) weights only when resuming; reset optimizer, LR scheduler, step, and epoch for Stage-2 annealing")
    p.add_argument("--log_every", type=int, default=20, help="Log step metrics every N optimizer steps")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.max_tokens < 0 or min(args.max_len, args.batch_size, args.grad_accum, args.epochs) <= 0:
        raise ValueError("Require max_tokens >= 0 and positive max_len, batch_size, grad_accum and epochs")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("--grad_clip must be positive and finite")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = configure_amp(device, args)
    print(
        f"[Env] Device: {device} | PyTorch: {torch.__version__} | CPUs: {os.cpu_count()} | "
        f"AMP: {amp_enabled} ({amp_dtype})"
    )

    # 1. Load checkpoint metadata early if resuming
    resume_ckpt = None
    cfg = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        print(f"[Resume] Loaded checkpoint from {args.resume} (step={resume_ckpt.get('step', 0)}, epoch={resume_ckpt.get('epoch', 0)})")
        if "config" in resume_ckpt:
            cfg = NMTConfig.from_dict(resume_ckpt["config"])
            args.decoder = cfg.decoder_type
            args.ctc_upsample = cfg.ctc_upsample
            args.qk_norm = cfg.qk_norm
        if not args.reset_scheduler:
            # LambdaLR does not serialize the schedule closure. Rebuild it with
            # the saved hyperparameters before loading the optimizer and step.
            saved = resume_ckpt.get("args", {})
            for key in ("lr", "warmup_steps", "min_lr_ratio", "lr_schedule", "wsd_decay_ratio",
                        "encoder_lr_scale", "decoder_lr_scale", "embed_lr_scale"):
                setattr(args, key, saved.get(key, parser.get_default(key)))
            if resume_ckpt.get("rng_state") is not None:
                args.seed = saved["seed"]
                if resume_ckpt.get("epoch_progress"):
                    for key in ("batch_size", "max_tokens", "grad_accum"):
                        setattr(args, key, saved[key])
            if args.lr_schedule == "wsd" and not args.max_steps:
                args.max_steps = saved.get("max_steps", 0)
            if saved.get("qat") and (
                not resume_ckpt.get("qat_enabled")
                or (
                    saved.get("qat_act_start_ratio") is not None
                    and not resume_ckpt.get("qat_quantize_activations", True)
                )
            ):
                args.qat = True
                args.qat_start_ratio = saved["qat_start_ratio"]
                args.qat_act_start_ratio = saved.get("qat_act_start_ratio")
                args.qat_weight_only = saved.get("qat_weight_only", False)
            if args.qat_act_start_ratio is not None and not args.max_steps:
                args.max_steps = saved.get("max_steps", 0)

    scales = (args.encoder_lr_scale, args.decoder_lr_scale, args.embed_lr_scale)
    if not all(math.isfinite(s) and s > 0 for s in scales):
        raise ValueError("LR scales must be positive and finite")
    if not 0 <= args.min_lr_ratio <= 1 or not 0 < args.wsd_decay_ratio <= 1:
        raise ValueError("Require min_lr_ratio in [0, 1] and wsd_decay_ratio in (0, 1]")
    if not math.isfinite(args.z_loss_weight) or args.z_loss_weight < 0.0:
        raise ValueError("--z_loss_weight must be finite and >= 0")
    if args.qat_act_start_ratio is not None:
        if not args.qat or args.qat_weight_only:
            raise ValueError("--qat_act_start_ratio requires --qat without --qat_weight_only")
        if not (0.0 <= args.qat_start_ratio <= args.qat_act_start_ratio <= 1.0):
            raise ValueError("Require 0.0 <= qat_start_ratio <= qat_act_start_ratio <= 1.0")
    if (
        args.health_gate_min_step < 0
        or args.health_gate_patience < 1
        or not math.isfinite(args.health_gate_max_loss)
        or args.health_gate_max_loss < 0.0
        or not math.isfinite(args.health_gate_loss_mult)
        or args.health_gate_loss_mult <= 0.0
    ):
        raise ValueError("Invalid --health_gate_* arguments")

    set_seed(args.seed)
    # 2. Build dataset & tokenizer
    pad_id, bos_id, eos_id, unk_id = 0, 1, 2, 3
    if args.mode == "smoke":
        vocab_size = args.smoke_vocab
        train_ds: Dataset = SyntheticReorderDataset(
            n_samples=args.smoke_samples,
            vocab_size=vocab_size,
            min_len=8,
            max_len=16,
            seed=args.seed,
        )
        valid_ds: Optional[Dataset] = None
    else:
        if not args.train_data:
            raise ValueError("--train_data is required when --mode train")
        tokenizer = build_tokenizer(args.spm_model)
        vocab_size = tokenizer.vocab_size
        pad_id, bos_id, eos_id, unk_id = tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id
        ctc_up_filter = args.ctc_upsample if args.decoder in ("ctc", "ctc_refine") else None
        train_ds = ParallelTextDataset(
            args.train_data,
            tokenizer=tokenizer,
            max_len=args.max_len,
            src_key=args.src_key,
            tgt_key=args.tgt_key,
            ctc_upsample=ctc_up_filter,
        )
        valid_ds = None
        if args.valid_data:
            valid_ds = ParallelTextDataset(
                args.valid_data,
                tokenizer=tokenizer,
                max_len=args.max_len,
                src_key=args.src_key,
                tgt_key=args.tgt_key,
                ctc_upsample=ctc_up_filter,
            )

    # 3. Build model config & model
    if cfg is None:
        cfg = NMTConfig(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            decoder_type=args.decoder,
            share_enc_layers=args.share_enc_layers,
            qk_norm=args.qk_norm,
            learnable_qk=args.learnable_qk,
            rms_tied_head=args.rms_tied_head,
            ssru_soft_bound=args.ssru_soft_bound,
            decoder_res_scale=args.decoder_res_scale,
            depth_scaled_init=args.depth_scaled_init,
            unshared_enc_norms=args.unshared_enc_norms,
            qat_per_token=args.qat_per_token,
            ctc_upsample=args.ctc_upsample,
            ctc_refine_layers=args.ctc_refine_layers,
            ctc_refine_topk=args.ctc_refine_topk,
            max_len=args.max_len,
            dropout=args.dropout,
            pad_id=pad_id,
            bos_id=bos_id,
            eos_id=eos_id,
            unk_id=unk_id,
        )

    model = DeepThinNMT(cfg)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)

    size_info = estimate_model_size(model)
    unique_total = max(1, int(size_info["unique_params"]))
    n_emb = int(size_info.get("embed_params", 0))
    n_enc = int(size_info.get("enc_params", 0))
    n_dec = int(size_info.get("dec_params", 0))
    print(
        f"[Model] decoder={cfg.decoder_type} | enc={cfg.enc_layers}L (share={cfg.share_enc_layers}, unshared_norms={cfg.unshared_enc_norms}) | "
        f"dec={cfg.dec_layers}L | d={cfg.d_model} | ff={cfg.d_ff} | vocab={cfg.vocab_size}\n"
        f"        Unique Params: {size_info['unique_params']:,} ({size_info['unique_params']/1e6:.2f}M) | "
        f"FP32: {size_info['fp32_mb']:.2f} MB | Est. INT8: {size_info['int8_mb']:.2f} MB\n"
        f"        Breakdown: N_emb={n_emb:,} ({n_emb/unique_total*100:.1f}%) | "
        f"N_enc={n_enc:,} ({n_enc/unique_total*100:.1f}%) | "
        f"N_dec={n_dec:,} ({n_dec/unique_total*100:.1f}%)"
    )

    model.to(device)

    # 4. Use the same padding budget for training and validation.
    train_sampler = make_batch_sampler(train_ds, cfg, args, shuffle=True)
    collate_fn = functools.partial(collate_nmt, pad_id=cfg.pad_id, bos_id=cfg.bos_id, eos_id=cfg.eos_id)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        # Recreating an iterator mid-epoch must not consume the dropout RNG.
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    valid_loader = None
    if valid_ds is not None:
        valid_sampler = make_batch_sampler(valid_ds, cfg, args, shuffle=False)
        valid_loader = DataLoader(
            valid_ds,
            batch_sampler=valid_sampler,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    # 5. Optimizer, Scheduler, Scaler, EMA
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    if args.warmup_steps is None:
        args.warmup_steps = math.ceil(total_steps * 0.05)
    print(f"[Train] steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
          f"max_tokens={args.max_tokens}, warmup={args.warmup_steps}, qk_norm={cfg.qk_norm}")

    optimizer = build_optimizer(model, args, resume_ckpt)
    print(f"[Train] schedule={args.lr_schedule}, lr_scales(enc/dec/embed)={scales}, "
          f"learnable_qk={cfg.learnable_qk and cfg.qk_norm}, rms_tied_head={cfg.rms_tied_head}, "
          f"ssru_soft_bound={cfg.ssru_soft_bound}, decoder_res_scale={cfg.decoder_res_scale}, "
          f"depth_scaled_init={cfg.depth_scaled_init}, qat_per_token={cfg.qat_per_token}, "
          f"z_loss={args.z_loss_weight:g}")
    if args.lr_schedule == "wsd":
        scheduler = get_wsd_schedule(optimizer, args.warmup_steps, total_steps, args.min_lr_ratio, args.wsd_decay_ratio)
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps, args.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    ema_decay = args.ema_decay if args.ema_decay > 0.0 else (0.999 if args.ema else 0.0)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    if ema is not None:
        print(f"[EMA] Enabled with decay={ema_decay}")

    # 6. Restore states if resuming
    progress = None
    global_step = 0
    start_epoch = 1
    best_loss = float("inf")
    health_ema_loss: Optional[float] = None
    health_best_loss = float("inf")
    unhealthy_steps = 0
    if resume_ckpt is not None:
        if ema is not None and resume_ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(resume_ckpt["ema_state_dict"], device=device)
        if args.reset_scheduler:
            global_step = 0
            start_epoch = 1
            best_loss = float("inf")
            print(
                f"[Resume] Loaded model (+EMA) weights with --reset_scheduler: "
                f"fresh schedule at epoch=1, global_step=0, lr={args.lr:.2e}, max_steps={args.max_steps}, epochs={args.epochs}"
            )
        else:
            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            global_step = int(resume_ckpt.get("step", 0))
            progress = resume_ckpt.get("epoch_progress")
            start_epoch = int(resume_ckpt.get("epoch", 0)) + (0 if progress else 1)
            health_state = resume_ckpt.get("health_state") or {}
            health_ema_loss = health_state.get("ema_loss")
            health_best_loss = float(health_state.get("best_loss", float("inf")))
            unhealthy_steps = int(health_state.get("unhealthy_steps", 0))
            if scaler is not None and resume_ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            if "rng_state" in resume_ckpt:
                torch.set_rng_state(resume_ckpt["rng_state"])
            if device.type == "cuda" and resume_ckpt.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(resume_ckpt["cuda_rng_state"])
            best_loss = float(resume_ckpt.get("best_loss", float("inf")))
            # Ensure epoch loop runs whenever remaining steps > 0 or user resumed past args.epochs
            if start_epoch > args.epochs and args.max_steps == 0:
                args.epochs = start_epoch
            print(f"[Resume] Restored state: starting at epoch={start_epoch}, global_step={global_step}, best_loss={best_loss:.4f}, epochs={args.epochs}")

    # Configure immediate, delayed, or staged (Weight-only -> Weight+Activation) QAT
    qat_quantize_activations = not args.qat_weight_only
    qat_start_step = int(total_steps * max(0.0, min(1.0, args.qat_start_ratio))) if args.qat else None
    qat_act_start_step = (
        int(total_steps * args.qat_act_start_ratio)
        if (args.qat and args.qat_act_start_ratio is not None)
        else None
    )
    if resume_ckpt is not None and resume_ckpt.get("qat_enabled", False):
        act_now = (
            bool(resume_ckpt.get("qat_quantize_activations", True))
            if not args.qat_weight_only
            else False
        )
        if (
            qat_act_start_step is not None
            and not args.qat_weight_only
            and global_step >= qat_act_start_step
        ):
            act_now = True
        n_qat = model.enable_qat(True, quantize_activations=act_now)
        if ema is not None:
            ema.sync_keys(model)
        label_now = "Weight+Activation" if act_now else "Weight-only"
        print(
            f"[QAT] Restored {label_now} STE QAT on {n_qat} Linear layers "
            f"(step={global_step}, lr={scheduler.get_last_lr()[0]:.2e})."
        )
        if not act_now and qat_act_start_step is not None and not args.qat_weight_only:
            print(
                f"[QAT] Scheduled activation fake-quantization at step "
                f"{qat_act_start_step}/{total_steps} (qat_act_start_ratio={args.qat_act_start_ratio:.2f})."
            )
    elif args.qat:
        assert qat_start_step is not None
        if qat_start_step == 0 or global_step >= qat_start_step:
            act_now = (
                (qat_act_start_step is None or global_step >= qat_act_start_step)
                and not args.qat_weight_only
            )
            n_qat = model.enable_qat(True, quantize_activations=act_now)
            if ema is not None:
                ema.sync_keys(model)
            label_now = "Weight+Activation" if act_now else "Weight-only"
            print(
                f"[QAT] Activated {label_now} STE QAT on {n_qat} Linear layers "
                f"(step={global_step}/{total_steps}, lr={scheduler.get_last_lr()[0]:.2e})."
            )
            if not act_now and qat_act_start_step is not None and not args.qat_weight_only:
                print(
                    f"[QAT] Scheduled activation fake-quantization at step "
                    f"{qat_act_start_step}/{total_steps} (qat_act_start_ratio={args.qat_act_start_ratio:.2f})."
                )
        else:
            mode_label = (
                "Weight-only -> Weight+Activation"
                if (qat_act_start_step is not None and qat_act_start_step > qat_start_step)
                else ("Weight+Activation" if qat_quantize_activations else "Weight-only")
            )
            act_msg = (
                f", act_step={qat_act_start_step}/{total_steps}"
                if (qat_act_start_step is not None and qat_act_start_step > qat_start_step)
                else ""
            )
            print(
                f"[QAT] Scheduled delayed {mode_label} STE QAT at step "
                f"{qat_start_step}/{total_steps} (qat_start_ratio={args.qat_start_ratio:.2f}{act_msg})."
            )

    if cfg.decoder_type == "ctc_refine":
        refine_warmup_steps = (
            max(1, int(total_steps * min(1.0, args.refine_loss_warmup_ratio)))
            if args.refine_loss_warmup_ratio > 0.0
            else 0
        )
        print(
            f"[Refine] Step-2 loss weight target={args.refine_loss_weight:.2f}, "
            f"warmup={refine_warmup_steps}/{total_steps} steps "
            f"(ratio={args.refine_loss_warmup_ratio:.2f}), topk={cfg.ctc_refine_topk}."
        )

    # 7. Training Loop
    exec_model = torch.compile(model, mode=args.compile_mode) if args.compile else model
    if args.compile:
        print(f"[Compile] Enabled torch.compile(mode='{args.compile_mode}')")
    ctc_loss_fn = nn.CTCLoss(blank=cfg.pad_id, reduction="none")
    save_dir = Path(args.save_dir) if args.save_dir else None
    t_start = time.perf_counter()

    model.train()
    epoch = start_epoch - 1
    consecutive_failures = 0
    while (global_step < args.max_steps if args.max_steps > 0 else epoch < args.epochs):
        epoch += 1
        train_sampler.epoch = epoch - 1
        if progress:
            consumed = progress["batches"]
            epoch_sums = progress["sums"]
            epoch_tokens = progress["tokens"]
            progress = None
        else:
            consumed = epoch_tokens = 0
            epoch_sums = {"loss": 0.0, "loss_step1": 0.0, "loss_step2": 0.0}
        train_sampler.start_batch = consumed
        for window, counts in accumulation_windows(train_loader, cfg, args.grad_accum):
            consumed += len(window)
            if args.qat and qat_start_step is not None:
                if not model.qat_enabled and global_step >= qat_start_step:
                    act_now = (
                        (qat_act_start_step is None or global_step >= qat_act_start_step)
                        and not args.qat_weight_only
                    )
                    n_qat = model.enable_qat(True, quantize_activations=act_now)
                    if args.compile:
                        exec_model = torch.compile(model, mode=args.compile_mode)
                    if ema is not None:
                        ema.sync_keys(model)
                    lr_now = scheduler.get_last_lr()[0]
                    label_now = "Weight+Activation" if act_now else "Weight-only"
                    print(
                        f"[QAT] Activated {label_now} STE QAT at step {global_step}/{total_steps} "
                        f"(lr={lr_now:.2e}) on {n_qat} Linear layers."
                    )
                elif (
                    model.qat_enabled
                    and not model.qat_quantize_activations
                    and qat_act_start_step is not None
                    and not args.qat_weight_only
                    and global_step >= qat_act_start_step
                ):
                    n_qat = model.enable_qat(True, quantize_activations=True)
                    if args.compile:
                        exec_model = torch.compile(model, mode=args.compile_mode)
                    if ema is not None:
                        ema.sync_keys(model)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[QAT] Enabled activation fake-quantization (Weight-only -> Weight+Activation) "
                        f"at step {global_step}/{total_steps} (lr={lr_now:.2e}) on {n_qat} Linear layers."
                    )

            cur_refine_weight = (
                get_refine_loss_weight(
                    global_step, total_steps, args.refine_loss_weight, args.refine_loss_warmup_ratio
                )
                if cfg.decoder_type == "ctc_refine"
                else args.refine_loss_weight
            )
            step_tokens = sum(counts)
            log_step = args.log_every > 0 and (global_step + 1) % args.log_every == 0
            optimizer.zero_grad(set_to_none=True)
            metrics = {"loss": 0.0}
            for batch, count in zip(window, counts):
                loss, batch_metrics = compute_batch_loss(
                    exec_model, batch, device, ctc_loss_fn, args.label_smoothing, cur_refine_weight,
                    amp_enabled, amp_dtype, log_stats=log_step, z_loss_weight=args.z_loss_weight,
                )
                if not math.isfinite(batch_metrics["loss"]):
                    record_failure(save_dir, epoch, global_step, window, batch_metrics, "Non-finite loss")
                    raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={global_step}")

                weight = count / step_tokens
                for key, value in batch_metrics.items():
                    if key == "max_abs_logit":
                        metrics[key] = max(metrics.get(key, 0.0), value)
                    else:
                        metrics[key] = metrics.get(key, 0.0) + weight * value
                scaled_loss = loss * weight
                if scaler is not None:
                    scaled_loss = scaler.scale(scaled_loss)
                scaled_loss.backward()

            if scaler is not None:
                scaler.unscale_(optimizer)
            if log_step:
                metrics["gradients"] = gradient_norms(model)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            if not math.isfinite(grad_norm):
                # Discard the entire window. No model, Adam, LR, EMA or step advance.
                optimizer.zero_grad(set_to_none=True)
                consecutive_failures += 1
                metrics["grad_norm"] = grad_norm
                record_failure(save_dir, epoch, global_step, window, metrics, "Non-finite gradient norm")
                if scaler is not None:
                    previous_scale = scaler.get_scale()
                    scaler.update()  # unscale_ recorded the FP16 overflow
                    if 1 < scaler.get_scale() < previous_scale:
                        continue
                if consecutive_failures >= 3:
                    raise RuntimeError(f"Repeated non-finite gradients at epoch={epoch}, step={global_step}")
                continue

            consecutive_failures = 0
            lr_now = optimizer.param_groups[0]["lr"]
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            global_step += 1
            epoch_tokens += step_tokens
            for key in epoch_sums:
                epoch_sums[key] += metrics.get(key, 0.0) * step_tokens

            step_loss = metrics["loss"]
            health_ema_loss = step_loss if health_ema_loss is None else 0.9 * health_ema_loss + 0.1 * step_loss
            health_best_loss = min(health_best_loss, health_ema_loss)
            if (args.health_gate_min_step > 0 and global_step >= args.health_gate_min_step) or args.health_gate_max_loss > 0:
                spike = (
                    args.health_gate_min_step > 0
                    and global_step >= args.health_gate_min_step
                    and step_loss > health_best_loss * args.health_gate_loss_mult
                )
                over_ceiling = (
                    args.health_gate_max_loss > 0
                    and global_step >= args.health_gate_min_step
                    and step_loss > args.health_gate_max_loss
                )
                if spike or over_ceiling:
                    unhealthy_steps += 1
                else:
                    unhealthy_steps = 0
                if unhealthy_steps >= args.health_gate_patience:
                    metrics["health_ema_loss"] = health_ema_loss
                    metrics["health_best_loss"] = health_best_loss
                    metrics["unhealthy_steps"] = unhealthy_steps
                    record_failure(save_dir, epoch, global_step, window, metrics, "Early health stop-gate triggered")
                    raise RuntimeError(
                        f"Early health stop-gate triggered at epoch={epoch}, step={global_step} "
                        f"(loss={step_loss:.4f}, best_ema={health_best_loss:.4f}, unhealthy={unhealthy_steps})"
                    )

            if log_step:
                extra = ""
                if "loss_step1" in metrics:
                    extra = f" | l1: {metrics['loss_step1']:.4f} | l2: {metrics['loss_step2']:.4f} | w_ref: {cur_refine_weight:.2f}"
                if "z_loss" in metrics:
                    extra += f" | z: {metrics['z_loss']:.3g}"
                groups = " ".join(f"{name}={value:.3g}" for name, value in metrics["gradients"].items())
                print(
                    f"    step {global_step:05d} | lr: {lr_now:.2e} | loss: {metrics['loss']:.4f}{extra} | "
                    f"tokens: {step_tokens} | max_abs_logit: {metrics['max_abs_logit']:.3g} | "
                    f"grad_norm: {grad_norm:.3g} ({groups}) | elapsed: {time.perf_counter() - t_start:.1f}s"
                )

            if save_dir is not None and args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(
                    save_dir / f"step_{global_step:06d}.pt",
                    model, optimizer, scheduler, ema, global_step, epoch, best_loss, args, scaler=scaler,
                    epoch_progress={"batches": consumed, "tokens": epoch_tokens, "sums": epoch_sums},
                    health_state={"ema_loss": health_ema_loss, "best_loss": health_best_loss, "unhealthy_steps": unhealthy_steps},
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if not epoch_tokens:
            if args.max_steps > 0 or epoch < args.epochs:
                continue  # Retry in the next epoch without checkpointing a failed epoch.
            raise RuntimeError(f"No valid optimizer updates in epoch {epoch}")
        avg_train_loss = epoch_sums["loss"] / epoch_tokens
        eval_metric = avg_train_loss
        val_str = ""
        if valid_loader is not None:
            if ema is not None:
                ema.apply_shadow(model)
            val_loss = evaluate_loader(
                exec_model, valid_loader, device, ctc_loss_fn, args.label_smoothing,
                args.refine_loss_weight, amp_enabled, amp_dtype,
            )
            if ema is not None:
                ema.restore(model)
            eval_metric = val_loss
            val_str = f" | val_loss: {val_loss:.4f}"

        refine_str = ""
        if cfg.decoder_type == "ctc_refine":
            refine_str = (f" (l1={epoch_sums['loss_step1']/epoch_tokens:.4f}, "
                          f"l2={epoch_sums['loss_step2']/epoch_tokens:.4f})")

        elapsed = time.perf_counter() - t_start
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  Epoch {epoch:02d} | step {global_step:05d} | lr: {lr_now:.2e} | "
            f"loss: {avg_train_loss:.4f}{refine_str}{val_str} | elapsed: {elapsed:.1f}s"
        )

        if save_dir is not None:
            hs = {"ema_loss": health_ema_loss, "best_loss": health_best_loss, "unhealthy_steps": unhealthy_steps}
            if eval_metric < best_loss:
                best_loss = eval_metric
                if ema is not None:
                    ema.apply_shadow(model)
                save_checkpoint(
                    save_dir / "best.pt", model, optimizer, scheduler, ema, global_step, epoch, best_loss, args,
                    scaler=scaler, health_state=hs,
                )
                if ema is not None:
                    ema.restore(model)
            save_checkpoint(
                save_dir / "latest.pt", model, optimizer, scheduler, ema, global_step, epoch, best_loss, args,
                scaler=scaler, health_state=hs,
            )

    if args.mode == "smoke":
        if ema is not None:
            ema.apply_shadow(model)
        run_smoke_sanity_check(model, train_ds, device, n_eval=8)
        if ema is not None:
            ema.restore(model)


if __name__ == "__main__":
    main()
