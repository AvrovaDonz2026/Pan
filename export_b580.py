#!/usr/bin/env python3
"""
Intel Arc B580 Static W8A8 Export & L2-Residency Audit Tool (`export_b580.py`)

For Pan (`DeepThinNMT`):
  - Loads a `train.py` checkpoint (`--checkpoint`, optional `--use_ema`, auto `unwrap_qat()`)
    OR builds a production-sized dry-run model (`--dry_run`, optional `--share_enc_layers`).
  - Runs lightweight static W8A8 activation calibration (EMA min/max observer on all `nn.Linear`
    inputs) and computes:
      * Per-tensor asymmetric `quint8` [0, 255] activation `scale` & `zero_point`
      * Per-channel symmetric `int8` [-127, 127] weight `scale`
      * Single shared copy for tied `embed.weight` / `lm_head.weight`
  - Verifies FP32 vs simulated static W8A8 logits (cosine similarity, MAE, max abs err, top-1 match).
  - Audits exact static W8A8 residency against the Intel Arc B580 18 MiB L2 cache
    (target: < 14 MiB model weights, >= 4 MiB headroom for activations & Encoder K/V).
  - Validates fixed `batch x seq_len` static shape buckets (full 16k regular XMX GEMM,
    NO dynamic shortlist gather).
  - Writes:
      * `b580_manifest.json`
      * `static_w8a8_scales.json`
      * `run_b580_openvino.py`
  - Includes clean `torch.onnx.export` hooks for `encoder_static.onnx` and
    `decoder_step_static.onnx` (gracefully skipping when `onnx` is not installed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Constants: Intel Arc B580 L2 Cache Budget
# ---------------------------------------------------------------------------

B580_L2_CAPACITY_MIB = 18.0
B580_WEIGHT_BUDGET_MIB = 14.0  # Leaves >= 4.0 MiB for activations & Encoder K/V
B580_MIN_ACT_KV_HEADROOM_MIB = B580_L2_CAPACITY_MIB - B580_WEIGHT_BUDGET_MIB
DEFAULT_BUCKETS = "8x64,16x64,32x64,64x64,32x128,16x256"
BYTES_PER_MIB = 1024.0 ** 2


# ---------------------------------------------------------------------------
# Dynamic Repo Import Helper (works both inside pan_repo and standalone)
# ---------------------------------------------------------------------------

def _resolve_repo_imports(repo_dir: Optional[str] = None):
    candidates: List[Path] = []
    if repo_dir:
        candidates.append(Path(repo_dir).resolve())
    env_dir = os.environ.get("PAN_REPO_DIR")
    if env_dir:
        candidates.append(Path(env_dir).resolve())
    candidates.append(Path(__file__).resolve().parent)

    chosen: Optional[Path] = None
    for cand in candidates:
        if (cand / "model.py").is_file():
            chosen = cand
            break
    if chosen is None:
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Could not locate `model.py` in any of: {searched}. "
            "Pass --repo_dir <path_to_pan_repo> or copy export_b580.py into pan_repo/."
        )

    chosen_str = str(chosen)
    if chosen_str not in sys.path:
        sys.path.insert(0, chosen_str)

    import model as pan_model
    import train as pan_train

    return chosen, pan_model, pan_train


# ---------------------------------------------------------------------------
# Bucket Parsing & Validation
# ---------------------------------------------------------------------------

def parse_buckets(buckets_str: str) -> List[Tuple[int, int]]:
    buckets: List[Tuple[int, int]] = []
    for raw in buckets_str.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if "x" not in tok:
            raise ValueError(f"Invalid bucket '{raw}': expected format '<batch>x<seq_len>' (e.g., 16x64).")
        parts = tok.split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid bucket '{raw}': expected exactly one 'x' separator.")
        b_str, s_str = parts[0].strip(), parts[1].strip()
        if not (b_str.isdigit() and s_str.isdigit()):
            raise ValueError(f"Invalid bucket '{raw}': batch and seq_len must be positive integers.")
        b, s = int(b_str), int(s_str)
        if b < 1 or s < 1:
            raise ValueError(f"Invalid bucket '{raw}': batch and seq_len must be >= 1.")
        buckets.append((b, s))
    if not buckets:
        raise ValueError("No valid shape buckets provided.")
    return buckets


# ---------------------------------------------------------------------------
# Model Loading (`--checkpoint` w/ optional `--use_ema` & auto `unwrap_qat()`)
# ---------------------------------------------------------------------------

def load_or_build_model(args: argparse.Namespace, pan_model, pan_train):
    DeepThinNMT = pan_model.DeepThinNMT
    NMTConfig = pan_model.NMTConfig
    QATLinear = pan_model.QATLinear
    ModelEMA = pan_train.ModelEMA

    source_info: Dict[str, Any] = {}

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "config" not in ckpt or "model_state_dict" not in ckpt:
            raise ValueError(
                f"Checkpoint {ckpt_path} does not match train.py format "
                "(missing 'config' or 'model_state_dict')."
            )
        cfg = NMTConfig.from_dict(ckpt["config"])
        model = DeepThinNMT(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        ema_applied = False
        if args.use_ema:
            ema_state = ckpt.get("ema_state_dict")
            if ema_state is not None:
                ema = ModelEMA(model, decay=float(ema_state.get("decay", 0.999)))
                ema.load_state_dict(ema_state, device=torch.device("cpu"))
                ema.apply_shadow(model)
                ema_applied = True
                print(f"[Model] Applied EMA shadow weights (decay={ema.decay}).")
            else:
                print("[Model] WARNING: --use_ema requested, but checkpoint has no ema_state_dict; using raw weights.")

        if args.share_enc_layers and not cfg.share_enc_layers:
            print("[Model] NOTE: --share_enc_layers ignored when loading --checkpoint (using checkpoint config).")

        # Auto-unwrap QAT wrappers if present
        has_qat_modules = any(isinstance(m, QATLinear) for m in model.modules())
        ckpt_qat_flag = bool(ckpt.get("qat_enabled", False))
        unwrapped_count = 0
        if has_qat_modules or ckpt_qat_flag or getattr(model, "qat_enabled", False):
            unwrapped_count = model.unwrap_qat()
            print(f"[QAT] Unwrapped {unwrapped_count} QATLinear layer(s) to plain nn.Linear.")

        # Ensure tied embedding identity is preserved
        assert model.lm_head.weight is model.embed.weight, "Tied embedding identity broken!"

        source_info = {
            "mode": "checkpoint",
            "checkpoint": str(ckpt_path),
            "step": int(ckpt.get("step", 0)),
            "epoch": int(ckpt.get("epoch", 0)),
            "best_loss": float(ckpt.get("best_loss", float("nan"))),
            "ema_applied": ema_applied,
            "qat_detected_in_ckpt": ckpt_qat_flag or has_qat_modules,
            "qat_unwrapped_layers": unwrapped_count,
        }
    else:
        cfg = NMTConfig(
            vocab_size=16384,
            d_model=256,
            n_heads=8,
            d_ff=512,
            enc_layers=10,
            dec_layers=1,
            decoder_type="ssru",
            share_enc_layers=bool(args.share_enc_layers),
            max_len=256,
            dropout=0.0,
        )
        model = DeepThinNMT(cfg)
        source_info = {
            "mode": "dry_run",
            "checkpoint": None,
            "ema_applied": False,
            "qat_detected_in_ckpt": False,
            "qat_unwrapped_layers": 0,
        }

    model.eval()
    return model, cfg, source_info


# ---------------------------------------------------------------------------
# Calibration Data Builder (Synthetic or TSV)
# ---------------------------------------------------------------------------

def build_calibration_batches(
    cfg,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    calib_tsv: Optional[str],
    spm_model: Optional[str],
    pan_train,
    seed: int = 42,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Returns list of `(src_ids, src_mask, tgt_in_ids)` CPU tensors."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    if calib_tsv:
        tokenizer = pan_train.build_tokenizer(spm_model)
        dataset = pan_train.ParallelTextDataset(
            calib_tsv,
            tokenizer=tokenizer,
            max_len=min(cfg.max_len, seq_len),
            truncate=True,  # Calibration uses a fixed shape, without a parallel training loss.
        )
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        ptr = 0
        for _ in range(n_batches):
            chosen = []
            for _ in range(batch_size):
                chosen.append(dataset[indices[ptr % len(indices)]])
                ptr += 1
            src, src_mask, tgt_in, _, _, _, _ = pan_train.collate_nmt(
                chosen,
                pad_id=cfg.pad_id,
                bos_id=cfg.bos_id,
                eos_id=cfg.eos_id,
            )
            batches.append((src, src_mask, tgt_in))
        print(f"[Calib] Built {len(batches)} batches from {calib_tsv} (batch_size={batch_size}).")
    else:
        low_tok = min(4, max(0, cfg.vocab_size - 1))
        high_tok = max(low_tok + 1, cfg.vocab_size - 1)
        for _ in range(n_batches):
            src = torch.randint(low_tok, high_tok, (batch_size, seq_len), generator=gen, dtype=torch.long)
            src_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
            tgt_in = torch.randint(low_tok, high_tok, (batch_size, max(8, seq_len // 2)), generator=gen, dtype=torch.long)
            tgt_in[:, 0] = cfg.bos_id
            batches.append((src, src_mask, tgt_in))
        print(f"[Calib] Built {len(batches)} synthetic batches (batch_size={batch_size}, seq_len={seq_len}).")

    return batches


# ---------------------------------------------------------------------------
# Static W8A8 Calibration (EMA min/max observer + per-channel INT8 weights)
# ---------------------------------------------------------------------------

def quantize_per_channel_int8(weight: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 weight quantization: grid [-127, 127]."""
    w_f = weight.detach().float()
    max_abs = w_f.abs().amax(dim=1, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=eps).squeeze(1)  # [out_features]
    w_q = torch.clamp(torch.round(w_f / scale.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
    return w_q, scale


def quantize_per_tensor_quint8_static(
    x: torch.Tensor,
    scale: float,
    zero_point: int,
) -> torch.Tensor:
    """Apply static per-tensor asymmetric quint8 [0, 255] fake quantization."""
    x_f = x.float()
    q = torch.clamp(torch.round(x_f / scale + zero_point), 0.0, 255.0)
    return ((q - zero_point) * scale).to(x.dtype)


class EMAMinMaxObserver:
    """Lightweight EMA min/max activation observer for static quint8 calibration."""

    def __init__(self, ema_decay: float = 0.1):
        self.ema_decay = ema_decay
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None
        self.num_obs: int = 0

    @torch.no_grad()
    def observe(self, x: torch.Tensor) -> None:
        x_f = x.detach().float()
        cur_min = float(min(x_f.amin().item(), 0.0))
        cur_max = float(max(x_f.amax().item(), 0.0))
        if self.min_val is None or self.max_val is None:
            self.min_val = cur_min
            self.max_val = cur_max
        else:
            a = self.ema_decay
            self.min_val = (1.0 - a) * self.min_val + a * cur_min
            self.max_val = (1.0 - a) * self.max_val + a * cur_max
        self.num_obs += 1

    def compute_qparams(self, eps: float = 1e-8) -> Tuple[float, int]:
        if self.min_val is None or self.max_val is None:
            return eps, 0
        lo = min(self.min_val, 0.0)
        hi = max(self.max_val, 0.0)
        scale = max((hi - lo) / 255.0, eps)
        zp = int(round(min(max(-lo / scale, 0.0), 255.0)))
        return float(scale), zp


@torch.inference_mode()
def calibrate_and_quantize_static_w8a8(
    model: nn.Module,
    calib_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ema_decay: float = 0.1,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Runs static W8A8 activation calibration over `calib_batches`, computes per-channel
    symmetric INT8 weight scales (deduplicating tied `embed.weight` / `lm_head.weight`),
    and measures FP32 vs static W8A8 logit fidelity (cosine similarity, MAE, max err, top-1).
    """
    observers: Dict[str, EMAMinMaxObserver] = {}
    handles = []

    def make_pre_hook(layer_name: str):
        obs = EMAMinMaxObserver(ema_decay=ema_decay)
        observers[layer_name] = obs

        def _pre_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...]):
            if inputs and isinstance(inputs[0], torch.Tensor):
                obs.observe(inputs[0])

        return _pre_hook

    linear_modules: List[Tuple[str, nn.Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]
    for name, mod in linear_modules:
        handles.append(mod.register_forward_pre_hook(make_pre_hook(name)))

    # 1. Run calibration forward passes
    t0 = time.perf_counter()
    for src, src_mask, tgt_in in calib_batches:
        if model.cfg.decoder_type == "ssru":
            _ = model.forward_ssru(src, tgt_in, src_mask=src_mask)
        elif model.cfg.decoder_type == "ctc":
            _ = model.forward_ctc(src, src_mask=src_mask)
        else:
            _ = model.forward_ctc_refine(src, src_mask=src_mask)
    t_calib = time.perf_counter() - t0

    for h in handles:
        h.remove()

    # 2. Compute activation qparams & per-channel INT8 weight scales (tied weights quantized ONCE)
    weight_ptr_to_canon: Dict[int, str] = {}
    tied_embed_ptr = id(model.embed.weight)
    tied_embed_canon = "embed.weight"

    weight_scales: Dict[str, Dict[str, Any]] = {}
    activation_qparams: Dict[str, Dict[str, Any]] = {}

    # Quantize tied embedding table FIRST so lm_head references it cleanly
    w_q_emb, w_s_emb = quantize_per_channel_int8(model.embed.weight)
    weight_ptr_to_canon[tied_embed_ptr] = tied_embed_canon
    dequant_cache: Dict[int, torch.Tensor] = {
        tied_embed_ptr: (w_q_emb.float() * w_s_emb.unsqueeze(1)).to(model.embed.weight.dtype)
    }
    weight_scales[tied_embed_canon] = {
        "scheme": "per_channel_symmetric_int8",
        "shape": list(model.embed.weight.shape),
        "tied_with": ["lm_head.weight"] if model.lm_head.weight is model.embed.weight else [],
        "scale_min": float(w_s_emb.min().item()),
        "scale_max": float(w_s_emb.max().item()),
        "scale_mean": float(w_s_emb.mean().item()),
        "per_channel_scales": [round(float(v), 8) for v in w_s_emb.tolist()],
    }

    for name, mod in linear_modules:
        obs = observers[name]
        act_scale, act_zp = obs.compute_qparams()
        activation_qparams[name] = {
            "scheme": "per_tensor_asymmetric_quint8",
            "scale": act_scale,
            "zero_point": act_zp,
            "observed_min": obs.min_val,
            "observed_max": obs.max_val,
            "num_observations": obs.num_obs,
        }

        w_ptr = id(mod.weight)
        w_key = f"{name}.weight"
        if w_ptr in weight_ptr_to_canon:
            canon = weight_ptr_to_canon[w_ptr]
            if w_key not in weight_scales:
                weight_scales[w_key] = {
                    "scheme": "tied_reference",
                    "shared_with": canon,
                    "shape": list(mod.weight.shape),
                }
        else:
            w_q, w_s = quantize_per_channel_int8(mod.weight)
            weight_ptr_to_canon[w_ptr] = w_key
            dequant_cache[w_ptr] = (w_q.float() * w_s.unsqueeze(1)).to(mod.weight.dtype)
            weight_scales[w_key] = {
                "scheme": "per_channel_symmetric_int8",
                "shape": list(mod.weight.shape),
                "scale_min": float(w_s.min().item()),
                "scale_max": float(w_s.max().item()),
                "scale_mean": float(w_s.mean().item()),
                "per_channel_scales": [round(float(v), 8) for v in w_s.tolist()],
            }

    # 3. Verify FP32 vs Simulated Static W8A8 logits on the first calibration batch
    src_v, mask_v, tgt_v = calib_batches[0]
    if model.cfg.decoder_type == "ssru":
        logits_fp32 = model.forward_ssru(src_v, tgt_v, src_mask=mask_v).float()
    elif model.cfg.decoder_type == "ctc":
        logits_fp32 = model.forward_ctc(src_v, src_mask=mask_v).float()
    else:
        _, logits_fp32 = model.forward_ctc_refine(src_v, src_mask=mask_v)
        logits_fp32 = logits_fp32.float()

    # Temporarily swap linear forwards & tied embedding weight to simulate static W8A8
    orig_forwards: Dict[str, Any] = {}
    orig_embed_data = model.embed.weight.data.clone()
    try:
        model.embed.weight.data.copy_(dequant_cache[tied_embed_ptr])
        for name, mod in linear_modules:
            orig_forwards[name] = mod.forward
            act_s = activation_qparams[name]["scale"]
            act_zp = activation_qparams[name]["zero_point"]
            w_deq = dequant_cache[id(mod.weight)]

            def _make_qforward(m: nn.Linear, w_dq: torch.Tensor, s: float, zp: int):
                def _qf(x: torch.Tensor) -> torch.Tensor:
                    x_q = quantize_per_tensor_quint8_static(x, s, zp)
                    return F.linear(x_q, w_dq, m.bias)
                return _qf

            mod.forward = _make_qforward(mod, w_deq, act_s, act_zp)  # type: ignore[method-assign]

        if model.cfg.decoder_type == "ssru":
            logits_w8a8 = model.forward_ssru(src_v, tgt_v, src_mask=mask_v).float()
        elif model.cfg.decoder_type == "ctc":
            logits_w8a8 = model.forward_ctc(src_v, src_mask=mask_v).float()
        else:
            _, logits_w8a8 = model.forward_ctc_refine(src_v, src_mask=mask_v)
            logits_w8a8 = logits_w8a8.float()
    finally:
        model.embed.weight.data.copy_(orig_embed_data)
        for name, mod in linear_modules:
            mod.forward = orig_forwards[name]  # type: ignore[method-assign]

    # Compute fidelity metrics
    diff = (logits_fp32 - logits_w8a8).abs()
    cos_flat = float(F.cosine_similarity(logits_fp32.reshape(1, -1), logits_w8a8.reshape(1, -1), dim=-1).item())
    cos_tok = float(F.cosine_similarity(logits_fp32.reshape(-1, logits_fp32.size(-1)),
                                        logits_w8a8.reshape(-1, logits_w8a8.size(-1)), dim=-1).mean().item())
    top1_agree = float((logits_fp32.argmax(dim=-1) == logits_w8a8.argmax(dim=-1)).float().mean().item() * 100.0)

    metrics = {
        "calib_time_s": round(t_calib, 4),
        "num_linear_layers_observed": len(linear_modules),
        "num_unique_int8_weight_tensors": len(weight_ptr_to_canon),
        "tied_embed_lm_head_shared": bool(model.lm_head.weight is model.embed.weight),
        "cosine_sim_flat": round(cos_flat, 6),
        "cosine_sim_mean_token": round(cos_tok, 6),
        "mae": round(float(diff.mean().item()), 6),
        "max_abs_err": round(float(diff.max().item()), 6),
        "top1_agreement_pct": round(top1_agree, 2),
    }

    scales_payload = {
        "format": "pan_static_w8a8_v1",
        "quant_scheme": {
            "weights": "per_channel_symmetric_int8 [-127, 127]",
            "activations": "per_tensor_asymmetric_quint8 [0, 255]",
            "tied_embed_lm_head": "single shared INT8 copy",
        },
        "calibration_metrics": metrics,
        "activation_qparams": activation_qparams,
        "weight_scales": weight_scales,
    }
    return scales_payload, metrics


# ---------------------------------------------------------------------------
# Intel Arc B580 18 MiB L2 Residency Audit
# ---------------------------------------------------------------------------

def run_b580_l2_audit(
    model: nn.Module,
    cfg,
    buckets: List[Tuple[int, int]],
    pan_model,
) -> Dict[str, Any]:
    """
    Computes exact static W8A8 memory footprint (bytes & MiB) deduplicated by tensor
    pointer identity (`id(p)`), plus per-bucket activation and Encoder K/V footprints.
    """
    seen_int8: set[int] = set()
    seen_fp32: set[int] = set()

    enc_int8_bytes = 0
    enc_scale_bytes = 0
    dec_int8_bytes = 0
    dec_scale_bytes = 0
    embed_int8_bytes = 0
    embed_scale_bytes = 0
    fp32_norm_bias_bytes = 0

    # 1. Tied Embed / LM-Head (single shared copy)
    emb_w = model.embed.weight
    seen_int8.add(id(emb_w))
    embed_int8_bytes += emb_w.numel() * 1
    embed_scale_bytes += emb_w.size(0) * 4

    # 2. Classify every nn.Linear weight and bias
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w_ptr = id(mod.weight)
            if w_ptr not in seen_int8:
                seen_int8.add(w_ptr)
                w_bytes = mod.weight.numel() * 1
                s_bytes = mod.out_features * 4
                if name.startswith("encoder_layers"):
                    enc_int8_bytes += w_bytes
                    enc_scale_bytes += s_bytes
                else:
                    dec_int8_bytes += w_bytes
                    dec_scale_bytes += s_bytes
            if mod.bias is not None and id(mod.bias) not in seen_fp32:
                seen_fp32.add(id(mod.bias))
                fp32_norm_bias_bytes += mod.bias.numel() * 4

    # 3. Remaining FP32 params (RMSNorm weights, etc.)
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen_int8 or pid in seen_fp32:
            continue
        seen_fp32.add(pid)
        fp32_norm_bias_bytes += p.numel() * 4

    total_int8_weights_only = enc_int8_bytes + dec_int8_bytes + embed_int8_bytes
    total_scale_bytes = enc_scale_bytes + dec_scale_bytes + embed_scale_bytes
    total_weight_bytes = total_int8_weights_only + total_scale_bytes + fp32_norm_bias_bytes

    total_weight_mib = total_weight_bytes / BYTES_PER_MIB
    headroom_mib = B580_L2_CAPACITY_MIB - total_weight_mib

    if total_weight_mib < B580_WEIGHT_BUDGET_MIB:
        verdict = "PASS"
        verdict_reason = (
            f"Static W8A8 model weights ({total_weight_mib:.2f} MiB) are under the "
            f"{B580_WEIGHT_BUDGET_MIB:.1f} MiB budget, leaving {headroom_mib:.2f} MiB "
            f"(>= {B580_MIN_ACT_KV_HEADROOM_MIB:.1f} MiB) for activations & Encoder K/V."
        )
    elif total_weight_mib <= B580_L2_CAPACITY_MIB:
        verdict = "WARN"
        verdict_reason = (
            f"Static W8A8 model weights ({total_weight_mib:.2f} MiB) fit in 18 MiB L2 "
            f"but exceed the {B580_WEIGHT_BUDGET_MIB:.1f} MiB target budget, leaving only "
            f"{headroom_mib:.2f} MiB for activations & Encoder K/V."
        )
    else:
        verdict = "FAIL"
        verdict_reason = (
            f"Static W8A8 model weights ({total_weight_mib:.2f} MiB) exceed the "
            f"B580 {B580_L2_CAPACITY_MIB:.1f} MiB L2 cache by {-headroom_mib:.2f} MiB."
        )

    # 4. Per-bucket activation & Encoder K/V footprint (FP16 activations/KV + full 16k XMX GEMM tile)
    bucket_rows: List[Dict[str, Any]] = []
    for b, s in buckets:
        # Encoder K/V cached for cross-attention in FP16 (2 bytes/elem)
        kv_bytes = (
            cfg.dec_layers * 2 * b * s * cfg.d_model * 2
            if cfg.decoder_type == "ssru"
            else 0
        )
        # Encoder output tensor [B, S, D] in FP16
        enc_out_bytes = b * s * cfg.d_model * 2
        # Peak SwiGLU / layer ping-pong activation working set in FP16
        peak_act_bytes = 2 * b * s * cfg.d_ff * 2
        # Decoder SSRU recurrent state [dec_layers, B, D] in FP16
        ssru_state_bytes = cfg.dec_layers * b * cfg.d_model * 2 if cfg.decoder_type == "ssru" else 0
        # Full vocab XMX GEMM output tile (1 decode step: [B, 1, vocab_size] in FP16)
        lm_head_tile_bytes = b * 1 * cfg.vocab_size * 2

        act_kv_bytes = kv_bytes + enc_out_bytes + peak_act_bytes + ssru_state_bytes + lm_head_tile_bytes
        act_kv_mib = act_kv_bytes / BYTES_PER_MIB
        bucket_total_mib = total_weight_mib + act_kv_mib
        exceeds_max_len = s > cfg.max_len

        bucket_rows.append({
            "bucket": f"{b}x{s}",
            "batch": b,
            "seq_len": s,
            "exceeds_max_len": exceeds_max_len,
            "encoder_kv_mib": round(kv_bytes / BYTES_PER_MIB, 3),
            "activations_mib": round((enc_out_bytes + peak_act_bytes + ssru_state_bytes) / BYTES_PER_MIB, 3),
            "lm_head_16k_tile_mib": round(lm_head_tile_bytes / BYTES_PER_MIB, 3),
            "total_act_kv_mib": round(act_kv_mib, 3),
            "total_l2_mib": round(bucket_total_mib, 3),
            "l2_status": "FIT" if bucket_total_mib <= B580_L2_CAPACITY_MIB else "SPILL",
        })

    size_info = pan_model.estimate_model_size(model)
    return {
        "hardware": "Intel Arc B580 (Xe2 BMG-G21)",
        "l2_capacity_mib": B580_L2_CAPACITY_MIB,
        "weight_budget_mib": B580_WEIGHT_BUDGET_MIB,
        "min_act_kv_headroom_mib": B580_MIN_ACT_KV_HEADROOM_MIB,
        "unique_params": int(size_info["unique_params"]),
        "fp32_baseline_mib": round(float(size_info["fp32_mb"]), 3),
        "weights_breakdown_mib": {
            "encoder_int8_only_mib": round(enc_int8_bytes / BYTES_PER_MIB, 3),
            "encoder_scales_fp32_mib": round(enc_scale_bytes / BYTES_PER_MIB, 3),
            "decoder_int8_only_mib": round(dec_int8_bytes / BYTES_PER_MIB, 3),
            "decoder_scales_fp32_mib": round(dec_scale_bytes / BYTES_PER_MIB, 3),
            "tied_embed_lm_head_int8_only_mib": round(embed_int8_bytes / BYTES_PER_MIB, 3),
            "tied_embed_lm_head_scales_fp32_mib": round(embed_scale_bytes / BYTES_PER_MIB, 3),
            "fp32_rmsnorm_and_bias_mib": round(fp32_norm_bias_bytes / BYTES_PER_MIB, 3),
            "total_int8_weights_only_mib": round(total_int8_weights_only / BYTES_PER_MIB, 3),
            "total_scales_fp32_mib": round(total_scale_bytes / BYTES_PER_MIB, 3),
            "total_model_weight_mib": round(total_weight_mib, 3),
        },
        "l2_headroom_after_weights_mib": round(headroom_mib, 3),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "buckets": bucket_rows,
    }


# ---------------------------------------------------------------------------
# ONNX Static Export Hooks (Gracefully skips if `onnx` is not installed)
# ---------------------------------------------------------------------------

class _EncoderStaticWrapper(nn.Module):
    """Static encoder graph exporting `enc_out` (+ cached cross-attn K/V for SSRU)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor):
        enc_out = self.model.encode(src_ids, src_mask=src_mask)
        if self.model.cfg.decoder_type == "ssru":
            outs: List[torch.Tensor] = [enc_out]
            for layer in self.model.decoder_layers:
                k, v = layer.cross_attn.project_kv(enc_out)
                outs.extend([k, v])
            return tuple(outs)
        return enc_out


class _DecoderStepStaticWrapper(nn.Module):
    """Single-step static SSRU decoder graph using full vocab regular XMX GEMM."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        tgt_id: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor,
        ssru_state: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
    ):
        x = self.model.embed(tgt_id)
        x, new_state = self.model.decoder_layers[0](
            x,
            enc_out,
            src_mask=src_mask,
            ssru_state=ssru_state,
            cached_kv=(cached_k, cached_v),
        )
        # Full regular XMX GEMM over entire vocab (NO dynamic shortlist gather)
        logits = self.model.project_logits(self.model.dec_norm(x))
        return logits, new_state


def try_export_onnx(
    model: nn.Module,
    cfg,
    output_dir: Path,
    bucket: Tuple[int, int],
    skip_onnx: bool = False,
) -> Dict[str, Any]:
    if skip_onnx:
        msg = "ONNX export explicitly skipped via --skip_onnx."
        print(f"[ONNX] {msg}")
        return {"status": "skipped", "reason": msg, "files": []}

    if importlib.util.find_spec("onnx") is None:
        msg = (
            "`onnx` package is not installed in this environment. "
            "Skipping `encoder_static.onnx` and `decoder_step_static.onnx` export "
            "(calibration, cosine similarity check, and B580 L2 manifest completed). "
            "Install with: pip install onnx"
        )
        print(f"[ONNX] SKIP: {msg}")
        return {"status": "skipped", "reason": "onnx not installed", "files": []}

    b, s = bucket
    enc_path = output_dir / "encoder_static.onnx"
    dec_path = output_dir / "decoder_step_static.onnx"
    exported: List[str] = []

    enc_wrap = _EncoderStaticWrapper(model).eval()
    dummy_src = torch.ones((b, s), dtype=torch.long)
    dummy_mask = torch.ones((b, s), dtype=torch.bool)
    enc_outputs = ["enc_out"]
    if cfg.decoder_type == "ssru":
        for i in range(cfg.dec_layers):
            enc_outputs.extend([f"cached_k_{i}", f"cached_v_{i}"])

    torch.onnx.export(
        enc_wrap,
        (dummy_src, dummy_mask),
        str(enc_path),
        input_names=["src_ids", "src_mask"],
        output_names=enc_outputs,
        opset_version=17,
        do_constant_folding=True,
    )
    exported.append(str(enc_path))
    print(f"[ONNX] Exported static encoder: {enc_path}")

    if cfg.decoder_type == "ssru" and cfg.dec_layers == 1:
        dec_wrap = _DecoderStepStaticWrapper(model).eval()
        head_dim = cfg.d_model // cfg.n_heads
        dummy_tgt = torch.full((b, 1), cfg.bos_id, dtype=torch.long)
        dummy_enc = torch.zeros((b, s, cfg.d_model), dtype=torch.float32)
        dummy_state = torch.zeros((b, cfg.d_model), dtype=torch.float32)
        dummy_k = torch.zeros((b, cfg.n_heads, s, head_dim), dtype=torch.float32)
        dummy_v = torch.zeros((b, cfg.n_heads, s, head_dim), dtype=torch.float32)

        torch.onnx.export(
            dec_wrap,
            (dummy_tgt, dummy_enc, dummy_mask, dummy_state, dummy_k, dummy_v),
            str(dec_path),
            input_names=["tgt_id", "enc_out", "src_mask", "ssru_state", "cached_k", "cached_v"],
            output_names=["logits", "next_ssru_state"],
            opset_version=17,
            do_constant_folding=True,
        )
        exported.append(str(dec_path))
        print(f"[ONNX] Exported static decoder step: {dec_path}")
    else:
        print(
            f"[ONNX] Note: decoder_step_static.onnx export is configured for 1L SSRU; "
            f"current config is decoder={cfg.decoder_type}, dec_layers={cfg.dec_layers}."
        )

    return {
        "status": "exported",
        "bucket": f"{b}x{s}",
        "opset": 17,
        "files": exported,
    }


# ---------------------------------------------------------------------------
# OpenVINO Static GPU Deployment Snippet Generator
# ---------------------------------------------------------------------------

def write_openvino_snippet(output_dir: Path, manifest: Dict[str, Any]) -> Path:
    snippet_path = output_dir / "run_b580_openvino.py"
    first_bucket = manifest["l2_audit"]["buckets"][0]
    b, s = first_bucket["batch"], first_bucket["seq_len"]
    code = f'''#!/usr/bin/env python3
"""
Generated Intel Arc B580 OpenVINO Static GPU Deployment Snippet
Model: Pan DeepThinNMT ({manifest["config"]["enc_layers"]}L+{manifest["config"]["dec_layers"]}L, d={manifest["config"]["d_model"]}, vocab={manifest["config"]["vocab_size"]}, share_enc_layers={manifest["config"]["share_enc_layers"]})
Target bucket: {b}x{s} (full {manifest["config"]["vocab_size"]} regular XMX GEMM, NO dynamic shortlist gather)
"""

from pathlib import Path
import numpy as np
import openvino as ov

EXPORT_DIR = Path(__file__).resolve().parent
ENC_ONNX = EXPORT_DIR / "encoder_static.onnx"
DEC_ONNX = EXPORT_DIR / "decoder_step_static.onnx"
BATCH_SIZE = {b}
SEQ_LEN = {s}

def main():
    core = ov.Core()
    ov_config = {{
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": "i8",
        "NUM_STREAMS": "1",
        "CACHE_DIR": str(EXPORT_DIR / "ov_cache"),
    }}
    print("[OV] Available devices:", core.available_devices)

    enc_model = core.read_model(str(ENC_ONNX))
    enc_model.reshape({{
        "src_ids": [BATCH_SIZE, SEQ_LEN],
        "src_mask": [BATCH_SIZE, SEQ_LEN],
    }})
    enc_compiled = core.compile_model(enc_model, "GPU", ov_config)

    dec_model = core.read_model(str(DEC_ONNX))
    dec_compiled = core.compile_model(dec_model, "GPU", ov_config)

    # Smoke test static execution
    src_ids = np.ones((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
    src_mask = np.ones((BATCH_SIZE, SEQ_LEN), dtype=np.bool_)
    enc_res = enc_compiled({{"src_ids": src_ids, "src_mask": src_mask}})
    enc_out = enc_res[enc_compiled.output("enc_out")]
    cached_k = enc_res[enc_compiled.output("cached_k_0")]
    cached_v = enc_res[enc_compiled.output("cached_v_0")]

    tgt_id = np.full((BATCH_SIZE, 1), {manifest["config"]["bos_id"]}, dtype=np.int64)
    ssru_state = np.zeros((BATCH_SIZE, {manifest["config"]["d_model"]}), dtype=np.float32)
    dec_res = dec_compiled({{
        "tgt_id": tgt_id,
        "enc_out": enc_out,
        "src_mask": src_mask,
        "ssru_state": ssru_state,
        "cached_k": cached_k,
        "cached_v": cached_v,
    }})
    logits = dec_res[dec_compiled.output("logits")]
    print("[OV] Static B580 smoke OK. Logits shape:", logits.shape)

if __name__ == "__main__":
    main()
'''
    snippet_path.write_text(code, encoding="utf-8")
    return snippet_path


# ---------------------------------------------------------------------------
# Pretty Summary Printer
# ---------------------------------------------------------------------------

def print_audit_summary(audit: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    wb = audit["weights_breakdown_mib"]
    print("\n" + "=" * 78)
    print(f"INTEL ARC B580 STATIC W8A8 & 18 MiB L2 RESIDENCY AUDIT  [{audit['verdict']}]")
    print("=" * 78)
    print(f"  Unique Params              : {audit['unique_params']:,} (FP32 baseline: {audit['fp32_baseline_mib']:.3f} MiB)")
    print(f"  Encoder INT8 (+scales)     : {wb['encoder_int8_only_mib']:.3f} MiB (+ {wb['encoder_scales_fp32_mib']:.3f} MiB FP32 scales)")
    print(f"  Decoder INT8 (+scales)     : {wb['decoder_int8_only_mib']:.3f} MiB (+ {wb['decoder_scales_fp32_mib']:.3f} MiB FP32 scales)")
    print(f"  Tied Embed/LM-Head INT8    : {wb['tied_embed_lm_head_int8_only_mib']:.3f} MiB (+ {wb['tied_embed_lm_head_scales_fp32_mib']:.3f} MiB FP32 scales) [1x shared]")
    print(f"  FP32 RMSNorm & Bias        : {wb['fp32_rmsnorm_and_bias_mib']:.3f} MiB")
    print("-" * 78)
    print(f"  TOTAL Static W8A8 Weights  : {wb['total_model_weight_mib']:.3f} MiB  (budget: < {audit['weight_budget_mib']:.1f} MiB)")
    print(f"  Remaining L2 Headroom      : {audit['l2_headroom_after_weights_mib']:.3f} MiB  (of {audit['l2_capacity_mib']:.1f} MiB L2)")
    print(f"  Verdict                    : {audit['verdict']} — {audit['verdict_reason']}")
    print("-" * 78)
    print("  Per-Bucket Static Shape Audit (FP16 K/V + Activations + Full 16k XMX Tile):")
    print(f"    {'Bucket':<10} {'KV (MiB)':>10} {'Act (MiB)':>10} {'LM16k':>9} {'Total L2':>10} {'Status':>8}")
    for row in audit["buckets"]:
        flag = "*" if row["exceeds_max_len"] else ""
        print(
            f"    {row['bucket'] + flag:<10} {row['encoder_kv_mib']:>10.3f} "
            f"{row['activations_mib']:>10.3f} {row['lm_head_16k_tile_mib']:>9.3f} "
            f"{row['total_l2_mib']:>10.3f} {row['l2_status']:>8}"
        )
    print("-" * 78)
    print("  Static W8A8 vs FP32 Logit Fidelity:")
    print(
        f"    Cosine Sim (flat / tok)  : {metrics['cosine_sim_flat']:.6f} / {metrics['cosine_sim_mean_token']:.6f}"
    )
    print(
        f"    MAE / Max Abs Error      : {metrics['mae']:.6f} / {metrics['max_abs_err']:.6f}"
    )
    print(f"    Top-1 Token Agreement    : {metrics['top1_agreement_pct']:.2f}%")
    print(f"    Linear Layers Observed   : {metrics['num_linear_layers_observed']} (unique INT8 weights: {metrics['num_unique_int8_weight_tensors']})")
    print("=" * 78 + "\n")


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pan DeepThinNMT Intel Arc B580 Static W8A8 Export & 18 MiB L2 Residency Audit"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=str, default=None, help="Path to train.py .pt checkpoint")
    src.add_argument("--dry_run", action="store_true", help="Instantiate production 10L+1L d=256 d_ff=512 vocab=16384 SSRU model")

    p.add_argument("--use_ema", action="store_true", help="Apply EMA shadow weights from checkpoint when available")
    p.add_argument("--share_enc_layers", action="store_true", help="Enable 2x encoder layer weight sharing in --dry_run mode")
    p.add_argument("--output_dir", type=str, default="/tmp/pan_b580_export", help="Output directory for manifest, scales, ONNX & OV snippet")
    p.add_argument("--calib_batches", type=int, default=8, help="Number of calibration batches for static W8A8 observer (default: 8)")
    p.add_argument("--calib_tsv", type=str, default=None, help="Optional TSV parallel corpus for activation calibration")
    p.add_argument("--spm_model", type=str, default=None, help="Optional SentencePiece .model for --calib_tsv")
    p.add_argument("--calib_batch_size", type=int, default=4, help="Batch size for calibration passes (default: 4)")
    p.add_argument("--calib_seq_len", type=int, default=32, help="Sequence length for synthetic calibration (default: 32)")
    p.add_argument("--ema_decay", type=float, default=0.1, help="EMA smoothing factor for min/max activation observer (default: 0.1)")
    p.add_argument("--buckets", type=str, default=DEFAULT_BUCKETS, help=f"Comma-separated batchxseq buckets (default: {DEFAULT_BUCKETS})")
    p.add_argument("--skip_onnx", action="store_true", help="Explicitly skip ONNX export")
    p.add_argument("--repo_dir", type=str, default=None, help="Optional path to pan_repo containing model.py and train.py")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    repo_path, pan_model, pan_train = _resolve_repo_imports(args.repo_dir)
    print(f"[Repo] Loaded model.py / train.py from: {repo_path}")

    buckets = parse_buckets(args.buckets)
    print(f"[Buckets] Validated {len(buckets)} static shape buckets: {', '.join(f'{b}x{s}' for b, s in buckets)}")

    model, cfg, source_info = load_or_build_model(args, pan_model, pan_train)
    print(
        f"[Model] mode={source_info['mode']} | decoder={cfg.decoder_type} | "
        f"enc={cfg.enc_layers}L (share={cfg.share_enc_layers}) | dec={cfg.dec_layers}L | "
        f"d={cfg.d_model} | heads={cfg.n_heads} | d_ff={cfg.d_ff} | vocab={cfg.vocab_size}"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    calib_batches = build_calibration_batches(
        cfg=cfg,
        n_batches=max(1, args.calib_batches),
        batch_size=max(1, args.calib_batch_size),
        seq_len=max(2, args.calib_seq_len),
        calib_tsv=args.calib_tsv,
        spm_model=args.spm_model,
        pan_train=pan_train,
        seed=args.seed,
    )

    scales_payload, metrics = calibrate_and_quantize_static_w8a8(
        model=model,
        calib_batches=calib_batches,
        ema_decay=args.ema_decay,
    )

    audit = run_b580_l2_audit(model=model, cfg=cfg, buckets=buckets, pan_model=pan_model)
    onnx_info = try_export_onnx(
        model=model,
        cfg=cfg,
        output_dir=output_dir,
        bucket=buckets[0],
        skip_onnx=args.skip_onnx,
    )

    scales_path = output_dir / "static_w8a8_scales.json"
    scales_path.write_text(json.dumps(scales_payload, indent=2), encoding="utf-8")

    manifest: Dict[str, Any] = {
        "schema_version": "pan_b580_manifest_v1",
        "source": source_info,
        "config": cfg.to_dict(),
        "quant_metrics": metrics,
        "l2_audit": audit,
        "onnx_export": onnx_info,
        "artifacts": {
            "manifest": str(output_dir / "b580_manifest.json"),
            "scales": str(scales_path),
            "openvino_snippet": str(output_dir / "run_b580_openvino.py"),
        },
    }

    ov_snippet_path = write_openvino_snippet(output_dir, manifest)
    manifest_path = output_dir / "b580_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print_audit_summary(audit, metrics)
    print(f"[Output] Wrote manifest        : {manifest_path}")
    print(f"[Output] Wrote W8A8 scales     : {scales_path}")
    print(f"[Output] Wrote OpenVINO script : {ov_snippet_path}")


if __name__ == "__main__":
    main()
