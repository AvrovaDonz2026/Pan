#!/usr/bin/env python3
"""
Pan GPU L2 Cache vs CPU L2/L3 Inference Analysis & Benchmark (`bench_gpu_l2.py`)

Features:
  1. `--analyze_only`:
     - Instantiates production `DeepThinNMT` (`10L+1L, d_model=256, n_heads=8, d_ff=512, vocab_size=16384`)
       from `model.py` and computes exact unique parameter counts per component.
     - Reports FP16 / INT8 / W4A8 working-set sizes (Encoder, Decoder, k=512 Shortlist, Embedding, Total).
     - Computes exact analytical FLOPs (2 * MACs) and minimum weight + activation memory traffic per sentence
       (`src_len=24, tgt_len=24`, `ctc_upsample=2`, `shortlist_k=512`) for both `1L-SSRU` and `2-Step CTC-Refine`.
     - Models Roofline + CUDA Kernel Launch Overhead (eager 5-8 us/kernel vs 1 CUDA Graph launch) across
       NVIDIA T4, L4, RTX 4090, and A100-80GB for `batch = 1, 8, 32, 64`.
     - Compares directly against Pan's measured CPU L2/L3 baseline (2-core Xeon Platinum 8481C, dynamic INT8).

  2. Live CUDA Benchmark (Colab / GPU):
     - Runs real Eager FP16/BF16 and `torch.cuda.CUDAGraph` benchmarks on production `DeepThinNMT`
       (`1L-SSRU` and `2-Step CTC-Refine`) across `batch = 1, 8, 32, 64`.
     - Uses CUDA Events for accurate GPU timing and reports `batch_ms`, `ms/sent`, and `tok/s`.

Usage:
  # CPU analytical verification (no GPU required)
  python3 bench_gpu_l2.py --analyze_only

  # Colab / CUDA GPU real benchmark + analysis
  python3 bench_gpu_l2.py --dtype fp16 --batches 1,8,32,64
  python3 bench_gpu_l2.py --dtype bf16 --shortlist_k 512 --iters 100
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Locate and import production `model.py` (without modifying repo files)
# ---------------------------------------------------------------------------

DEFAULT_PAN_REPO = Path(
    "/working_dir/c_2d0cecc2fe0a6b2f/artifacts/file_generation/ttl=63d/intermediate/pan_repo"
)


def _import_pan_model(repo_dir: Optional[str] = None):
    candidates = []
    if repo_dir:
        candidates.append(Path(repo_dir))
    candidates.extend([
        Path(__file__).resolve().parent,
        Path.cwd(),
        DEFAULT_PAN_REPO,
    ])
    for cand in candidates:
        if (cand / "model.py").is_file():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            break
    from model import DeepThinNMT, NMTConfig, count_unique_parameters  # type: ignore
    return DeepThinNMT, NMTConfig, count_unique_parameters


# ---------------------------------------------------------------------------
# Hardware Specs (Public Peak Specs + Analytical L2 Bandwidth Assumptions)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GPUSpec:
    name: str
    l2_mb: float
    dram_bw_gbs: float        # Peak GDDR6 / GDDR6X / HBM2e bandwidth (GB/s)
    l2_bw_gbs: float          # Analytical effective L2 cache bandwidth (GB/s)
    fp16_tflops: float        # Peak FP16 Tensor Core TFLOPS (dense)
    int8_tops: float          # Peak INT8 Tensor Core TOPS (dense)
    dram_type: str
    eff_compute_util: float = 0.55  # Practical utilization for small M/N/K GEMMs
    eff_dram_util: float = 0.78     # Practical achievable DRAM bandwidth fraction
    eff_l2_util: float = 0.65       # Practical achievable L2 bandwidth fraction


GPU_SPECS: List[GPUSpec] = [
    GPUSpec(
        name="NVIDIA T4",
        l2_mb=4.0,
        dram_bw_gbs=320.0,
        l2_bw_gbs=1200.0,
        fp16_tflops=65.0,
        int8_tops=130.0,
        dram_type="GDDR6",
    ),
    GPUSpec(
        name="NVIDIA L4",
        l2_mb=48.0,
        dram_bw_gbs=300.0,
        l2_bw_gbs=2400.0,
        fp16_tflops=121.0,
        int8_tops=242.0,
        dram_type="GDDR6",
    ),
    GPUSpec(
        name="NVIDIA RTX 4090",
        l2_mb=72.0,
        dram_bw_gbs=1008.0,
        l2_bw_gbs=3500.0,
        fp16_tflops=165.0,
        int8_tops=330.0,
        dram_type="GDDR6X",
    ),
    GPUSpec(
        name="NVIDIA A100-80GB",
        l2_mb=40.0,
        dram_bw_gbs=2039.0,
        l2_bw_gbs=5000.0,
        fp16_tflops=312.0,
        int8_tops=624.0,
        dram_type="HBM2e",
    ),
]

# Measured CPU L2/L3 baselines from pan_repo/README.md
# Intel Xeon Platinum 8481C (2 logical cores, threads=2), PyTorch 2.15.0+cpu, dynamic INT8, batch=1, src=24->out=24
CPU_BASELINES = {
    "ssru": {"ms_per_sent": 13.98, "tok_per_sec": 1717.2, "note": "2-core Xeon 8481C, dyn-INT8, sl_k=128"},
    "ctc": {"ms_per_sent": 8.01, "tok_per_sec": 2996.6, "note": "2-core Xeon 8481C, dyn-INT8, sl_k=128"},
}


# ---------------------------------------------------------------------------
# Exact Parameter Breakdown from Real `DeepThinNMT`
# ---------------------------------------------------------------------------

def _module_unique_params(mod: nn.Module) -> int:
    return sum({id(p): p.numel() for p in mod.parameters()}.values())


def analyze_model_params(
    DeepThinNMT,
    NMTConfig,
    count_unique_parameters,
    decoder_type: str,
    vocab_size: int = 16384,
    d_model: int = 256,
    n_heads: int = 8,
    d_ff: int = 512,
    enc_layers: int = 10,
    dec_layers: int = 1,
    ctc_upsample: int = 2,
    ctc_refine_layers: int = 1,
    shortlist_k: int = 512,
) -> Dict[str, float]:
    cfg = NMTConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        decoder_type=decoder_type,
        ctc_upsample=ctc_upsample,
        ctc_refine_layers=ctc_refine_layers,
        dropout=0.0,
    )
    model = DeepThinNMT(cfg)
    assert model.lm_head.weight is model.embed.weight, "Expected tied embed/lm_head weights"

    total_params = count_unique_parameters(model)
    embed_params = _module_unique_params(model.embed)
    enc_params = (
        _module_unique_params(model.encoder_layers)
        + _module_unique_params(model.enc_norm)
        + (_module_unique_params(model.encoder_norms) if model.encoder_norms is not None else 0)
    )

    if decoder_type == "ssru":
        dec_params = _module_unique_params(model.decoder_layers) + _module_unique_params(model.dec_norm)
    elif decoder_type == "ctc_refine":
        dec_params = (
            _module_unique_params(model.ctc_upsample_proj)
            + _module_unique_params(model.ctc_layers)
            + _module_unique_params(model.dec_norm)
            + _module_unique_params(model.refine_fuse)
            + _module_unique_params(model.refine_layers)
            + _module_unique_params(model.refine_norm)
        )
    else:
        dec_params = (
            _module_unique_params(model.ctc_upsample_proj)
            + _module_unique_params(model.ctc_layers)
            + _module_unique_params(model.dec_norm)
        )

    if model.logit_scale is not None:
        dec_params += model.logit_scale.numel()
    assert embed_params + enc_params + dec_params == total_params, (
        f"Param sum mismatch: {embed_params} + {enc_params} + {dec_params} != {total_params}"
    )

    shortlist_params = shortlist_k * d_model
    # W4A8 working set: 0.5 B/param packed weights + group-64 FP16 scales (~0.03125 B/param)
    # Keep RMSNorm/biases small; using 0.53125 B/param effective for W4 with g=64 FP16 scales
    w4_raw_mb = lambda n: n * 0.5 / (1024 ** 2)
    w4_g64_mb = lambda n: n * (0.5 + 2.0 / 64.0) / (1024 ** 2)
    int8_mb = lambda n: n * 1.0 / (1024 ** 2)
    fp16_mb = lambda n: n * 2.0 / (1024 ** 2)

    return {
        "decoder_type": decoder_type,
        "total_params": total_params,
        "embed_params": embed_params,
        "shortlist_params": shortlist_params,
        "enc_params": enc_params,
        "dec_params": dec_params,
        "non_embed_params": enc_params + dec_params,
        "hot_params_sl": enc_params + dec_params + shortlist_params,
        "total_fp16_mb": fp16_mb(total_params),
        "total_int8_mb": int8_mb(total_params),
        "total_w4_raw_mb": w4_raw_mb(total_params),
        "total_w4_g64_mb": w4_g64_mb(total_params),
        "embed_fp16_mb": fp16_mb(embed_params),
        "embed_int8_mb": int8_mb(embed_params),
        "embed_w4_raw_mb": w4_raw_mb(embed_params),
        "shortlist_fp16_mb": fp16_mb(shortlist_params),
        "shortlist_int8_mb": int8_mb(shortlist_params),
        "shortlist_w4_raw_mb": w4_raw_mb(shortlist_params),
        "enc_fp16_mb": fp16_mb(enc_params),
        "enc_int8_mb": int8_mb(enc_params),
        "enc_w4_raw_mb": w4_raw_mb(enc_params),
        "dec_fp16_mb": fp16_mb(dec_params),
        "dec_int8_mb": int8_mb(dec_params),
        "dec_w4_raw_mb": w4_raw_mb(dec_params),
        "hot_sl_fp16_mb": fp16_mb(enc_params + dec_params + shortlist_params),
        "hot_sl_int8_mb": int8_mb(enc_params + dec_params + shortlist_params),
        "hot_sl_w4_raw_mb": w4_raw_mb(enc_params + dec_params + shortlist_params),
    }


# ---------------------------------------------------------------------------
# Exact FLOPs (2 * MACs) & Minimum Memory Traffic Analysis
# ---------------------------------------------------------------------------

def _enc_layer_flops(b: int, t: int, d: int, d_ff: int) -> int:
    # Self-attn projections (Q, K, V, O): 4 * B * T * d * d MACs -> *2 FLOPs
    attn_proj = 2 * 4 * b * t * d * d
    # SDPA: Q@K^T (B * H * T * T * Dh) + P@V (B * H * T * T * Dh) = 2 * B * T * T * d MACs -> *2 FLOPs
    attn_sdpa = 2 * 2 * b * t * t * d
    # SwiGLU FFN: w_gate_up (d -> 2*d_ff) + w_down (d_ff -> d) = 3 * B * T * d * d_ff MACs -> *2 FLOPs
    ffn = 2 * 3 * b * t * d * d_ff
    return attn_proj + attn_sdpa + ffn


def analyze_compute_and_traffic(
    params_info: Dict[str, float],
    decoder_type: str,
    batch_size: int = 1,
    src_len: int = 24,
    tgt_len: int = 24,
    d_model: int = 256,
    d_ff: int = 512,
    enc_layers: int = 10,
    dec_layers: int = 1,
    ctc_upsample: int = 2,
    ctc_refine_layers: int = 1,
    shortlist_k: int = 512,
    bytes_per_param: float = 2.0,
) -> Dict[str, float]:
    b = batch_size
    s = src_len
    t = tgt_len
    d = d_model

    # Encoder FLOPs (total for batch)
    enc_flops = enc_layers * _enc_layer_flops(b, s, d, d_ff)

    if decoder_type == "ssru":
        # Cached Encoder K/V projection once: 2 * B * S * d * d MACs
        kv_proj_flops = dec_layers * (2 * 2 * b * s * d * d)
        # Per-token decode step (repeated `t` times):
        # - SSRU proj: d -> 2*d
        # - Cross-attn Q proj (d->d), SDPA (Q@K^T + P@V over S), O proj (d->d)
        # - SwiGLU FFN: 3 * d * d_ff
        # - Shortlist LM head: d -> shortlist_k
        step_ssru = 2 * b * d * (2 * d)
        step_xattn_proj = 2 * 2 * b * d * d  # Q + O
        step_xattn_sdpa = 2 * 2 * b * s * d
        step_ffn = 2 * 3 * b * d * d_ff
        step_lm_head = 2 * b * d * shortlist_k
        dec_flops = kv_proj_flops + t * (dec_layers * (step_ssru + step_xattn_proj + step_xattn_sdpa + step_ffn) + step_lm_head)
        # Kernel launch count estimate (eager PyTorch, non-fused):
        # Encoder ~11 kernels/layer + embed + norm ≈ 115
        # Decode step ~22 kernels/step (embed, norm1, ssru proj/chunk/sigmoid/update, norm2, q_proj, sdpa, o_proj,
        #   norm3, gate_up/chunk/silu/mul/down, dec_norm, sl linear, argmax, res adds, copy)
        eager_kernels_enc = enc_layers * 11 + 5
        eager_kernels_dec = dec_layers * 3 + t * 22
        # For SSRU weights traffic with ideal L2 reuse:
        #   DRAM cold read (if misses L2): entire hot working set read once per step if evicted!
        #   Even in L2-resident mode, decoder weights are read `t` times from L2 if not kept in registers/SMEM.
        l2_weight_bytes = (
            params_info["enc_params"] * bytes_per_param
            + t * (params_info["dec_params"] + shortlist_k * d) * bytes_per_param
            + s * d * 2  # embed lookup (small)
        )
        # If weights do NOT fit in L2 (e.g., T4 4 MB), every decode step streams decoder + shortlist (and possibly enc)
        # from DRAM; total weight bytes streamed across DRAM for 1 batch =
        # enc weights (once) + dec+sl weights (t times if > L2 or thrashing, optimistic 1x if partial)
        dram_weight_bytes_thrash = (
            params_info["enc_params"] * bytes_per_param
            + t * (params_info["dec_params"] + shortlist_k * d) * bytes_per_param
        )
        dram_weight_bytes_once = params_info["hot_params_sl"] * bytes_per_param
        # Activation traffic (rough lower bound: KV cache + hidden states)
        act_bytes = b * (enc_layers * s * d * 2 + dec_layers * 2 * s * d * 2 + t * d * 4)
        # Note: in FP16/INT8 decode, KV cache is tiny: 1 layer * 2 * 24 * 256 * 2B = 24 KB/sent
        kv_cache_bytes_per_sent = dec_layers * 2 * s * d * 2
    else:
        # 2-Step CTC-Refine (ctc_upsample=2 -> T_up = 2 * S = 48)
        t_up = s * ctc_upsample
        up_proj_flops = 2 * b * s * d * (d * ctc_upsample)
        step1_layers_flops = dec_layers * _enc_layer_flops(b, t_up, d, d_ff)
        step1_lm_flops = 2 * b * t_up * d * shortlist_k
        refine_fuse_flops = 2 * b * t_up * (2 * d) * d
        step2_layers_flops = ctc_refine_layers * _enc_layer_flops(b, t_up, d, d_ff)
        step2_lm_flops = 2 * b * t_up * d * shortlist_k
        dec_flops = (
            up_proj_flops
            + step1_layers_flops
            + step1_lm_flops
            + refine_fuse_flops
            + step2_layers_flops
            + step2_lm_flops
        )
        # Parallel 2-step execution: far fewer launches than 24-step autoregressive!
        eager_kernels_enc = enc_layers * 11 + 5
        eager_kernels_dec = (dec_layers + ctc_refine_layers) * 11 + 22
        l2_weight_bytes = params_info["hot_params_sl"] * bytes_per_param
        dram_weight_bytes_thrash = params_info["hot_params_sl"] * bytes_per_param
        dram_weight_bytes_once = params_info["hot_params_sl"] * bytes_per_param
        act_bytes = b * ((enc_layers * s + (dec_layers + ctc_refine_layers) * t_up) * d * 2 + t_up * shortlist_k * 2)
        kv_cache_bytes_per_sent = 0

    total_flops = enc_flops + dec_flops
    total_bytes_once = dram_weight_bytes_once + act_bytes
    total_bytes_l2 = l2_weight_bytes + act_bytes
    total_bytes_thrash = dram_weight_bytes_thrash + act_bytes

    return {
        "batch_size": b,
        "enc_mflops_per_sent": enc_flops / b / 1e6,
        "dec_mflops_per_sent": dec_flops / b / 1e6,
        "total_mflops_per_sent": total_flops / b / 1e6,
        "total_gflops_batch": total_flops / 1e9,
        "ai_once_flops_per_byte": total_flops / max(1.0, total_bytes_once),
        "ai_l2_flops_per_byte": total_flops / max(1.0, total_bytes_l2),
        "bytes_once_mb": total_bytes_once / (1024 ** 2),
        "bytes_l2_mb": total_bytes_l2 / (1024 ** 2),
        "bytes_thrash_mb": total_bytes_thrash / (1024 ** 2),
        "kv_cache_kb_per_sent": kv_cache_bytes_per_sent / 1024.0,
        "eager_kernels": eager_kernels_enc + eager_kernels_dec,
        "eager_kernels_enc": eager_kernels_enc,
        "eager_kernels_dec": eager_kernels_dec,
    }


def model_gpu_latency(
    gpu: GPUSpec,
    params_info: Dict[str, float],
    traffic_info: Dict[str, float],
    tgt_len: int,
    precision: str = "fp16",
    use_cuda_graph: bool = False,
    kernel_launch_us: float = 6.5,
    graph_launch_us: float = 8.0,
) -> Dict[str, float]:
    """
    Roofline + launch overhead model for Pan on a given GPU tier.
    """
    b = int(traffic_info["batch_size"])
    if precision == "fp16":
        model_full_mb = params_info["total_fp16_mb"]
        hot_mb = params_info["hot_sl_fp16_mb"]
        peak_tflops = gpu.fp16_tflops
    elif precision == "int8":
        model_full_mb = params_info["total_int8_mb"]
        hot_mb = params_info["hot_sl_int8_mb"]
        peak_tflops = gpu.int8_tops
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    # L2 residency checks (using 80% of L2 as practical usable capacity after activations/metadata)
    usable_l2_mb = gpu.l2_mb * 0.80
    full_fits_l2 = model_full_mb <= gpu.l2_mb
    full_comfortably_fits_l2 = model_full_mb <= usable_l2_mb
    hot_fits_l2 = hot_mb <= usable_l2_mb

    # Effective compute time (ms)
    eff_tflops = peak_tflops * gpu.eff_compute_util
    t_compute_ms = (traffic_info["total_gflops_batch"] / eff_tflops) * 1.0  # GFLOP / TFLOP/s = ms

    # Effective memory time (ms)
    if hot_fits_l2:
        # Weights stay resident in L2; serve from L2 BW (plus minor cold fill amortized)
        eff_bw_gbs = gpu.l2_bw_gbs * gpu.eff_l2_util
        bytes_gb = traffic_info["bytes_l2_mb"] / 1024.0
        regime = "L2-resident"
    else:
        # Overflows L2 (e.g. T4 4 MB): must stream weights from DRAM
        eff_bw_gbs = gpu.dram_bw_gbs * gpu.eff_dram_util
        bytes_gb = traffic_info["bytes_thrash_mb"] / 1024.0
        regime = "DRAM-bound"

    t_mem_ms = (bytes_gb / eff_bw_gbs) * 1000.0
    t_roofline_ms = max(t_compute_ms, t_mem_ms)

    # Launch overhead (ms)
    if use_cuda_graph:
        t_launch_ms = graph_launch_us / 1000.0
    else:
        t_launch_ms = (traffic_info["eager_kernels"] * kernel_launch_us) / 1000.0

    # In eager mode on small batches, CPU launch serializes GPU kernels -> additive launch dominance
    # In graph mode, launch overhead is a single dispatch + small GPU-side inter-kernel gap (~0.5 us/kernel)
    if use_cuda_graph:
        gpu_graph_gap_ms = (traffic_info["eager_kernels"] * 0.5) / 1000.0
        total_batch_ms = t_roofline_ms + t_launch_ms + gpu_graph_gap_ms
    else:
        total_batch_ms = max(t_roofline_ms, t_launch_ms) + 0.15 * min(t_roofline_ms, t_launch_ms)

    ms_per_sent = total_batch_ms / b
    tok_per_sec = (b * tgt_len) / (total_batch_ms / 1000.0)

    bottleneck = "LAUNCH" if (not use_cuda_graph and t_launch_ms > t_roofline_ms) else (
        "COMPUTE" if t_compute_ms >= t_mem_ms else "MEMORY"
    )

    return {
        "batch_size": b,
        "full_fits_l2": full_fits_l2,
        "full_comfortably_fits_l2": full_comfortably_fits_l2,
        "hot_fits_l2": hot_fits_l2,
        "regime": regime,
        "bottleneck": bottleneck,
        "t_compute_ms": t_compute_ms,
        "t_mem_ms": t_mem_ms,
        "t_launch_ms": t_launch_ms,
        "batch_ms": total_batch_ms,
        "ms_per_sent": ms_per_sent,
        "tok_per_sec": tok_per_sec,
    }


def print_analytical_report(
    DeepThinNMT,
    NMTConfig,
    count_unique_parameters,
    batches: List[int],
    src_len: int = 24,
    tgt_len: int = 24,
    shortlist_k: int = 512,
    kernel_launch_us: float = 6.5,
    vocab_size: int = 16384,
    d_ff: int = 512,
) -> Dict[str, object]:
    print("=" * 100)
    print(f"PAN (`DeepThinNMT`, 10L+1L, d=256, h=8, d_ff={d_ff}, V={vocab_size}) — GPU L2 vs CPU L2/L3 ANALYSIS")
    print("=" * 100)

    ssru_p = analyze_model_params(
        DeepThinNMT, NMTConfig, count_unique_parameters, "ssru",
        vocab_size=vocab_size, d_ff=d_ff, shortlist_k=shortlist_k,
    )
    ctcr_p = analyze_model_params(
        DeepThinNMT, NMTConfig, count_unique_parameters, "ctc_refine",
        vocab_size=vocab_size, d_ff=d_ff, shortlist_k=shortlist_k,
    )

    print("\n[1] EXACT PARAMETER COUNTS & WORKING-SET FOOTPRINT (MiB = 1024^2 bytes)")
    hdr = f"{'Model':<14} {'Component':<22} {'Params':>12} {'FP16 (MB)':>10} {'INT8 (MB)':>10} {'W4 raw':>9} {'W4+g64':>9}"
    print(hdr)
    print("-" * len(hdr))
    for p in (ssru_p, ctcr_p):
        tag = "1L-SSRU" if p["decoder_type"] == "ssru" else "2S-CTC-Refine"
        rows = [
            ("Encoder (10L+norm)", p["enc_params"], p["enc_fp16_mb"], p["enc_int8_mb"], p["enc_w4_raw_mb"], p["enc_params"] * (0.5 + 2/64) / (1024**2)),
            ("Decoder", p["dec_params"], p["dec_fp16_mb"], p["dec_int8_mb"], p["dec_w4_raw_mb"], p["dec_params"] * (0.5 + 2/64) / (1024**2)),
            ("Embed/LMHead (tied)", p["embed_params"], p["embed_fp16_mb"], p["embed_int8_mb"], p["embed_w4_raw_mb"], p["embed_params"] * (0.5 + 2/64) / (1024**2)),
            (f"  └ k={shortlist_k} Shortlist", p["shortlist_params"], p["shortlist_fp16_mb"], p["shortlist_int8_mb"], p["shortlist_w4_raw_mb"], p["shortlist_params"] * (0.5 + 2/64) / (1024**2)),
            ("Hot Set (Enc+Dec+SL)", p["hot_params_sl"], p["hot_sl_fp16_mb"], p["hot_sl_int8_mb"], p["hot_sl_w4_raw_mb"], p["hot_params_sl"] * (0.5 + 2/64) / (1024**2)),
            ("FULL MODEL (unique)", p["total_params"], p["total_fp16_mb"], p["total_int8_mb"], p["total_w4_raw_mb"], p["total_w4_g64_mb"]),
        ]
        for label, n, f16, i8, w4r, w4g in rows:
            print(f"{tag:<14} {label:<22} {int(n):>12,} {f16:>10.2f} {i8:>10.2f} {w4r:>9.2f} {w4g:>9.2f}")
        print("-" * len(hdr))

    print(f"\n[2] EXACT FLOPs & MEMORY TRAFFIC (src_len={src_len}, tgt_len={tgt_len}, ctc_upsample=2, shortlist_k={shortlist_k})")
    hdr2 = (
        f"{'Model':<14} {'B':>3} {'Enc MFLOP':>10} {'Dec MFLOP':>10} {'Tot MFLOP':>10} "
        f"{'FP16 B(MB)':>11} {'AI (once)':>10} {'AI (L2)':>9} {'Kernels':>8} {'KV/s KB':>8}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for p in (ssru_p, ctcr_p):
        tag = "1L-SSRU" if p["decoder_type"] == "ssru" else "2S-CTC-Refine"
        for b in batches:
            t_fp16 = analyze_compute_and_traffic(
                p, p["decoder_type"], batch_size=b, src_len=src_len, tgt_len=tgt_len,
                d_ff=d_ff, shortlist_k=shortlist_k, bytes_per_param=2.0
            )
            print(
                f"{tag:<14} {b:>3} {t_fp16['enc_mflops_per_sent']:>10.2f} {t_fp16['dec_mflops_per_sent']:>10.2f} "
                f"{t_fp16['total_mflops_per_sent']:>10.2f} {t_fp16['bytes_once_mb']:>11.2f} "
                f"{t_fp16['ai_once_flops_per_byte']:>10.2f} {t_fp16['ai_l2_flops_per_byte']:>9.2f} "
                f"{t_fp16['eager_kernels']:>8} {t_fp16['kv_cache_kb_per_sent']:>8.1f}"
            )
        print("-" * len(hdr2))

    print("\n[3] GPU L2 RESIDENCY MATRIX (Full Unique Model vs GPU L2 Capacity)")
    hdr3 = f"{'GPU':<18} {'L2 (MB)':>8} {'DRAM (GB/s)':>12} {'FP16 TFLOPS':>12} {'SSRU FP16':>10} {'SSRU INT8':>10} {'CTCR FP16':>10} {'CTCR INT8':>10}"
    print(hdr3)
    print("-" * len(hdr3))
    for gpu in GPU_SPECS:
        s16 = "YES" if ssru_p["total_fp16_mb"] <= gpu.l2_mb else "NO (DRAM)"
        s8 = "YES" if ssru_p["total_int8_mb"] <= gpu.l2_mb else "NO (DRAM)"
        c16 = "YES" if ctcr_p["total_fp16_mb"] <= gpu.l2_mb else "NO (DRAM)"
        c8 = "YES" if ctcr_p["total_int8_mb"] <= gpu.l2_mb else "NO (DRAM)"
        print(
            f"{gpu.name:<18} {gpu.l2_mb:>8.1f} {gpu.dram_bw_gbs:>12.0f} {gpu.fp16_tflops:>12.0f} "
            f"{s16:>10} {s8:>10} {c16:>10} {c8:>10}"
        )

    print(f"\n[4] ROOFLINE + LAUNCH OVERHEAD MODEL — FP16 (kernel_launch={kernel_launch_us:.1f} us eager vs 1 graph launch)")
    print("    CPU Baseline (measured, README.md): 1L-SSRU = 13.98 ms (1,717 tok/s) | 1L-CTC = 8.01 ms (2,997 tok/s)")
    hdr4 = (
        f"{'Model':<14} {'GPU':<16} {'B':>3} {'Mode':<10} {'Regime':<11} {'Bottleneck':<10} "
        f"{'Comp ms':>8} {'Mem ms':>8} {'Lnch ms':>8} {'ms/sent':>9} {'tok/s':>12}"
    )
    print(hdr4)
    print("-" * len(hdr4))

    results_dump: Dict[str, object] = {"params": {"ssru": ssru_p, "ctc_refine": ctcr_p}, "models": {}}

    for p in (ssru_p, ctcr_p):
        tag = "1L-SSRU" if p["decoder_type"] == "ssru" else "2S-CTC-Refine"
        gpu_rows = []
        for gpu in GPU_SPECS:
            for b in batches:
                tf = analyze_compute_and_traffic(
                    p, p["decoder_type"], batch_size=b, src_len=src_len, tgt_len=tgt_len,
                    d_ff=d_ff, shortlist_k=shortlist_k, bytes_per_param=2.0
                )
                for use_graph in (False, True):
                    if b not in (1, 32, 64) and not use_graph:
                        # Show eager & graph for B=1,32,64 and graph for B=8 to keep output crisp
                        continue
                    r = model_gpu_latency(
                        gpu, p, tf, tgt_len=tgt_len, precision="fp16",
                        use_cuda_graph=use_graph, kernel_launch_us=kernel_launch_us
                    )
                    mode = "CUDAGraph" if use_graph else "Eager"
                    print(
                        f"{tag:<14} {gpu.name:<16} {b:>3} {mode:<10} {r['regime']:<11} {r['bottleneck']:<10} "
                        f"{r['t_compute_ms']:>8.3f} {r['t_mem_ms']:>8.3f} {r['t_launch_ms']:>8.3f} "
                        f"{r['ms_per_sent']:>9.3f} {r['tok_per_sec']:>12,.0f}"
                    )
                    gpu_rows.append({"gpu": gpu.name, "mode": mode, **r})
            print("-" * len(hdr4))
        results_dump["models"][p["decoder_type"]] = gpu_rows

    print("\n[5] LAUNCH OVERHEAD SENSITIVITY — 1L-SSRU Batch=1 Eager (5.0 - 8.0 us/kernel, ~643 kernels/sent)")
    tf_b1 = analyze_compute_and_traffic(
        ssru_p, "ssru", batch_size=1, src_len=src_len, tgt_len=tgt_len,
        d_ff=d_ff, shortlist_k=shortlist_k, bytes_per_param=2.0
    )
    for k_us in (5.0, 6.5, 8.0):
        t_ms = tf_b1["eager_kernels"] * k_us / 1000.0
        print(f"  {k_us:.1f} us/kernel × {tf_b1['eager_kernels']} kernels = {t_ms:.2f} ms/sent ({tgt_len/(t_ms/1000.0):,.0f} tok/s launch ceiling)")

    return results_dump


# ---------------------------------------------------------------------------
# Live CUDA Benchmark (`Eager FP16/BF16` + `torch.cuda.CUDAGraph`)
# ---------------------------------------------------------------------------

def _time_cuda_callable(fn, warmup: int, iters: int) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    times_ms: List[float] = []
    for _ in range(iters):
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(start_ev.elapsed_time(end_ev))
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    mean_ms = sum(times_ms) / len(times_ms)
    return median_ms, mean_ms


def _make_ssru_step_fn(model, dec_layers, src_ids, tgt_len, sl_ids):
    """Fixed-shape decode loop suitable for both Eager and CUDAGraph capture."""
    b = src_ids.size(0)
    _, sl_w = model._prepare_shortlist(sl_ids)

    def run():
        enc_out = model.encode(src_ids, src_mask=None)
        cached_kvs = [layer.cross_attn.project_kv(enc_out) for layer in dec_layers]
        states = [None] * len(dec_layers)
        cur = torch.full((b, 1), model.cfg.bos_id, device=src_ids.device, dtype=torch.long)
        last_tok = cur[:, 0]
        for _ in range(tgt_len):
            x = model.embed(cur)
            for i, layer in enumerate(dec_layers):
                x, states[i] = layer(x, enc_out, src_mask=None, ssru_state=states[i], cached_kv=cached_kvs[i])
            h = model.dec_norm(x)[:, 0]
            logits = F.linear(h, sl_w)
            idx = logits.argmax(dim=-1)
            last_tok = sl_ids.index_select(0, idx)
            cur = last_tok.unsqueeze(1)
        return last_tok

    return run


def _make_ctc_refine_fn(model, src_ids, sl_ids):
    """Fixed-shape 2-step parallel CTC-Refine forward suitable for Eager & CUDAGraph."""
    feedback = model.embed(sl_ids)
    _, sl_w = model._prepare_shortlist(sl_ids)

    def run():
        enc_out = model.encode(src_ids, src_mask=None)
        h1, _ = model._ctc_step1_hidden(enc_out, src_mask=None)
        logits1 = F.linear(h1, sl_w)
        draft_emb = model._ctc_refine_feedback_emb(logits1, shortlist_w=feedback)
        h2 = model.refine_fuse(torch.cat([h1, draft_emb], dim=-1))
        rope = model._get_rope(h2.size(1), h2.device)
        for layer in model.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        h2_norm = model.refine_norm(h2)
        logits2 = F.linear(h2_norm, sl_w)
        return logits2.argmax(dim=-1)

    return run


def run_cuda_benchmarks(
    DeepThinNMT,
    NMTConfig,
    batches: List[int],
    dtype_str: str = "fp16",
    src_len: int = 24,
    tgt_len: int = 24,
    shortlist_k: int = 512,
    warmup: int = 20,
    iters: int = 100,
    vocab_size: int = 16384,
    d_ff: int = 512,
) -> None:
    if not torch.cuda.is_available():
        print("\n[!] CUDA is not available on this host. Skipping live GPU benchmark.")
        return

    props = torch.cuda.get_device_properties(0)
    dtype = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    device = torch.device("cuda:0")
    print("\n" + "=" * 100)
    print(f"LIVE CUDA BENCHMARK — {props.name} (SM {props.major}.{props.minor}, {props.total_memory / (1024**3):.1f} GB, dtype={dtype_str})")
    print(f"PyTorch {torch.__version__} | src_len={src_len}, tgt_len={tgt_len}, shortlist_k={shortlist_k}, warmup={warmup}, iters={iters}")
    print("=" * 100)

    hdr = f"{'Model':<14} {'B':>3} {'Mode':<11} {'med batch ms':>13} {'mean batch ms':>14} {'ms/sent':>9} {'tok/s':>12}"
    print(hdr)
    print("-" * len(hdr))

    sl_ids = torch.arange(shortlist_k, device=device, dtype=torch.long)

    for decoder_type in ("ssru", "ctc_refine"):
        cfg = NMTConfig(
            vocab_size=vocab_size,
            d_model=256,
            n_heads=8,
            d_ff=d_ff,
            enc_layers=10,
            dec_layers=1,
            decoder_type=decoder_type,
            ctc_upsample=2,
            ctc_refine_layers=1,
            dropout=0.0,
        )
        model = DeepThinNMT(cfg).to(device=device, dtype=dtype).eval()
        tag = "1L-SSRU" if decoder_type == "ssru" else "2S-CTC-Refine"

        for b in batches:
            src_ids = torch.randint(4, vocab_size, (b, src_len), device=device, dtype=torch.long)
            if decoder_type == "ssru":
                run_fn = _make_ssru_step_fn(model, model.decoder_layers, src_ids, tgt_len, sl_ids)
            else:
                run_fn = _make_ctc_refine_fn(model, src_ids, sl_ids)

            with torch.inference_mode():
                # 1. Eager benchmark
                med_ms, mean_ms = _time_cuda_callable(run_fn, warmup=warmup, iters=iters)
                print(
                    f"{tag:<14} {b:>3} {'Eager':<11} {med_ms:>13.3f} {mean_ms:>14.3f} "
                    f"{med_ms / b:>9.3f} {(b * tgt_len) / (med_ms / 1000.0):>12,.0f}"
                )

                # 2. CUDA Graph benchmark
                try:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            _ = run_fn()
                    torch.cuda.current_stream().wait_stream(s)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _out = run_fn()

                    med_g, mean_g = _time_cuda_callable(lambda: g.replay(), warmup=warmup, iters=iters)
                    print(
                        f"{tag:<14} {b:>3} {'CUDAGraph':<11} {med_g:>13.3f} {mean_g:>14.3f} "
                        f"{med_g / b:>9.3f} {(b * tgt_len) / (med_g / 1000.0):>12,.0f}"
                    )
                except Exception as exc:
                    print(f"{tag:<14} {b:>3} {'CUDAGraph':<11} FAILED: {exc}")

        del model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pan GPU L2 Cache vs CPU L2/L3 Analysis & Benchmark")
    parser.add_argument("--analyze_only", action="store_true", help="Run exact analytical verification only (CPU-safe)")
    parser.add_argument("--repo_dir", type=str, default=None, help="Path to pan_repo containing model.py")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"], help="CUDA benchmark dtype")
    parser.add_argument("--batches", type=str, default="1,8,32,64", help="Comma-separated batch sizes")
    parser.add_argument("--src_len", type=int, default=24)
    parser.add_argument("--tgt_len", type=int, default=24)
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--shortlist_k", type=int, default=512)
    parser.add_argument("--kernel_launch_us", type=float, default=6.5, help="Assumed eager CUDA kernel launch overhead (us)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--save_json", type=str, default=None, help="Optional JSON output path for analytical results")
    args = parser.parse_args()

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    DeepThinNMT, NMTConfig, count_unique_parameters = _import_pan_model(args.repo_dir)

    report = print_analytical_report(
        DeepThinNMT,
        NMTConfig,
        count_unique_parameters,
        batches=batches,
        src_len=args.src_len,
        tgt_len=args.tgt_len,
        shortlist_k=args.shortlist_k,
        kernel_launch_us=args.kernel_launch_us,
        vocab_size=args.vocab_size,
        d_ff=args.d_ff,
    )

    if args.save_json:
        Path(args.save_json).write_text(json.dumps(report, indent=2))
        print(f"\nSaved analytical report to {args.save_json}")

    if not args.analyze_only:
        run_cuda_benchmarks(
            DeepThinNMT,
            NMTConfig,
            batches=batches,
            dtype_str=args.dtype,
            src_len=args.src_len,
            tgt_len=args.tgt_len,
            shortlist_k=args.shortlist_k,
            warmup=args.warmup,
            iters=args.iters,
            vocab_size=args.vocab_size,
            d_ff=args.d_ff,
        )


if __name__ == "__main__":
    main()
