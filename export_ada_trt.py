#!/usr/bin/env python3
"""
Pan DeepThinNMT — NVIDIA Ada Lovelace (RTX 4070M / 4060 Ti / 4060)
Static W8A8/FP8 TensorRT Exporter, 32 MiB L2 Residency & Persistence Pinning Audit.

Why Ada AD106 (RTX 4070M / RTX 4060 Ti) is ideal for Pan 10L+1L SSRU (~11.19 MiB W8A8):
  - 32 MiB shared L2 cache (1.78x Intel Arc B580's 18 MiB L2)
  - Full W8A8 weights occupy only 34.96% (unshared) or 25.03% (2x shared) of L2
  - Leaves 20.8-24.0 MiB of L2 for activations + K/V cache -> 64x64, 32x128, 16x256
    static buckets ALL fit 100% inside L2, bypassing the 128-bit 256 GB/s GDDR6 bus
  - Supports hardware L2 Persistence Pinning (cudaAccessPolicyWindow) + CUDA Graph replay

Reuses static W8A8 calibration & model loading from `export_b580.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

# Ensure sibling imports from pan_repo work regardless of cwd
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from export_b580 import (
    _resolve_repo_imports,
    build_calibration_batches,
    calibrate_and_quantize_static_w8a8,
    load_or_build_model,
    parse_buckets,
    run_b580_l2_audit,
    try_export_onnx,
)


@dataclass(frozen=True)
class AdaGPUProfile:
    key: str
    name: str
    die: str
    l2_mib: float
    # Ada hardware cap for cudaLimitPersistingL2CacheSize is typically ~75% of L2
    max_persist_l2_mib: float
    int8_tops_sparse: float
    int8_tops_dense: float
    vram_gb: int
    vram_bw_gbs: float
    tgp_w: str
    recommended_power_limit_w: int


ADA_PROFILES: Dict[str, AdaGPUProfile] = {
    "4070m": AdaGPUProfile(
        key="4070m",
        name="NVIDIA GeForce RTX 4070 Laptop GPU (4070M / AD106)",
        die="AD106",
        l2_mib=32.0,
        max_persist_l2_mib=24.0,
        int8_tops_sparse=321.0,
        int8_tops_dense=160.5,
        vram_gb=8,
        vram_bw_gbs=256.0,
        tgp_w="35-115W",
        recommended_power_limit_w=85,
    ),
    "4060ti": AdaGPUProfile(
        key="4060ti",
        name="NVIDIA GeForce RTX 4060 Ti 8GB (Desktop AD106)",
        die="AD106",
        l2_mib=32.0,
        max_persist_l2_mib=24.0,
        int8_tops_sparse=353.0,
        int8_tops_dense=176.5,
        vram_gb=8,
        vram_bw_gbs=288.0,
        tgp_w="160W",
        recommended_power_limit_w=120,
    ),
    "4060": AdaGPUProfile(
        key="4060",
        name="NVIDIA GeForce RTX 4060 8GB (AD107)",
        die="AD107",
        l2_mib=24.0,
        max_persist_l2_mib=18.0,
        int8_tops_sparse=242.0,
        int8_tops_dense=121.0,
        vram_gb=8,
        vram_bw_gbs=272.0,
        tgp_w="115W",
        recommended_power_limit_w=95,
    ),
    "4070": AdaGPUProfile(
        key="4070",
        name="NVIDIA GeForce RTX 4070 12GB (Desktop AD104)",
        die="AD104",
        l2_mib=36.0,
        max_persist_l2_mib=27.0,
        int8_tops_sparse=466.0,
        int8_tops_dense=233.0,
        vram_gb=12,
        vram_bw_gbs=504.0,
        tgp_w="200W",
        recommended_power_limit_w=150,
    ),
    "4080": AdaGPUProfile(
        key="4080",
        name="NVIDIA GeForce RTX 4080 16GB (Desktop AD103)",
        die="AD103",
        l2_mib=64.0,
        max_persist_l2_mib=48.0,
        int8_tops_sparse=780.0,
        int8_tops_dense=390.0,
        vram_gb=16,
        vram_bw_gbs=716.8,
        tgp_w="320W",
        recommended_power_limit_w=220,
    ),
    "4080s": AdaGPUProfile(
        key="4080s",
        name="NVIDIA GeForce RTX 4080 SUPER 16GB (Desktop AD103)",
        die="AD103",
        l2_mib=64.0,
        max_persist_l2_mib=48.0,
        int8_tops_sparse=836.0,
        int8_tops_dense=418.0,
        vram_gb=16,
        vram_bw_gbs=736.3,
        tgp_w="320W",
        recommended_power_limit_w=220,
    ),
}

DEFAULT_ADA_BUCKETS = "8x64,16x64,32x64,64x64,32x128,16x256,64x128"


def run_ada_l2_audit(
    model: torch.nn.Module,
    cfg: Any,
    profile: AdaGPUProfile,
    buckets: List[Tuple[int, int]],
    pan_model: Any,
) -> Dict[str, Any]:
    """Compute Ada L2 residency, bucket fit table, and cudaAccessPolicyWindow pin config."""
    base_audit = run_b580_l2_audit(model, cfg, buckets, pan_model)
    weights_mib = float(base_audit["weights_breakdown_mib"]["total_model_weight_mib"])
    weights_bytes = int(math.ceil(weights_mib * 1024 * 1024))
    # Align persistent L2 reservation up to 1 MiB boundary, capped at hardware max_persist_l2_mib
    pin_mib = min(profile.max_persist_l2_mib, float(math.ceil(weights_mib)))
    pin_bytes = int(pin_mib * 1024 * 1024)
    pin_fits = weights_mib <= profile.max_persist_l2_mib

    weight_l2_pct = round(weights_mib / profile.l2_mib * 100.0, 2)
    l2_headroom_mib = round(profile.l2_mib - weights_mib, 3)

    ada_buckets: List[Dict[str, Any]] = []
    fit_count = 0
    for b_entry in base_audit["buckets"]:
        total_mib = float(b_entry["total_l2_mib"])
        act_kv_mib = float(b_entry["total_act_kv_mib"])
        fits = total_mib <= profile.l2_mib
        if fits:
            fit_count += 1
        ada_buckets.append(
            {
                "bucket": b_entry["bucket"],
                "batch_size": b_entry["batch"],
                "seq_len": b_entry["seq_len"],
                "weights_mib": round(weights_mib, 3),
                "activation_and_kv_mib": round(act_kv_mib, 3),
                "total_working_set_mib": round(total_mib, 3),
                "l2_occupancy_pct": round(total_mib / profile.l2_mib * 100.0, 2),
                "l2_headroom_mib": round(profile.l2_mib - total_mib, 3),
                "status": "FIT" if fits else "SPILL",
            }
        )

    return {
        "gpu_profile": {
            "key": profile.key,
            "name": profile.name,
            "die": profile.die,
            "l2_cache_mib": profile.l2_mib,
            "max_persist_l2_mib": profile.max_persist_l2_mib,
            "int8_tops_sparse": profile.int8_tops_sparse,
            "int8_tops_dense": profile.int8_tops_dense,
            "vram_gb": profile.vram_gb,
            "vram_bw_gbs": profile.vram_bw_gbs,
            "tgp_w": profile.tgp_w,
            "recommended_power_limit_w": profile.recommended_power_limit_w,
        },
        "verdict": "PASS" if (pin_fits and fit_count > 0) else "FAIL",
        "weights_breakdown_mib": {
            **base_audit["weights_breakdown_mib"],
            "total_static_w8a8_mib": round(weights_mib, 3),
        },
        "weight_l2_occupancy_pct": weight_l2_pct,
        "l2_headroom_mib": l2_headroom_mib,
        "l2_persistence_pinning": {
            "eligible": pin_fits,
            "cudaLimitPersistingL2CacheSize_bytes": pin_bytes,
            "cudaLimitPersistingL2CacheSize_mib": pin_mib,
            "window_num_bytes": weights_bytes,
            "hit_ratio": 1.0,
            "hit_prop": "cudaAccessPropertyPersisting",
            "miss_prop": "cudaAccessPropertyStreaming",
            "note": (
                "Pin TensorRT device weight buffer in Ada L2 persistent window and stream "
                "transient activations/KV through the remaining L2 headroom."
            ),
        },
        "buckets_fit_count": fit_count,
        "buckets_total": len(ada_buckets),
        "static_shape_buckets": ada_buckets,
    }


def write_trt_build_script(
    output_dir: Path,
    profile: AdaGPUProfile,
    buckets: List[Tuple[int, int]],
    precision: str,
) -> Path:
    """Emit ready-to-run TensorRT 10+ trtexec build script for static Ada buckets."""
    prec_flag = "--fp8" if precision == "fp8" else "--int8"
    enc_shapes = []
    dec_shapes = []
    for b, s in buckets:
        enc_shapes.append(f"{b}x{s}")
        dec_shapes.append(f"{b}x{s}")

    # Pick min/opt/max across configured buckets
    min_b = min(b for b, _ in buckets)
    max_b = max(b for b, _ in buckets)
    opt_b = sorted(b for b, _ in buckets)[len(buckets) // 2]
    min_s = min(s for _, s in buckets)
    max_s = max(s for _, s in buckets)
    opt_s = sorted(s for _, s in buckets)[len(buckets) // 2]

    script = f"""#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT TensorRT Engine Builder for {profile.name}
# Target: {profile.l2_mib:.0f} MiB L2 | Precision: {precision.upper()} | CUDA Graph Static Replay
# Recommended power cap for 24/7 L2-resident serving (optional):
#   sudo nvidia-smi -pl {profile.recommended_power_limit_w}

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
ENC_ONNX="${{SCRIPT_DIR}}/pan_encoder_static.onnx"
DEC_ONNX="${{SCRIPT_DIR}}/pan_decoder_step_static.onnx"

if ! command -v trtexec >/dev/null 2>&1; then
  echo "[ERROR] trtexec not found in PATH. Install TensorRT 10+ first." >&2
  exit 1
fi

echo "[1/2] Building Encoder TensorRT engine ({precision.upper()}, static buckets: {', '.join(enc_shapes)})..."
trtexec \\
  --onnx="${{ENC_ONNX}}" \\
  --saveEngine="${{SCRIPT_DIR}}/pan_encoder_{profile.key}_{precision}.engine" \\
  {prec_flag} \\
  --useCudaGraph \\
  --memPoolSize=workspace:1024MiB \\
  --minShapes=src_ids:{min_b}x{min_s} \\
  --optShapes=src_ids:{opt_b}x{opt_s} \\
  --maxShapes=src_ids:{max_b}x{max_s} \\
  --noDataTransfers \\
  --iterations=200

echo "[2/2] Building 1L-SSRU Decoder Step TensorRT engine ({precision.upper()})..."
trtexec \\
  --onnx="${{DEC_ONNX}}" \\
  --saveEngine="${{SCRIPT_DIR}}/pan_decoder_step_{profile.key}_{precision}.engine" \\
  {prec_flag} \\
  --useCudaGraph \\
  --memPoolSize=workspace:1024MiB \\
  --noDataTransfers \\
  --iterations=200

echo "[DONE] TensorRT engines saved to ${{SCRIPT_DIR}}"
"""
    p = output_dir / "build_trt_engine.sh"
    p.write_text(script, encoding="utf-8")
    os.chmod(p, 0o755)
    return p


def write_ada_runtime_snippet(
    output_dir: Path,
    profile: AdaGPUProfile,
    audit: Dict[str, Any],
    precision: str,
) -> Path:
    """Emit ready-to-run Python TensorRT + CUDA L2 Persistence Pinning + CUDA Graph snippet."""
    pin_cfg = audit["l2_persistence_pinning"]
    pin_bytes = pin_cfg["cudaLimitPersistingL2CacheSize_bytes"]
    win_bytes = pin_cfg["window_num_bytes"]

    code = f'''#!/usr/bin/env python3
"""
Pan DeepThinNMT — Ada Lovelace ({profile.name})
TensorRT Runtime with Hardware L2 Persistence Pinning + CUDA Graph Static Replay.

Requirements on target NVIDIA Ada host:
  pip install tensorrt cuda-python torch
"""

from __future__ import annotations

import time
from pathlib import Path
import torch

try:
    from cuda import cudart
except ImportError:
    cudart = None

try:
    import tensorrt as trt
except ImportError:
    trt = None


L2_PERSIST_BYTES = {pin_bytes}   # {pin_cfg["cudaLimitPersistingL2CacheSize_mib"]:.1f} MiB reserved in {profile.l2_mib:.0f} MiB Ada L2
WEIGHT_WINDOW_BYTES = {win_bytes}  # ~{audit["weights_breakdown_mib"]["total_static_w8a8_mib"]:.3f} MiB static W8A8 weights


def configure_ada_l2_pinning(stream_ptr: int, weight_base_ptr: int | None = None) -> None:
    """Reserve Ada L2 persistent cache and pin static weight buffer via cudaAccessPolicyWindow."""
    if cudart is None:
        print("[WARN] cuda-python not installed; skipping explicit L2 persistence pinning.")
        return

    err, = cudart.cudaDeviceSetLimit(cudart.cudaLimit.cudaLimitPersistingL2CacheSize, L2_PERSIST_BYTES)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaDeviceSetLimit failed: {{err}}")

    if weight_base_ptr is not None:
        attr = cudart.cudaStreamAttrValue()
        attr.accessPolicyWindow.base_ptr = weight_base_ptr
        attr.accessPolicyWindow.num_bytes = min(WEIGHT_WINDOW_BYTES, L2_PERSIST_BYTES)
        attr.accessPolicyWindow.hitRatio = 1.0
        attr.accessPolicyWindow.hitProp = cudart.cudaAccessProperty.cudaAccessPropertyPersisting
        attr.accessPolicyWindow.missProp = cudart.cudaAccessProperty.cudaAccessPropertyStreaming
        err, = cudart.cudaStreamSetAttribute(
            stream_ptr,
            cudart.cudaStreamAttrID.cudaStreamAttributeAccessPolicyWindow,
            attr,
        )
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaStreamSetAttribute(AccessPolicyWindow) failed: {{err}}")
        print(
            f"[Ada L2 Pin] Pinned {{attr.accessPolicyWindow.num_bytes / (1024**2):.2f}} MiB "
            f"into {profile.l2_mib:.0f} MiB L2 (hitRatio=1.0, Persisting/Streaming)."
        )


def benchmark_trt_engine_with_cuda_graph(engine_path: Path, batch_size: int = 32, seq_len: int = 64) -> None:
    if trt is None:
        raise RuntimeError("Install TensorRT (`pip install tensorrt`) on the target Ada GPU host.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on this host.")

    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    context.set_input_shape("src_ids", (batch_size, seq_len))

    stream = torch.cuda.Stream()
    configure_ada_l2_pinning(stream.cuda_stream)

    src_ids = torch.randint(4, 16384, (batch_size, seq_len), dtype=torch.int64, device="cuda")
    out_shape = tuple(context.get_tensor_shape("enc_out"))
    enc_out = torch.empty(out_shape, dtype=torch.float32, device="cuda")

    context.set_tensor_address("src_ids", src_ids.data_ptr())
    context.set_tensor_address("enc_out", enc_out.data_ptr())

    # Warmup + capture static CUDA Graph to eliminate host launch latency on d=256 narrow kernels
    with torch.cuda.stream(stream):
        for _ in range(5):
            context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_s = (batch_size * seq_len) / (ms / 1000.0)
    print(f"[Ada TRT+CUDAGraph] bucket={{batch_size}}x{{seq_len}} | {{ms:.3f}} ms/iter | {{tok_s:,.0f}} enc tok/s")


if __name__ == "__main__":
    default_engine = Path(__file__).resolve().parent / "pan_encoder_{profile.key}_{precision}.engine"
    print(f"Target profile : {profile.name}")
    print(f"Expected engine: {{default_engine}}")
    if default_engine.exists():
        benchmark_trt_engine_with_cuda_graph(default_engine)
    else:
        print("Build engine first with ./build_trt_engine.sh on an Ada GPU host.")
'''
    p = output_dir / "run_ada_trt_pinned.py"
    p.write_text(code, encoding="utf-8")
    os.chmod(p, 0o755)
    return p


def print_ada_summary(audit: Dict[str, Any], fidelity: Dict[str, Any], precision: str) -> None:
    gp = audit["gpu_profile"]
    wb = audit["weights_breakdown_mib"]
    pin = audit["l2_persistence_pinning"]
    print("\n" + "=" * 76)
    print(f" Pan DeepThinNMT — Ada Lovelace TensorRT L2 Residency Audit [{audit['verdict']}]")
    print("=" * 76)
    print(f" Target GPU       : {gp['name']} ({gp['die']})")
    print(f" Hardware Specs   : L2={gp['l2_cache_mib']:.0f} MiB | INT8={gp['int8_tops_sparse']:.0f} TOPS (sparse) | VRAM={gp['vram_gb']} GB ({gp['vram_bw_gbs']:.0f} GB/s)")
    print(f" Target Precision : {precision.upper()} | Recommended Power Cap: {gp['recommended_power_limit_w']} W")
    print(f" Static W8A8 Wt   : {wb['total_static_w8a8_mib']:.3f} MiB ({audit['weight_l2_occupancy_pct']:.2f}% of {gp['l2_cache_mib']:.0f} MiB L2)")
    print(f" L2 Headroom      : {audit['l2_headroom_mib']:.3f} MiB for Activations + K/V Cache")
    print(f" L2 Persistence   : Pin {pin['cudaLimitPersistingL2CacheSize_mib']:.1f} MiB (hitRatio=1.0, Persisting/Streaming)")
    print(
        f" W8A8 Fidelity    : CosSim(flat/tok)={fidelity['cosine_sim_flat']:.6f}/{fidelity['cosine_sim_mean_token']:.6f} | "
        f"Top-1={fidelity['top1_agreement_pct']:.2f}% | MAE={fidelity['mae']:.6f}"
    )
    print("-" * 76)
    print(f" {'Bucket':<10} {'Weights':>9} {'Act+KV':>9} {'Total':>9} {'L2 %':>8} {'Headroom':>10} {'Status':>8}")
    for b in audit["static_shape_buckets"]:
        print(
            f" {b['bucket']:<10} {b['weights_mib']:>7.3f} M {b['activation_and_kv_mib']:>7.3f} M "
            f"{b['total_working_set_mib']:>7.3f} M {b['l2_occupancy_pct']:>7.2f}% "
            f"{b['l2_headroom_mib']:>8.3f} M {b['status']:>8}"
        )
    print("=" * 76)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pan DeepThinNMT NVIDIA Ada (4070M / 4060 Ti / 4060) TensorRT W8A8/FP8 & 32 MiB L2 Pinning Exporter"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=str, help="Path to train.py .pt checkpoint")
    src.add_argument("--dry_run", action="store_true", help="Instantiate production 10L+1L d=256 d_ff=512 vocab=16384 SSRU model")
    p.add_argument("--gpu_profile", choices=sorted(ADA_PROFILES.keys()), default="4070m", help="Target Ada GPU profile (default: 4070m)")
    p.add_argument("--precision", choices=["int8", "fp8"], default="int8", help="TensorRT target precision (default: int8)")
    p.add_argument("--use_ema", action="store_true", help="Apply EMA shadow weights from checkpoint when available")
    p.add_argument("--share_enc_layers", action="store_true", help="Enable 2x encoder layer weight sharing in --dry_run mode")
    p.add_argument("--output_dir", type=str, default="ada_trt_export", help="Output directory for manifest, scales, ONNX, TRT scripts")
    p.add_argument("--calib_batches", type=int, default=8, help="Number of calibration batches for static W8A8 observer")
    p.add_argument("--calib_tsv", type=str, default=None, help="Optional TSV parallel corpus for activation calibration")
    p.add_argument("--spm_model", type=str, default=None, help="Optional SentencePiece .model for --calib_tsv")
    p.add_argument("--calib_batch_size", type=int, default=4, help="Calibration batch size")
    p.add_argument("--calib_seq_len", type=int, default=64, help="Synthetic calibration sequence length")
    p.add_argument("--ema_decay", type=float, default=0.9, help="Observer EMA decay")
    p.add_argument("--buckets", type=str, default=DEFAULT_ADA_BUCKETS, help=f"Static shape buckets (default: {DEFAULT_ADA_BUCKETS})")
    p.add_argument("--skip_onnx", action="store_true", help="Skip ONNX export and run calibration + Ada L2 audit only")
    p.add_argument("--repo_dir", type=str, default=str(_THIS_DIR), help="Path to Pan repository")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    torch.manual_seed(args.seed)

    profile = ADA_PROFILES[args.gpu_profile]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets = parse_buckets(args.buckets)

    t0 = time.perf_counter()
    _repo_path, pan_model, pan_train = _resolve_repo_imports(args.repo_dir)
    model, cfg, meta = load_or_build_model(args, pan_model, pan_train)
    batches = build_calibration_batches(
        cfg=cfg,
        n_batches=args.calib_batches,
        batch_size=args.calib_batch_size,
        seq_len=args.calib_seq_len,
        calib_tsv=args.calib_tsv,
        spm_model=args.spm_model,
        pan_train=pan_train,
        seed=args.seed,
    )
    scales_payload, fidelity_report = calibrate_and_quantize_static_w8a8(model, batches, ema_decay=args.ema_decay)
    ada_audit = run_ada_l2_audit(model, cfg, profile, buckets, pan_model)

    onnx_status = try_export_onnx(model, cfg, out_dir, buckets[0], skip_onnx=args.skip_onnx)

    trt_script = write_trt_build_script(out_dir, profile, buckets, args.precision)
    runtime_py = write_ada_runtime_snippet(out_dir, profile, ada_audit, args.precision)

    scales_path = out_dir / "static_w8a8_scales.json"
    scales_path.write_text(json.dumps(scales_payload, indent=2), encoding="utf-8")

    manifest = {
        "target": "NVIDIA Ada Lovelace TensorRT W8A8/FP8 + L2 Persistence Pinning",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "model_meta": meta,
        "quant_fidelity": fidelity_report,
        "ada_l2_audit": ada_audit,
        "onnx_export": onnx_status,
        "artifacts": {
            "manifest": str(out_dir / "ada_trt_manifest.json"),
            "scales": str(scales_path),
            "build_script": str(trt_script),
            "runtime_snippet": str(runtime_py),
        },
    }
    manifest_path = out_dir / "ada_trt_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print_ada_summary(ada_audit, fidelity_report, args.precision)
    print(f"Manifest saved : {manifest_path}")
    print(f"TRT build sh   : {trt_script}")
    print(f"Runtime script : {runtime_py}")


if __name__ == "__main__":
    main()
