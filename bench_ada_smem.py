#!/usr/bin/env python3
"""
Pan DeepThinNMT — RTX 4080 / 4070M Ada Lovelace SMEM + L2 Pinning + CUDA Graph Benchmark.

Compares 1L-SSRU autoregressive decoding across:
  1. eager_fp16                 : Vanilla PyTorch SSRUDecoderLayer + full LM head
  2. cudagraph_fp16             : PyTorch + CUDA Graph (eliminates CPU launch overhead)
  3. cudagraph_l2pin_fp16       : PyTorch + CUDA Graph + Ada Hardware L2 Persistence Pinning
  4. triton_smem_fp16           : Triton SMEM-Fused RMSNorm+SSRU / Q_proj / SwiGLU + CUDA Graph + L2 Pin
  5. triton_smem_sl512_fp16     : Same + k=512 lexical shortlist LM head (256 KB FP16, L1/L2 resident)
  6. torch_compile_max (opt)    : torch.compile(mode="reduce-overhead") comparison

Also verifies numerical parity (max_abs_err, cos_sim, top1_match) against PyTorch reference,
and supports `--cpu_smoke` for zero-GPU CI verification.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from ada_ssru_smem import (
    HAS_TRITON,
    AdaCUDAGraphStepRunner,
    AdaL2Pinner,
    AdaSSRUFastDecoder,
)
from model import DeepThinNMT, NMTConfig, estimate_model_size


def load_model(checkpoint: Optional[str], use_ema: bool, share_enc_layers: bool) -> Tuple[DeepThinNMT, Dict[str, Any]]:
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = NMTConfig.from_dict(ckpt.get("config") or ckpt["cfg"])
        model = DeepThinNMT(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if use_ema:
            if not ckpt.get("ema_state_dict"):
                raise ValueError("--use_ema requires an EMA checkpoint")
            shadow = ckpt["ema_state_dict"]["shadow"]
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.copy_(shadow[name])
        meta = {"source": checkpoint, "use_ema": use_ema, "cfg": cfg.to_dict()}
    else:
        cfg = NMTConfig(
            vocab_size=16384,
            d_model=256,
            n_heads=8,
            d_ff=512,
            enc_layers=10,
            dec_layers=1,
            decoder_type="ssru",
            share_enc_layers=share_enc_layers,
        )
        model = DeepThinNMT(cfg)
        meta = {"source": "dry_run_random_init", "use_ema": False, "cfg": cfg.to_dict()}
    model.eval()
    return model, meta


@torch.inference_mode()
def check_numerical_parity(
    ref_model: DeepThinNMT,
    fast_dec: AdaSSRUFastDecoder,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    src_len: int = 64,
) -> Dict[str, float]:
    ref_model = ref_model.to(device=device, dtype=dtype).eval()
    src_ids = torch.randint(4, ref_model.cfg.vocab_size, (batch_size, src_len), device=device)
    enc_out = ref_model.encode(src_ids)
    cached_k, cached_v = ref_model.decoder_layers[0].cross_attn.project_kv(enc_out)

    cur_ids = torch.randint(4, ref_model.cfg.vocab_size, (batch_size,), device=device)
    init_state = torch.randn(batch_size, ref_model.cfg.d_model, device=device, dtype=dtype) * 0.1

    # Reference PyTorch step
    x_ref = ref_model.embed(cur_ids.unsqueeze(1))
    h_ref, state_ref = ref_model.decoder_layers[0](
        x_ref, enc_out, src_mask=None, ssru_state=init_state, cached_kv=(cached_k, cached_v)
    )
    logits_ref = ref_model.project_logits(ref_model.dec_norm(h_ref))[:, 0]

    # Fast Ada SMEM step
    logits_fast, state_fast = fast_dec.step_logits(cur_ids, init_state, cached_k, cached_v)

    state_err = float((state_ref.float() - state_fast.float()).abs().max().item())
    logits_err = float((logits_ref.float() - logits_fast.float()).abs().max().item())
    cos_sim = float(
        F.cosine_similarity(logits_ref.float().reshape(-1), logits_fast.float().reshape(-1), dim=0).item()
    )
    top1_match = float((logits_ref.argmax(dim=-1) == logits_fast.argmax(dim=-1)).float().mean().item())
    return {
        "state_max_abs_err": round(state_err, 6),
        "logits_max_abs_err": round(logits_err, 6),
        "logits_cos_sim": round(cos_sim, 6),
        "top1_match_rate": round(top1_match, 4),
    }


def _time_cuda(fn, warmup: int, iters: int) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    times_ms.sort()
    p50 = times_ms[len(times_ms) // 2]
    p99 = times_ms[min(len(times_ms) - 1, int(len(times_ms) * 0.99))]
    return p50, p99


@torch.inference_mode()
def run_gpu_benchmarks(
    model: DeepThinNMT,
    batches: List[int],
    src_len: int,
    decode_steps: int,
    shortlist_k: int,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    with_compile: bool,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    model = model.to(device=device, dtype=dtype).eval()
    fast_dec = AdaSSRUFastDecoder(model, dtype=dtype, use_triton=True).to(device)
    shortlist_w_t = fast_dec.shortlist_weights(torch.arange(shortlist_k, device=device)).t().contiguous()
    scales = model.output_scales(model.embed.weight)

    parity = check_numerical_parity(model, fast_dec, device=device, dtype=dtype)
    print(f"[Parity Check] {parity}")

    pinner = AdaL2Pinner()
    stream = torch.cuda.Stream(device=device)

    results: List[Dict[str, Any]] = []
    props = torch.cuda.get_device_properties(device)

    for B in batches:
        src_ids = torch.randint(4, model.cfg.vocab_size, (B, src_len), device=device)
        enc_out = model.encode(src_ids)
        cached_k, cached_v = model.decoder_layers[0].cross_attn.project_kv(enc_out)
        total_tokens = B * decode_steps

        # 1. Vanilla Eager PyTorch
        def run_eager() -> None:
            cur = torch.ones((B, 1), dtype=torch.long, device=device)
            st = torch.zeros((B, model.cfg.d_model), dtype=dtype, device=device)
            for _ in range(decode_steps):
                x = model.embed(cur)
                h, st = model.decoder_layers[0](x, enc_out, src_mask=None, ssru_state=st, cached_kv=(cached_k, cached_v))
                logits = model.project_logits(model.dec_norm(h), scales)[:, 0]
                cur = logits.argmax(dim=-1, keepdim=True)

        p50_eager, p99_eager = _time_cuda(run_eager, warmup, iters)

        # 2. PyTorch + CUDA Graph (no L2 pin)
        def pt_step(cur_1d, st, ck, cv):
            x = model.embed(cur_1d.unsqueeze(1))
            h, ns = model.decoder_layers[0](x, enc_out, src_mask=None, ssru_state=st, cached_kv=(ck, cv))
            nxt = model.project_logits(model.dec_norm(h), scales)[:, 0].argmax(dim=-1)
            return nxt, ns

        cg_pt = AdaCUDAGraphStepRunner(pt_step, B, model.cfg.d_model, cached_k, cached_v, dtype, device, stream)
        p50_cg, p99_cg = _time_cuda(lambda: cg_pt.run_steps(decode_steps), warmup, iters)

        # 3. Triton SMEM + CUDA Graph + Ada L2 Pinning (Full Vocab 16k)
        pin_status = pinner.pin_tensor(fast_dec.packed_decoder_weights, stream=stream)

        def triton_full_step(cur_1d, st, ck, cv):
            logits, ns = fast_dec.step_logits(cur_1d, st, ck, cv, shortlist_w_t=None)
            return logits.argmax(dim=-1), ns

        cg_triton_full = AdaCUDAGraphStepRunner(triton_full_step, B, model.cfg.d_model, cached_k, cached_v, dtype, device, stream)
        p50_tf, p99_tf = _time_cuda(lambda: cg_triton_full.run_steps(decode_steps), warmup, iters)

        # 4. Triton SMEM + CUDA Graph + Ada L2 Pinning + Shortlist k=512
        def triton_sl_step(cur_1d, st, ck, cv):
            logits, ns = fast_dec.step_logits(cur_1d, st, ck, cv, shortlist_w_t=shortlist_w_t)
            return logits.argmax(dim=-1), ns

        cg_triton_sl = AdaCUDAGraphStepRunner(triton_sl_step, B, model.cfg.d_model, cached_k, cached_v, dtype, device, stream)
        p50_tsl, p99_tsl = _time_cuda(lambda: cg_triton_sl.run_steps(decode_steps), warmup, iters)

        # Optional 5. torch.compile(mode="reduce-overhead")
        p50_comp = None
        if with_compile:
            compiled_step = torch.compile(pt_step, mode="reduce-overhead")
            def run_compiled():
                cur = torch.ones((B,), dtype=torch.long, device=device)
                st = torch.zeros((B, model.cfg.d_model), dtype=dtype, device=device)
                for _ in range(decode_steps):
                    cur, st = compiled_step(cur, st, cached_k, cached_v)
            p50_comp, _ = _time_cuda(run_compiled, max(3, warmup), iters)

        pinner.reset(stream=stream)

        row = {
            "batch": B,
            "src_len": src_len,
            "decode_steps": decode_steps,
            "tokens_per_run": total_tokens,
            "l2_pin_enabled": pin_status.enabled,
            "l2_pin_msg": pin_status.message,
            "eager_ms": round(p50_eager, 3),
            "eager_tok_s": round(total_tokens / (p50_eager / 1000.0), 1),
            "cudagraph_ms": round(p50_cg, 3),
            "cudagraph_tok_s": round(total_tokens / (p50_cg / 1000.0), 1),
            "triton_smem_full_ms": round(p50_tf, 3),
            "triton_smem_full_tok_s": round(total_tokens / (p50_tf / 1000.0), 1),
            "triton_smem_sl512_ms": round(p50_tsl, 3),
            "triton_smem_sl512_tok_s": round(total_tokens / (p50_tsl / 1000.0), 1),
            "speedup_triton_sl_vs_eager": round(p50_eager / max(p50_tsl, 1e-6), 2),
        }
        if p50_comp is not None:
            row["torch_compile_ms"] = round(p50_comp, 3)
            row["torch_compile_tok_s"] = round(total_tokens / (p50_comp / 1000.0), 1)
        results.append(row)

    return {
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "l2_cache_mib": round(getattr(props, "L2_cache_size", 0) / (1024**2), 2),
        "vram_gib": round(props.total_memory / (1024**3), 2),
        "triton_available": HAS_TRITON,
        "dtype": str(dtype),
        "packed_decoder_mib": round(fast_dec.packed_decoder_bytes() / (1024**2), 3),
        "parity": parity,
        "benchmarks": results,
    }


def print_table(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print(
        f"Pan 1L-SSRU Ada SMEM+L2 Benchmark | GPU: {report['gpu_name']} "
        f"({report['sm_count']} SMs, {report['l2_cache_mib']} MiB L2) | "
        f"Decoder Packed: {report['packed_decoder_mib']} MiB"
    )
    print("=" * 92)
    hdr = (
        f"{'Batch':>5} | {'Eager ms':>9} {'tok/s':>10} | "
        f"{'CGraph ms':>9} {'tok/s':>10} | "
        f"{'Triton16k':>9} {'tok/s':>10} | "
        f"{'Tri+SL512':>9} {'tok/s':>10} | {'Gain':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in report["benchmarks"]:
        print(
            f"{r['batch']:>5} | {r['eager_ms']:>9.2f} {r['eager_tok_s']:>10.0f} | "
            f"{r['cudagraph_ms']:>9.2f} {r['cudagraph_tok_s']:>10.0f} | "
            f"{r['triton_smem_full_ms']:>9.2f} {r['triton_smem_full_tok_s']:>10.0f} | "
            f"{r['triton_smem_sl512_ms']:>9.2f} {r['triton_smem_sl512_tok_s']:>10.0f} | "
            f"{r['speedup_triton_sl_vs_eager']:>4.2f}x"
        )
    print("=" * 92)
    print("Nsight Compute L1/L2 hit-rate profiling command on AutoDL RTX 4080:")
    print(
        "  ncu --metrics l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,"
        "dram__bytes.sum --kernel-name-base demangled "
        "python3 bench_ada_smem.py --batches 64 --decode_steps 16 --iters 2 --warmup 1"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Pan 1L-SSRU Ada SMEM/L2/CUDA-Graph Benchmark")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to train.py .pt checkpoint")
    p.add_argument("--use_ema", action="store_true", help="Use EMA weights from checkpoint")
    p.add_argument("--share_enc_layers", action="store_true", help="2x shared encoder (for dry_run)")
    p.add_argument("--batches", type=str, default="1,8,16,32,64,128", help="Comma-separated batch sizes")
    p.add_argument("--src_len", type=int, default=64)
    p.add_argument("--decode_steps", type=int, default=48)
    p.add_argument("--shortlist_k", type=int, default=512)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--with_compile", action="store_true", help="Also benchmark torch.compile")
    p.add_argument("--cpu_smoke", action="store_true", help="Run numerical parity & shape verification on CPU")
    p.add_argument("--output_json", type=str, default=None, help="Optional path to save JSON report")
    args = p.parse_args()

    torch.manual_seed(42)
    model, meta = load_model(args.checkpoint, args.use_ema, args.share_enc_layers)

    if args.cpu_smoke or not torch.cuda.is_available():
        device = torch.device("cpu")
        fast_dec = AdaSSRUFastDecoder(model, dtype=torch.float32, use_triton=False)
        parity = check_numerical_parity(model, fast_dec, device=device, dtype=torch.float32, batch_size=4, src_len=32)
        report = {
            "mode": "cpu_smoke",
            "host": platform.machine(),
            "model_size": estimate_model_size(model),
            "packed_decoder_mib_fp32": round(fast_dec.packed_decoder_bytes() / (1024**2), 3),
            "parity": parity,
            "meta": meta,
        }
        print(json.dumps(report, indent=2))
        assert parity["logits_cos_sim"] > 0.99999 and parity["top1_match_rate"] == 1.0, f"Parity failed: {parity}"
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("[PASS] CPU smoke parity verified (100% exact match).")
        return

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    report = run_gpu_benchmarks(
        model=model,
        batches=batches,
        src_len=args.src_len,
        decode_steps=args.decode_steps,
        shortlist_k=args.shortlist_k,
        dtype=dtype,
        warmup=args.warmup,
        iters=args.iters,
        with_compile=args.with_compile,
    )
    report["meta"] = meta
    print_table(report)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report saved to: {args.output_json}")


if __name__ == "__main__":
    main()
