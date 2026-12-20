#!/usr/bin/env python3
"""
Standalone CPU L2/L3 Cache-Aware Architecture Benchmark for Pan (`DeepThinNMT`).
Production config: 10L+1L, d_model=256, n_heads=8, d_ff=512, vocab_size=16384.

Does NOT modify `model.py` or any existing repo files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Suppress noisy PyTorch quantization deprecation warnings if any
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F

PAN_REPO_DIR = Path(
    "/working_dir/c_2d0cecc2fe0a6b2f/artifacts/file_generation/ttl=63d/intermediate/pan_repo"
)
if str(PAN_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(PAN_REPO_DIR))

from model import DeepThinNMT, NMTConfig, count_unique_parameters


# ---------------------------------------------------------------------------
# 1. Host CPU & Cache Topology Detection
# ---------------------------------------------------------------------------

def get_cpu_and_cache_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cpu_model": "unknown",
        "logical_cpus": os.cpu_count() or 1,
        "caches": [],
        "torch_version": torch.__version__,
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "quantized_engine": getattr(torch.backends.quantized, "engine", "unknown"),
    }
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            for line in cpuinfo_path.read_text().splitlines():
                if line.lower().startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass

    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    if cache_root.exists():
        for idx_dir in sorted(cache_root.glob("index*")):
            if not idx_dir.is_dir():
                continue
            entry = {"index": idx_dir.name}
            for fname in ("level", "type", "size"):
                fpath = idx_dir / fname
                try:
                    entry[fname] = fpath.read_text().strip() if fpath.exists() else "N/A"
                except OSError:
                    entry[fname] = "N/A"
            info["caches"].append(entry)
    return info


# ---------------------------------------------------------------------------
# 2. Parameter & Footprint Accounting
# ---------------------------------------------------------------------------

def unique_params_in_modules(modules: List[nn.Module]) -> int:
    seen: Dict[int, int] = {}
    for mod in modules:
        for p in mod.parameters():
            seen[id(p)] = p.numel()
    return sum(seen.values())


def serialized_state_dict_mb(module: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.tell() / (1024.0 ** 2)


def measure_variant_footprint(name: str, cfg: NMTConfig, k_shortlist: int = 512) -> Dict[str, Any]:
    model = DeepThinNMT(cfg).eval()
    total_params = count_unique_parameters(model)
    emb_params = unique_params_in_modules([model.embed])  # tied with lm_head
    enc_params = unique_params_in_modules(list(model.encoder_layers) + [model.enc_norm])

    dec_modules: List[nn.Module] = [model.dec_norm]
    if cfg.decoder_type == "ssru":
        dec_modules.extend(list(model.decoder_layers))
    elif cfg.decoder_type == "ctc":
        dec_modules.append(model.ctc_upsample_proj)
        dec_modules.extend(list(model.ctc_layers))
    elif cfg.decoder_type == "ctc_refine":
        dec_modules.append(model.ctc_upsample_proj)
        dec_modules.extend(list(model.ctc_layers))
        dec_modules.append(model.refine_fuse)
        dec_modules.extend(list(model.refine_layers))
        dec_modules.append(model.refine_norm)
    dec_params = unique_params_in_modules(dec_modules)

    # Dynamic INT8 model
    qmodel = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    q_state_mb = serialized_state_dict_mb(qmodel)
    # Check whether dynamic quantize duplicated tied lm_head weight
    lm_head_is_quantized = hasattr(qmodel.lm_head, "_packed_params")

    # Shortlist slice sizes: k * d_model
    sl_int8_kb = (k_shortlist * cfg.d_model * 1.0) / 1024.0
    sl_fp32_kb = (k_shortlist * cfg.d_model * 4.0) / 1024.0

    return {
        "name": name,
        "total_params": total_params,
        "total_int8_mb": total_params / (1024.0 ** 2),
        "embed_params": emb_params,
        "embed_int8_mb": emb_params / (1024.0 ** 2),
        "enc_params": enc_params,
        "enc_int8_mb": enc_params / (1024.0 ** 2),
        "dec_params": dec_params,
        "dec_int8_mb": dec_params / (1024.0 ** 2),
        "q_state_dict_mb": q_state_mb,
        "lm_head_quantized": lm_head_is_quantized,
        "shortlist_k": k_shortlist,
        "shortlist_int8_kb": sl_int8_kb,
        "shortlist_fp32_kb": sl_fp32_kb,
    }


# ---------------------------------------------------------------------------
# 3. Quantization & Timing Helpers
# ---------------------------------------------------------------------------

def build_quantized_model(cfg: NMTConfig) -> DeepThinNMT:
    torch.manual_seed(42)
    model = DeepThinNMT(cfg).eval()
    qmodel = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    qmodel.eval()
    return qmodel


def percentile_p50(samples: List[float]) -> float:
    return statistics.median(samples)


@torch.inference_mode()
def ssru_decode_fixed_len(
    model: DeepThinNMT,
    src_ids: torch.Tensor,
    tgt_len: int,
    shortlist_ids: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Fixed-length SSRU greedy decode (no early EOS exit) for exact timing at tgt_len."""
    b = src_ids.size(0)
    t0 = time.perf_counter()
    enc_out = model.encode(src_ids, src_mask=None)
    cached_kvs = [layer.cross_attn.project_kv(enc_out) for layer in model.decoder_layers]
    t_enc = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    states: List[Optional[torch.Tensor]] = [None] * len(model.decoder_layers)
    cur = torch.full((b, 1), model.cfg.bos_id, device=src_ids.device, dtype=torch.long)

    sl_ids, sl_w = model._prepare_shortlist(shortlist_ids, ensure_blank=False)

    for _ in range(tgt_len):
        x = model.embed(cur)
        for i, layer in enumerate(model.decoder_layers):
            x, states[i] = layer(
                x, enc_out, src_mask=None, ssru_state=states[i], cached_kv=cached_kvs[i]
            )
        h = model.dec_norm(x)[:, 0]  # [B, D]
        if sl_w is not None and sl_ids is not None:
            logits = F.linear(h, sl_w)
            next_id = sl_ids[logits.argmax(dim=-1)]
        else:
            logits = model.lm_head(h)
            next_id = logits.argmax(dim=-1)
        cur[:, 0] = next_id

    t_dec = (time.perf_counter() - t1) * 1000.0
    return t_enc, t_dec


@torch.inference_mode()
def ctc_refine_decode(
    model: DeepThinNMT,
    src_ids: torch.Tensor,
    shortlist_ids: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Single-pass 2-step CTC-Refine decode returning (enc_ms, dec_ms)."""
    t0 = time.perf_counter()
    enc_out = model.encode(src_ids, src_mask=None)
    t_enc = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sl_ids, sl_w = model._prepare_shortlist(shortlist_ids, ensure_blank=True)
    h1, _ = model._ctc_step1_hidden(enc_out, src_mask=None)
    if sl_w is not None and sl_ids is not None:
        logits1 = F.linear(h1, sl_w)
        draft_emb = model._ctc_refine_feedback_emb(logits1, shortlist_w=sl_w)
    else:
        logits1 = model.lm_head(h1)
        draft_emb = model._ctc_refine_feedback_emb(logits1)
    h2 = model.refine_fuse(torch.cat([h1, draft_emb], dim=-1))
    rope = model._get_rope(h2.size(1), h2.device)
    for layer in model.refine_layers:
        h2 = layer(h2, src_mask=None, rope=rope)
    h2_norm = model.refine_norm(h2)
    if sl_w is not None and sl_ids is not None:
        logits2 = F.linear(h2_norm, sl_w)
        _ = sl_ids[logits2.argmax(dim=-1)[0]]
    else:
        logits2 = model.lm_head(h2_norm)
        _ = logits2.argmax(dim=-1)[0]
    t_dec = (time.perf_counter() - t1) * 1000.0
    return t_enc, t_dec


def bench_latency(
    fn,
    batch: int,
    tgt_len: int,
    warmup: int = 8,
    iters: int = 40,
) -> Dict[str, float]:
    for _ in range(warmup):
        fn()

    enc_times: List[float] = []
    dec_times: List[float] = []
    tot_times: List[float] = []
    for _ in range(iters):
        e_ms, d_ms = fn()
        enc_times.append(e_ms)
        dec_times.append(d_ms)
        tot_times.append(e_ms + d_ms)

    p50_enc = percentile_p50(enc_times)
    p50_dec = percentile_p50(dec_times)
    p50_tot = percentile_p50(tot_times)
    mean_tot = statistics.mean(tot_times)
    ms_per_sent = p50_tot / batch
    total_tok_s = (batch * tgt_len) / (p50_tot / 1000.0)
    return {
        "batch": batch,
        "enc_p50_ms": p50_enc,
        "dec_p50_ms": p50_dec,
        "tot_p50_ms": p50_tot,
        "tot_mean_ms": mean_tot,
        "ms_per_sent": ms_per_sent,
        "tok_s": total_tok_s,
    }


@torch.inference_mode()
def bench_ssru_block_verify(
    model: DeepThinNMT,
    src_ids: torch.Tensor,
    shortlist_ids: torch.Tensor,
    block_sizes: List[int] = [1, 4, 8],
    warmup: int = 30,
    iters: int = 200,
) -> List[Dict[str, Any]]:
    """
    Microbenchmark 1L-SSRU GEMV (t=1) vs small-GEMM (t=4, t=8) parallel decode tokens/step
    with cached Encoder K/V and k=512 Shortlist (batch=1).
    """
    enc_out = model.encode(src_ids, src_mask=None)
    cached_kvs = [layer.cross_attn.project_kv(enc_out) for layer in model.decoder_layers]
    sl_ids, sl_w = model._prepare_shortlist(shortlist_ids, ensure_blank=False)
    states = [torch.zeros(1, model.cfg.d_model, dtype=enc_out.dtype) for _ in model.decoder_layers]

    results: List[Dict[str, Any]] = []
    t1_ms_step: Optional[float] = None

    for t in block_sizes:
        tok_in = torch.randint(4, model.cfg.vocab_size, (1, t), dtype=torch.long)

        def step_once() -> None:
            x = model.embed(tok_in)
            for i, layer in enumerate(model.decoder_layers):
                x, _ = layer(
                    x, enc_out, src_mask=None, ssru_state=states[i], cached_kv=cached_kvs[i]
                )
            h = model.dec_norm(x)  # [1, t, D]
            logits = F.linear(h, sl_w)
            _ = sl_ids[logits.argmax(dim=-1)]

        for _ in range(warmup):
            step_once()

        samples_ms: List[float] = []
        for _ in range(iters):
            s0 = time.perf_counter()
            step_once()
            samples_ms.append((time.perf_counter() - s0) * 1000.0)

        p50_ms_step = percentile_p50(samples_ms)
        if t == 1:
            t1_ms_step = p50_ms_step

        # Expected accepted tokens per verify step for speculative decoding:
        # E[tok/step] = (1 - alpha^t) / (1 - alpha)  (t-1 draft tokens + 1 bonus/correction token)
        def expected_toks(alpha: float, blk: int) -> float:
            if blk == 1:
                return 1.0
            return (1.0 - (alpha ** blk)) / (1.0 - alpha)

        e70 = expected_toks(0.70, t)
        e80 = expected_toks(0.80, t)
        ms_tok_ideal = p50_ms_step / t
        ms_tok_70 = p50_ms_step / e70
        ms_tok_80 = p50_ms_step / e80
        base = t1_ms_step if t1_ms_step is not None else p50_ms_step

        results.append({
            "t": t,
            "ms_per_step_p50": p50_ms_step,
            "ms_per_tok_ideal": ms_tok_ideal,
            "e_tok_70": e70,
            "ms_per_tok_70": ms_tok_70,
            "speedup_70": base / ms_tok_70,
            "e_tok_80": e80,
            "ms_per_tok_80": ms_tok_80,
            "speedup_80": base / ms_tok_80,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--skip-footprint", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    src_len = 24
    tgt_len = 24
    k_shortlist = 512

    common = dict(
        vocab_size=16384,
        d_model=256,
        n_heads=8,
        d_ff=512,
        enc_layers=10,
        dec_layers=1,
        dropout=0.0,
    )

    configs = {
        "V1_10L_SSRU": NMTConfig(**common, decoder_type="ssru", share_enc_layers=False),
        "V2_10L_Shared_SSRU": NMTConfig(**common, decoder_type="ssru", share_enc_layers=True),
        "V3_10L_CTCRefine": NMTConfig(**common, decoder_type="ctc_refine", share_enc_layers=False),
        "V4_10L_Shared_CTCRefine": NMTConfig(**common, decoder_type="ctc_refine", share_enc_layers=True),
    }

    report: Dict[str, Any] = {
        "threads": args.threads,
        "torch_num_threads": torch.get_num_threads(),
        "system": get_cpu_and_cache_info(),
        "footprints": [],
        "batch1": [],
        "batch_sweep_v1": [],
        "block_verify_v1": [],
    }

    if not args.skip_footprint:
        for name, cfg in configs.items():
            report["footprints"].append(measure_variant_footprint(name, cfg, k_shortlist=k_shortlist))

    torch.manual_seed(123)
    src_b1 = torch.randint(4, common["vocab_size"], (1, src_len), dtype=torch.long)
    shortlist_ids = torch.arange(0, k_shortlist, dtype=torch.long)

    # Quantize all variants
    qmodels = {name: build_quantized_model(cfg) for name, cfg in configs.items()}

    # 3a. Batch=1 comparison across V1-V4
    v1_q = qmodels["V1_10L_SSRU"]
    report["batch1"].append({
        "variant": "V1: 10L Enc (Full) + 1L-SSRU (Full Vocab)",
        **bench_latency(lambda: ssru_decode_fixed_len(v1_q, src_b1, tgt_len, None), batch=1, tgt_len=tgt_len, warmup=6, iters=30),
    })
    report["batch1"].append({
        "variant": "V1: 10L Enc (Full) + 1L-SSRU (k=512 Shortlist)",
        **bench_latency(lambda: ssru_decode_fixed_len(v1_q, src_b1, tgt_len, shortlist_ids), batch=1, tgt_len=tgt_len, warmup=6, iters=30),
    })
    v2_q = qmodels["V2_10L_Shared_SSRU"]
    report["batch1"].append({
        "variant": "V2: 10L Enc (Shared) + 1L-SSRU (k=512 Shortlist)",
        **bench_latency(lambda: ssru_decode_fixed_len(v2_q, src_b1, tgt_len, shortlist_ids), batch=1, tgt_len=tgt_len, warmup=6, iters=30),
    })
    v3_q = qmodels["V3_10L_CTCRefine"]
    report["batch1"].append({
        "variant": "V3: 10L Enc (Full) + 2-Step CTC-Refine (k=512 Shortlist)",
        **bench_latency(lambda: ctc_refine_decode(v3_q, src_b1, shortlist_ids), batch=1, tgt_len=tgt_len, warmup=6, iters=30),
    })
    v4_q = qmodels["V4_10L_Shared_CTCRefine"]
    report["batch1"].append({
        "variant": "V4: 10L Enc (Shared) + 2-Step CTC-Refine (k=512 Shortlist)",
        **bench_latency(lambda: ctc_refine_decode(v4_q, src_b1, shortlist_ids), batch=1, tgt_len=tgt_len, warmup=6, iters=30),
    })

    # 3b. Batching sweep on V1 (1L-SSRU + Shortlist)
    for bsz in (1, 4, 16, 32):
        src_b = torch.randint(4, common["vocab_size"], (bsz, src_len), dtype=torch.long)
        iters = 30 if bsz <= 4 else (15 if bsz == 16 else 10)
        warmup = 5 if bsz <= 4 else 3
        report["batch_sweep_v1"].append(
            bench_latency(
                lambda sb=src_b: ssru_decode_fixed_len(v1_q, sb, tgt_len, shortlist_ids),
                batch=bsz,
                tgt_len=tgt_len,
                warmup=warmup,
                iters=iters,
            )
        )

    # 3c. Block-verify microbenchmark on V1 (1L-SSRU + k=512 Shortlist)
    report["block_verify_v1"] = bench_ssru_block_verify(
        v1_q, src_b1, shortlist_ids, block_sizes=[1, 4, 8], warmup=30, iters=200
    )

    out_str = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(out_str)
    print(out_str)


if __name__ == "__main__":
    main()
