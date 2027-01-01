#!/usr/bin/env python3
"""
Pan DeepThinNMT — NVIDIA Ada Lovelace (RTX 4080 / 4070M / 4060 Ti)
SM-Adjacent L1/SMEM Fused 1L-SSRU Triton Kernels + Hardware L2 Pinning + CUDA Graph Decoder.

Why this exploits Ada Lovelace (SM89) memory hierarchy:
  - Pan 1L-SSRU Decoder (`d_model=256, n_heads=8, d_ff=512`) has only ~0.75 MiB INT8
    (~1.50 MiB FP16) of layer weights and `B * 256 * 2B` (32 KB @ B=64) of recurrent state `c_t`.
  - Ada SMs provide 128 KB unified L1/Shared Memory per SM (9.5 MiB on RTX 4080 76 SMs;
    4.5 MiB on RTX 4070M 36 SMs) and 64 MiB (4080) / 32 MiB (4070M) L2 cache.
  - Fusing `RMSNorm + SSRU(W_u, W_f, sigmoid, c_t) + Residual`, `RMSNorm + Q_proj`, and
    `RMSNorm + SwiGLU(W_gate, W_up, SiLU*up)` into single Triton kernels keeps intermediate
    activations in SMEM/registers and eliminates >70% of eager PyTorch kernel launches.
  - Packing decoder weights into one contiguous GPU buffer enables hardware L2 Persistence
    Pinning (`cudaLimitPersistingL2CacheSize` + `cudaAccessPolicyWindow`) via `libcudart.so`.
  - Capturing the full step inside `torch.cuda.CUDAGraph` eliminates Python/CPU dispatch overhead.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import bound_ssru_update, normalize_qk

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Hardware L2 Persistence Pinning via libcudart (Zero-Compilation ctypes)
# ---------------------------------------------------------------------------

class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CudaStreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CudaAccessPolicyWindow),
        ("_pad", ctypes.c_byte * 64),
    ]


CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW = 1
CUDA_ACCESS_PROPERTY_NORMAL = 0
CUDA_ACCESS_PROPERTY_STREAMING = 1
CUDA_ACCESS_PROPERTY_PERSISTING = 2


def _load_cudart() -> Optional[ctypes.CDLL]:
    candidates = [
        "libcudart.so",
        "libcudart.so.12",
        "libcudart.so.11.0",
        ctypes.util.find_library("cudart"),
    ]
    for name in candidates:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


@dataclass
class L2PinStatus:
    enabled: bool
    pinned_bytes: int
    limit_bytes: int
    message: str


class AdaL2Pinner:
    """Pins a contiguous GPU tensor buffer into Ada Lovelace persistent L2 cache."""

    def __init__(self) -> None:
        self._cudart = _load_cudart()
        self._pinned = False

    def pin_tensor(
        self,
        buf: torch.Tensor,
        stream: Optional[torch.cuda.Stream] = None,
        hit_ratio: float = 1.0,
    ) -> L2PinStatus:
        if not buf.is_cuda:
            return L2PinStatus(False, 0, 0, "Buffer is not on CUDA device.")
        if self._cudart is None:
            return L2PinStatus(False, 0, 0, "libcudart.so not found; skipping L2 pinning.")

        nbytes = int(buf.numel() * buf.element_size())
        # Align reservation up to 1 MiB, cap at 75% of device L2 cache
        props = torch.cuda.get_device_properties(buf.device)
        l2_bytes = int(getattr(props, "L2_cache_size", 32 * 1024 * 1024))
        max_persist = int(l2_bytes * 0.75)
        limit_bytes = min(max_persist, ((nbytes + (1 << 20) - 1) // (1 << 20)) * (1 << 20))
        window_bytes = min(nbytes, limit_bytes)

        rc_limit = self._cudart.cudaDeviceSetLimit(
            ctypes.c_int(CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE),
            ctypes.c_size_t(limit_bytes),
        )
        if rc_limit != 0:
            return L2PinStatus(
                False,
                0,
                limit_bytes,
                f"cudaDeviceSetLimit failed with rc={rc_limit}",
            )

        s_ptr = ctypes.c_void_p(0 if stream is None else int(stream.cuda_stream))
        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(buf.data_ptr()))
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(window_bytes)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(hit_ratio)
        val.accessPolicyWindow.hitProp = ctypes.c_int(CUDA_ACCESS_PROPERTY_PERSISTING)
        val.accessPolicyWindow.missProp = ctypes.c_int(CUDA_ACCESS_PROPERTY_STREAMING)

        rc_attr = self._cudart.cudaStreamSetAttribute(
            s_ptr,
            ctypes.c_int(CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        )
        if rc_attr != 0:
            return L2PinStatus(
                False,
                0,
                limit_bytes,
                f"cudaStreamSetAttribute failed with rc={rc_attr}",
            )

        self._pinned = True
        return L2PinStatus(
            True,
            window_bytes,
            limit_bytes,
            f"Pinned {window_bytes / (1024**2):.2f} MiB in Ada L2 (limit={limit_bytes / (1024**2):.2f} MiB, device L2={l2_bytes / (1024**2):.1f} MiB)",
        )

    def reset(self, stream: Optional[torch.cuda.Stream] = None) -> None:
        if self._cudart is None or not self._pinned:
            return
        s_ptr = ctypes.c_void_p(0 if stream is None else int(stream.cuda_stream))
        val = _CudaStreamAttrValue()
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(0)
        self._cudart.cudaStreamSetAttribute(
            s_ptr,
            ctypes.c_int(CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        )
        self._cudart.cudaCtxResetPersistingL2Cache()
        self._pinned = False


def pack_tensors_contiguous(tensors: List[torch.Tensor], align_bytes: int = 256) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Pack a list of same-dtype CUDA/CPU tensors into a single contiguous 1D byte-aligned buffer
    so one `cudaAccessPolicyWindow` pins all decoder weights simultaneously.
    """
    assert len(tensors) > 0
    dtype = tensors[0].dtype
    device = tensors[0].device
    elem_bytes = tensors[0].element_size()
    align_elems = max(1, align_bytes // elem_bytes)

    offsets: List[int] = []
    cur = 0
    for t in tensors:
        assert t.dtype == dtype and t.device == device
        offsets.append(cur)
        n = t.numel()
        cur += ((n + align_elems - 1) // align_elems) * align_elems

    flat = torch.empty(cur, dtype=dtype, device=device)
    views: List[torch.Tensor] = []
    for t, off in zip(tensors, offsets):
        v = flat[off : off + t.numel()].view_as(t)
        v.copy_(t.contiguous())
        views.append(v)
    return flat, views


# ---------------------------------------------------------------------------
# 2. Triton SMEM/Register-Stationary Fused Decode Kernels (SM89 / Ada)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _fused_rmsnorm_ssru_step_kernel(
        x_ptr,
        state_ptr,
        norm_w_ptr,
        w_u_t_ptr,
        b_u_ptr,
        w_f_t_ptr,
        b_f_ptr,
        out_x_ptr,
        out_state_ptr,
        B,
        stride_xb,
        stride_sb,
        stride_wk,
        eps,
        res_scale,
        D: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SOFT_BOUND: tl.constexpr,
    ):
        """
        Fused 1-step full-row RMSNorm + SSRU(W_u, W_f, optional soft_bound, sigmoid,
        c_t = f*c_{t-1} + (1-f)*u) + scaled Residual.
        One program owns the full D row so RMSNorm and soft_bound reduce over all D channels
        with zero redundant normalization.
        """
        pid_b = tl.program_id(0)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_d = tl.arange(0, D)
        mask_b = offs_b < B

        # 1. Load x [BLOCK_B, D] and compute FP32 inv_rms once per row
        x_full = tl.load(
            x_ptr + offs_b[:, None] * stride_xb + offs_d[None, :],
            mask=mask_b[:, None],
            other=0.0,
        )
        x_f32 = x_full.to(tl.float32)
        mean_sq = tl.sum(x_f32 * x_f32, axis=1) / D
        inv_rms = tl.rsqrt(mean_sq + eps)

        # 2. Accumulate full-row u and f_log over K tiles
        u = tl.load(b_u_ptr + offs_d)[None, :].to(tl.float32) + tl.zeros((BLOCK_B, D), dtype=tl.float32)
        f_log = tl.load(b_f_ptr + offs_d)[None, :].to(tl.float32) + tl.zeros((BLOCK_B, D), dtype=tl.float32)
        for k_start in tl.static_range(0, D, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            x_k = tl.load(
                x_ptr + offs_b[:, None] * stride_xb + offs_k[None, :],
                mask=mask_b[:, None],
                other=0.0,
            ).to(tl.float32)
            nw_k = tl.load(norm_w_ptr + offs_k)
            x_k_norm = (x_k * inv_rms[:, None]).to(x_full.dtype) * nw_k[None, :]
            w_u_k = tl.load(w_u_t_ptr + offs_k[:, None] * stride_wk + offs_d[None, :])
            w_f_k = tl.load(w_f_t_ptr + offs_k[:, None] * stride_wk + offs_d[None, :])
            u += tl.dot(x_k_norm, w_u_k, out_dtype=tl.float32)
            f_log += tl.dot(x_k_norm, w_f_k, out_dtype=tl.float32)

        if SOFT_BOUND:
            u = u * tl.rsqrt(1.0 + tl.sum(u * u, axis=1)[:, None] / D)
        f = tl.sigmoid(f_log)

        # 3. FP32 SSRU recurrence + scaled residual
        c_prev = tl.load(
            state_ptr + offs_b[:, None] * stride_sb + offs_d[None, :],
            mask=mask_b[:, None],
            other=0.0,
        ).to(tl.float32)
        c_new = f * c_prev + (1.0 - f) * u
        x_out = x_f32 + res_scale * c_new

        tl.store(
            out_state_ptr + offs_b[:, None] * stride_sb + offs_d[None, :],
            c_new,
            mask=mask_b[:, None],
        )
        tl.store(
            out_x_ptr + offs_b[:, None] * stride_xb + offs_d[None, :],
            x_out.to(x_full.dtype),
            mask=mask_b[:, None],
        )

    @triton.jit
    def _fused_rmsnorm_ssru_vec_kernel(
        x_ptr,
        state_ptr,
        norm_w_ptr,
        w_u_t_ptr,
        b_u_ptr,
        w_f_t_ptr,
        b_f_ptr,
        out_x_ptr,
        out_state_ptr,
        stride_wk,
        eps,
        res_scale,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SOFT_BOUND: tl.constexpr,
    ):
        """Specialized batch=1 fused RMSNorm + SSRU + optional soft_bound + scaled Residual."""
        offs_d = tl.arange(0, D)
        x_full = tl.load(x_ptr + offs_d)
        x_f32 = x_full.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / D + eps)

        u = tl.load(b_u_ptr + offs_d).to(tl.float32)
        f_log = tl.load(b_f_ptr + offs_d).to(tl.float32)
        for k_start in tl.static_range(0, D, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            x_k_f = tl.load(x_ptr + offs_k).to(tl.float32)
            nw_k = tl.load(norm_w_ptr + offs_k)
            x_k_norm = ((x_k_f * inv_rms).to(x_full.dtype) * nw_k).to(tl.float32)
            w_u_k = tl.load(w_u_t_ptr + offs_k[:, None] * stride_wk + offs_d[None, :]).to(tl.float32)
            w_f_k = tl.load(w_f_t_ptr + offs_k[:, None] * stride_wk + offs_d[None, :]).to(tl.float32)
            u += tl.sum(x_k_norm[:, None] * w_u_k, axis=0)
            f_log += tl.sum(x_k_norm[:, None] * w_f_k, axis=0)

        if SOFT_BOUND:
            u = u * tl.rsqrt(1.0 + tl.sum(u * u, axis=0) / D)
        f = tl.sigmoid(f_log)
        c_prev = tl.load(state_ptr + offs_d).to(tl.float32)
        c_new = f * c_prev + (1.0 - f) * u
        x_out = x_f32 + res_scale * c_new

        tl.store(out_state_ptr + offs_d, c_new)
        tl.store(out_x_ptr + offs_d, x_out.to(x_full.dtype))

    @triton.jit
    def _fused_rmsnorm_linear_kernel(
        x_ptr,
        norm_w_ptr,
        w_ptr,
        scales_ptr,
        out_ptr,
        B,
        stride_xb,
        stride_ob,
        stride_wk,
        stride_wn,
        eps,
        D: tl.constexpr,
        N: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_SCALES: tl.constexpr,
    ):
        """Fused RMSNorm + Linear projection (+ optional row output scales)."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_d = tl.arange(0, D)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_b = offs_b < B
        mask_n = offs_n < N

        x_full = tl.load(
            x_ptr + offs_b[:, None] * stride_xb + offs_d[None, :],
            mask=mask_b[:, None],
            other=0.0,
        )
        x_f32 = x_full.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=1) / D + eps)
        norm_w = tl.load(norm_w_ptr + offs_d)
        x_norm = (x_f32 * inv_rms[:, None]).to(x_full.dtype) * norm_w[None, :]

        w_t = tl.load(
            w_ptr + offs_d[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0.0,
        )
        y = tl.dot(x_norm, w_t, out_dtype=tl.float32)
        if HAS_SCALES:
            sc = tl.load(scales_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            y = y * sc[None, :]
        tl.store(
            out_ptr + offs_b[:, None] * stride_ob + offs_n[None, :],
            y.to(x_full.dtype),
            mask=mask_b[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _fused_rmsnorm_linear_vec_kernel(
        x_ptr,
        norm_w_ptr,
        w_ptr,
        scales_ptr,
        out_ptr,
        stride_wk,
        stride_wn,
        eps,
        D: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_SCALES: tl.constexpr,
    ):
        """Specialized batch=1 fused RMSNorm + GEMV (+ optional row output scales)."""
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, D)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        x_full = tl.load(x_ptr + offs_d)
        x_f32 = x_full.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / D + eps)
        norm_w = tl.load(norm_w_ptr + offs_d)
        x_norm = ((x_f32 * inv_rms).to(x_full.dtype) * norm_w).to(tl.float32)

        w_tile = tl.load(
            w_ptr + offs_d[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        y = tl.sum(x_norm[:, None] * w_tile, axis=0)
        if HAS_SCALES:
            sc = tl.load(scales_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            y = y * sc
        tl.store(out_ptr + offs_n, y.to(x_full.dtype), mask=mask_n)

    @triton.jit
    def _fused_rmsnorm_swiglu_up_kernel(
        x_ptr,
        norm_w_ptr,
        w_gate_t_ptr,
        w_up_t_ptr,
        out_ptr,
        B,
        stride_xb,
        stride_ob,
        stride_wk,
        eps,
        D: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused RMSNorm + SwiGLU(gate_up) + SiLU(gate)*up into [B, D_FF]."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_d = tl.arange(0, D)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_b = offs_b < B
        mask_n = offs_n < D_FF

        x_full = tl.load(
            x_ptr + offs_b[:, None] * stride_xb + offs_d[None, :],
            mask=mask_b[:, None],
            other=0.0,
        )
        x_f32 = x_full.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=1) / D + eps)
        norm_w = tl.load(norm_w_ptr + offs_d)
        x_norm = (x_f32 * inv_rms[:, None]).to(x_full.dtype) * norm_w[None, :]

        w_g = tl.load(w_gate_t_ptr + offs_d[:, None] * stride_wk + offs_n[None, :], mask=mask_n[None, :], other=0.0)
        w_u = tl.load(w_up_t_ptr + offs_d[:, None] * stride_wk + offs_n[None, :], mask=mask_n[None, :], other=0.0)

        gate = tl.dot(x_norm, w_g, out_dtype=tl.float32)
        up = tl.dot(x_norm, w_u, out_dtype=tl.float32)
        h = (gate * tl.sigmoid(gate)) * up

        tl.store(
            out_ptr + offs_b[:, None] * stride_ob + offs_n[None, :],
            h.to(x_full.dtype),
            mask=mask_b[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _fused_rmsnorm_swiglu_up_vec_kernel(
        x_ptr,
        norm_w_ptr,
        w_gate_t_ptr,
        w_up_t_ptr,
        out_ptr,
        stride_wk,
        eps,
        D: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Specialized batch=1 fused RMSNorm + SwiGLU(gate_up) + SiLU(gate)*up into [1, D_FF]."""
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, D)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < D_FF

        x_full = tl.load(x_ptr + offs_d)
        x_f32 = x_full.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / D + eps)
        norm_w = tl.load(norm_w_ptr + offs_d)
        x_norm = ((x_f32 * inv_rms).to(x_full.dtype) * norm_w).to(tl.float32)

        w_g = tl.load(
            w_gate_t_ptr + offs_d[:, None] * stride_wk + offs_n[None, :],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        w_u = tl.load(
            w_up_t_ptr + offs_d[:, None] * stride_wk + offs_n[None, :],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        gate = tl.sum(x_norm[:, None] * w_g, axis=0)
        up = tl.sum(x_norm[:, None] * w_u, axis=0)
        h = (gate * tl.sigmoid(gate)) * up
        tl.store(out_ptr + offs_n, h.to(x_full.dtype), mask=mask_n)


def _select_block_b(B: int) -> int:
    if B <= 16:
        return 16
    if B <= 32:
        return 32
    return 64


# ---------------------------------------------------------------------------
# 3. Packed SMEM/L2-Resident 1L-SSRU Decoder Step Module
# ---------------------------------------------------------------------------

class AdaSSRUFastDecoder(nn.Module):
    """
    Drop-in fast decode-step engine extracted from a `DeepThinNMT` (`decoder_type == 'ssru'`).
    Packs all decoder layer weights into a single contiguous buffer for hardware L2 pinning,
    and executes either Triton SMEM-fused kernels (on CUDA when Triton is available) or
    exact PyTorch fallback (for CPU smoke testing / parity checks).
    """

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.float16, use_triton: bool = True):
        super().__init__()
        cfg = model.cfg
        assert cfg.decoder_type == "ssru", f"Expected ssru decoder, got {cfg.decoder_type}"
        assert cfg.dec_layers == 1, f"AdaSSRUFastDecoder targets 1L-SSRU, got {cfg.dec_layers}"

        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.qk_norm = cfg.qk_norm
        self.d_ff = int(cfg.d_ff)
        self.vocab_size = int(cfg.vocab_size)
        self.use_triton = bool(use_triton and HAS_TRITON)

        layer = model.decoder_layers[0]
        self.soft_bound = layer.ssru.soft_bound
        self.res_scale = layer.res_scale
        gain = layer.cross_attn.addr_scale
        if gain is not None:
            gain = gain.detach().clamp(0.25, 4.0).to(dtype)[None, :, None, None]
        self.register_buffer("q_gain", gain, persistent=False)
        self.eps1 = float(layer.norm1.eps)
        self.eps2 = float(layer.norm2.eps)
        self.eps3 = float(layer.norm3.eps)
        self.eps_dec = float(model.dec_norm.eps)

        device = next(model.parameters()).device

        # Extract and pre-transpose weights for coalesced Triton/addmm access
        w_ssru = layer.ssru.proj.weight.detach().to(device=device, dtype=dtype)  # [2D, D]
        b_ssru = layer.ssru.proj.bias.detach().to(device=device, dtype=dtype)    # [2D]
        w_u_t = w_ssru[: self.d_model].t().contiguous()
        w_f_t = w_ssru[self.d_model :].t().contiguous()
        b_u = b_ssru[: self.d_model].contiguous()
        b_f = b_ssru[self.d_model :].contiguous()

        w_q_t = layer.cross_attn.q_proj.weight.detach().to(device=device, dtype=dtype).t().contiguous()
        w_o_t = layer.cross_attn.o_proj.weight.detach().to(device=device, dtype=dtype).t().contiguous()

        w_gu = layer.ffn.w_gate_up.weight.detach().to(device=device, dtype=dtype)  # [2*D_ff, D]
        w_gate_t = w_gu[: self.d_ff].t().contiguous()
        w_up_t = w_gu[self.d_ff :].t().contiguous()
        w_down_t = layer.ffn.w_down.weight.detach().to(device=device, dtype=dtype).t().contiguous()

        norm1_w = layer.norm1.weight.detach().to(device=device, dtype=dtype).contiguous()
        norm2_w = layer.norm2.weight.detach().to(device=device, dtype=dtype).contiguous()
        norm3_w = layer.norm3.weight.detach().to(device=device, dtype=dtype).contiguous()
        dec_norm_w = model.dec_norm.weight.detach().to(device=device, dtype=dtype).contiguous()

        # Pack ALL 1L-SSRU decoder weights into one contiguous buffer (~1.50 MiB FP16)
        # so a single Ada L2 persistence window pins the entire decoder layer!
        raw_list = [
            norm1_w, w_u_t, b_u, w_f_t, b_f,
            norm2_w, w_q_t, w_o_t,
            norm3_w, w_gate_t, w_up_t, w_down_t,
            dec_norm_w,
        ]
        packed_buf, views = pack_tensors_contiguous(raw_list, align_bytes=256)
        self.register_buffer("packed_decoder_weights", packed_buf, persistent=False)
        (
            self.norm1_w, self.w_u_t, self.b_u, self.w_f_t, self.b_f,
            self.norm2_w, self.w_q_t, self.w_o_t,
            self.norm3_w, self.w_gate_t, self.w_up_t, self.w_down_t,
            self.dec_norm_w,
        ) = views

        # Tied embedding / LM head (`[V, D]` = 8.0 MiB FP16; fits inside 4080 64 MiB L2 too)
        embed_w = model.embed.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.register_buffer("embed_w", embed_w, persistent=False)
        with torch.no_grad():
            scales = model.output_scales(embed_w)
        self.register_buffer("logit_scales", scales.to(dtype) if scales is not None else None, persistent=False)

    def shortlist_weights(self, ids):
        rows = self.embed_w.index_select(0, ids)
        if self.logit_scales is not None:
            rows.mul_(self.logit_scales.index_select(0, ids).unsqueeze(1))
        return rows

    def _query(self, q):
        if self.qk_norm:
            q = normalize_qk(q)
        return q if self.q_gain is None else q * self.q_gain

    def packed_decoder_bytes(self) -> int:
        return int(self.packed_decoder_weights.numel() * self.packed_decoder_weights.element_size())

    def _rmsnorm_ref(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            if x.dtype == torch.float32:
                return F.rms_norm(x, (x.size(-1),), w, eps)
            return F.rms_norm(x.float(), (x.size(-1),), None, eps).to(x.dtype) * w
        xf = x if x.dtype == torch.float32 else x.float()
        norm = xf.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
        out = xf * norm
        return (out if x.dtype == torch.float32 else out.to(x.dtype)) * w

    @torch.inference_mode()
    def step_hidden(
        self,
        cur_ids: torch.Tensor,        # [B]
        ssru_state: torch.Tensor,     # [B, D]
        cached_k: torch.Tensor,       # [B, H, S, Dh]
        cached_v: torch.Tensor,       # [B, H, S, Dh]
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute one 1L-SSRU decode step -> (dec_hidden [B, D], new_ssru_state [B, D])."""
        B = cur_ids.size(0)
        x = F.embedding(cur_ids, self.embed_w)  # [B, D]

        fused = self.use_triton and x.is_cuda
        if fused:
            if B == 1:
                x1 = torch.empty_like(x)
                new_state = torch.empty((1, self.d_model), dtype=torch.float32, device=x.device)
                _fused_rmsnorm_ssru_vec_kernel[(1,)](
                    x, ssru_state, self.norm1_w,
                    self.w_u_t, self.b_u, self.w_f_t, self.b_f,
                    x1, new_state,
                    self.w_u_t.stride(0),
                    self.eps1, self.res_scale,
                    D=self.d_model, BLOCK_K=64, SOFT_BOUND=self.soft_bound,
                    num_warps=4, num_stages=2,
                )

                # 2. Fused RMSNorm + Q_proj GEMV -> SDPA -> addmm O_proj + Residual
                q_flat = torch.empty_like(x1)
                _fused_rmsnorm_linear_vec_kernel[(triton.cdiv(self.d_model, 64),)](
                    x1, self.norm2_w, self.w_q_t, self.w_q_t, q_flat,
                    self.w_q_t.stride(0), self.w_q_t.stride(1),
                    self.eps2,
                    D=self.d_model, N=self.d_model, BLOCK_N=64, HAS_SCALES=False,
                    num_warps=4, num_stages=2,
                )
                q = self._query(q_flat.view(1, self.n_heads, 1, self.head_dim))
                attn = F.scaled_dot_product_attention(q, cached_k, cached_v, attn_mask=src_mask, dropout_p=0.0)
                x2 = torch.addmm(x1, attn.reshape(1, self.d_model), self.w_o_t, alpha=self.res_scale)

                # 3. Fused RMSNorm + SwiGLU(gate_up) GEMV -> addmm Down + Residual
                ffn_mid = torch.empty((1, self.d_ff), dtype=x2.dtype, device=x2.device)
                _fused_rmsnorm_swiglu_up_vec_kernel[(triton.cdiv(self.d_ff, 64),)](
                    x2, self.norm3_w, self.w_gate_t, self.w_up_t, ffn_mid,
                    self.w_gate_t.stride(0),
                    self.eps3,
                    D=self.d_model, D_FF=self.d_ff, BLOCK_N=64,
                    num_warps=4, num_stages=2,
                )
                x3 = torch.addmm(x2, ffn_mid, self.w_down_t, alpha=self.res_scale)
                return x3, new_state

            block_b = _select_block_b(B)
            ssru_block_b = min(block_b, 16) if self.d_model >= 512 else block_b
            grid_b = triton.cdiv(B, block_b)
            x1 = torch.empty_like(x)
            new_state = torch.empty((B, self.d_model), dtype=torch.float32, device=x.device)
            _fused_rmsnorm_ssru_step_kernel[(triton.cdiv(B, ssru_block_b),)](
                x, ssru_state, self.norm1_w,
                self.w_u_t, self.b_u, self.w_f_t, self.b_f,
                x1, new_state,
                B, x.stride(0), ssru_state.stride(0), self.w_u_t.stride(0),
                self.eps1, self.res_scale,
                D=self.d_model, BLOCK_B=ssru_block_b, BLOCK_K=64, SOFT_BOUND=self.soft_bound,
                num_warps=4, num_stages=2,
            )

            # 2. Fused RMSNorm + Q_proj (1 kernel) -> SDPA -> fused addmm O_proj + Residual
            q_flat = torch.empty_like(x1)
            _fused_rmsnorm_linear_kernel[(grid_b, triton.cdiv(self.d_model, 64))](
                x1, self.norm2_w, self.w_q_t, self.w_q_t, q_flat,
                B, x1.stride(0), q_flat.stride(0), self.w_q_t.stride(0), self.w_q_t.stride(1),
                self.eps2,
                D=self.d_model, N=self.d_model, BLOCK_B=block_b, BLOCK_N=64, HAS_SCALES=False,
                num_warps=4, num_stages=2,
            )
            q = q_flat.view(B, self.n_heads, 1, self.head_dim)
            q = self._query(q)
            attn = F.scaled_dot_product_attention(q, cached_k, cached_v, attn_mask=src_mask, dropout_p=0.0)
            attn_flat = attn.view(B, self.d_model)
            x2 = torch.addmm(x1, attn_flat, self.w_o_t, alpha=self.res_scale)

            # 3. Fused RMSNorm + SwiGLU(gate_up) + SiLU*up (1 kernel) -> fused addmm Down + Residual
            ffn_mid = torch.empty((B, self.d_ff), dtype=x2.dtype, device=x2.device)
            _fused_rmsnorm_swiglu_up_kernel[(grid_b, triton.cdiv(self.d_ff, 64))](
                x2, self.norm3_w, self.w_gate_t, self.w_up_t, ffn_mid,
                B, x2.stride(0), ffn_mid.stride(0), self.w_gate_t.stride(0),
                self.eps3,
                D=self.d_model, D_FF=self.d_ff, BLOCK_B=block_b, BLOCK_N=64,
                num_warps=4, num_stages=2,
            )
            x3 = torch.addmm(x2, ffn_mid, self.w_down_t, alpha=self.res_scale)
            return x3, new_state

        # Exact PyTorch fallback (for CPU smoke tests or non-Triton environments)
        r1 = self._rmsnorm_ref(x, self.norm1_w, self.eps1)
        u = torch.addmm(self.b_u, r1, self.w_u_t)
        u = u if u.dtype == torch.float32 else u.float()
        if self.soft_bound:
            u = bound_ssru_update(u)
        f_log = torch.addmm(self.b_f, r1, self.w_f_t)
        f = torch.sigmoid(f_log if f_log.dtype == torch.float32 else f_log.float())
        c_prev = ssru_state if ssru_state.dtype == torch.float32 else ssru_state.float()
        new_state = torch.lerp(u, c_prev, f)
        x1 = torch.add(x, new_state if new_state.dtype == x.dtype else new_state.to(x.dtype), alpha=self.res_scale)

        r2 = self._rmsnorm_ref(x1, self.norm2_w, self.eps2)
        q = self._query((r2 @ self.w_q_t).view(B, self.n_heads, 1, self.head_dim))
        attn = F.scaled_dot_product_attention(q, cached_k, cached_v, attn_mask=src_mask, dropout_p=0.0).reshape(B, self.d_model)
        x2 = torch.addmm(x1, attn, self.w_o_t, alpha=self.res_scale)

        r3 = self._rmsnorm_ref(x2, self.norm3_w, self.eps3)
        h_mid = F.silu(r3 @ self.w_gate_t) * (r3 @ self.w_up_t)
        x3 = torch.addmm(x2, h_mid, self.w_down_t, alpha=self.res_scale)
        return x3, new_state

    @torch.inference_mode()
    def step_logits(
        self,
        cur_ids: torch.Tensor,
        ssru_state: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        shortlist_w_t: Optional[torch.Tensor] = None,  # [D, K]
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x3, new_state = self.step_hidden(cur_ids, ssru_state, cached_k, cached_v, src_mask)
        B = x3.size(0)
        if shortlist_w_t is not None:
            K = shortlist_w_t.size(1)
            if self.use_triton and x3.is_cuda:
                logits = torch.empty((B, K), dtype=x3.dtype, device=x3.device)
                if B == 1:
                    _fused_rmsnorm_linear_vec_kernel[(triton.cdiv(K, 64),)](
                        x3, self.dec_norm_w, shortlist_w_t, shortlist_w_t, logits,
                        shortlist_w_t.stride(0), shortlist_w_t.stride(1),
                        self.eps_dec,
                        D=self.d_model, N=K, BLOCK_N=64, HAS_SCALES=False,
                        num_warps=4, num_stages=2,
                    )
                else:
                    block_b = _select_block_b(B)
                    _fused_rmsnorm_linear_kernel[(triton.cdiv(B, block_b), triton.cdiv(K, 64))](
                        x3, self.dec_norm_w, shortlist_w_t, shortlist_w_t, logits,
                        B, x3.stride(0), logits.stride(0), shortlist_w_t.stride(0), shortlist_w_t.stride(1),
                        self.eps_dec,
                        D=self.d_model, N=K, BLOCK_B=block_b, BLOCK_N=64, HAS_SCALES=False,
                        num_warps=4, num_stages=2,
                    )
                return logits, new_state
            h_norm = self._rmsnorm_ref(x3, self.dec_norm_w, self.eps_dec)
            return h_norm @ shortlist_w_t, new_state

        if self.use_triton and x3.is_cuda:
            has_scales = self.logit_scales is not None
            scales_ptr = self.logit_scales if has_scales else self.embed_w
            logits = torch.empty((B, self.vocab_size), dtype=x3.dtype, device=x3.device)
            if B == 1:
                _fused_rmsnorm_linear_vec_kernel[(triton.cdiv(self.vocab_size, 64),)](
                    x3, self.dec_norm_w, self.embed_w, scales_ptr, logits,
                    self.embed_w.stride(1), self.embed_w.stride(0),
                    self.eps_dec,
                    D=self.d_model, N=self.vocab_size, BLOCK_N=64, HAS_SCALES=has_scales,
                    num_warps=4, num_stages=2,
                )
            else:
                block_b = _select_block_b(B)
                _fused_rmsnorm_linear_kernel[(triton.cdiv(B, block_b), triton.cdiv(self.vocab_size, 64))](
                    x3, self.dec_norm_w, self.embed_w, scales_ptr, logits,
                    B, x3.stride(0), logits.stride(0), self.embed_w.stride(1), self.embed_w.stride(0),
                    self.eps_dec,
                    D=self.d_model, N=self.vocab_size, BLOCK_B=block_b, BLOCK_N=64, HAS_SCALES=has_scales,
                    num_warps=4, num_stages=2,
                )
            return logits, new_state

        h_norm = self._rmsnorm_ref(x3, self.dec_norm_w, self.eps_dec)
        logits = F.linear(h_norm, self.embed_w)
        if self.logit_scales is not None:
            logits.mul_(self.logit_scales)
        return logits, new_state


# ---------------------------------------------------------------------------
# 4. CUDA Graph Capture/Replay Wrapper for Full Multi-Step Decode
# ---------------------------------------------------------------------------

class AdaCUDAGraphStepRunner:
    """Captures a single decode step (`cur_ids, state -> next_ids, new_state`) in a CUDA Graph."""

    def __init__(
        self,
        step_fn,
        B: int,
        D: int,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.stream = stream or torch.cuda.Stream(device=device)
        self.static_cur = torch.ones((B,), dtype=torch.long, device=device)
        self.static_state = torch.zeros((B, D), dtype=torch.float32, device=device)
        self.static_k = cached_k
        self.static_v = cached_v
        self.static_next = torch.empty((B,), dtype=torch.long, device=device)
        self.static_new_state = torch.empty_like(self.static_state)

        # Warmup on capture stream
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                nxt, ns = step_fn(self.static_cur, self.static_state, self.static_k, self.static_v)
                self.static_next.copy_(nxt)
                self.static_new_state.copy_(ns)
        torch.cuda.synchronize(device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            nxt, ns = step_fn(self.static_cur, self.static_state, self.static_k, self.static_v)
            self.static_next.copy_(nxt)
            self.static_new_state.copy_(ns)
        torch.cuda.synchronize(device)

    @torch.inference_mode()
    def run_steps(self, num_steps: int) -> torch.Tensor:
        self.static_cur.fill_(1)
        self.static_state.zero_()
        with torch.cuda.stream(self.stream):
            for _ in range(num_steps):
                self.graph.replay()
                self.static_cur.copy_(self.static_next)
                self.static_state.copy_(self.static_new_state)
        self.stream.synchronize()
        return self.static_cur


class AdaSSRUTranslator:
    """Batch-one inference session. Use one per worker with immutable eval weights."""

    @torch.inference_mode()
    def __init__(self, model: nn.Module):
        cfg = model.cfg
        device = model.embed.weight.device
        if not HAS_TRITON or device.type != 'cuda':
            raise ValueError('Fast decoding requires CUDA and Triton')
        if model.training or model.qat_enabled or cfg.decoder_type != 'ssru' or cfg.dec_layers != 1:
            raise ValueError('Fast decoding requires an eval-mode 1-layer SSRU without fake quantization')
        if cfg.d_model not in (64, 128, 256, 512):
            raise ValueError('Triton RMSNorm requires d_model in 64, 128, 256, 512')
        self.model = model
        self.cfg = cfg
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.pinner = AdaL2Pinner()
        self.buckets = sorted({b for b in (32, 64, 128, 256, 512) if b < cfg.max_len} | {cfg.max_len})
        self.enc_graphs = {}
        self.graphs = {}
        with torch.cuda.device(device), torch.cuda.stream(self.stream):
            self.decoder = AdaSSRUFastDecoder(model)
            self.cur = torch.full((1,), cfg.bos_id, device=device, dtype=torch.long)
            self.state = torch.zeros(1, cfg.d_model, dtype=torch.float32, device=device)
            self.tokens = torch.empty(8, dtype=torch.long, device=device)
            self.start, self.encoded, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            self._get_encoder(self.buckets[0])  # Warm up the smallest bucket.

    def __enter__(self):
        with torch.cuda.device(self.cur.device):
            self.pin_status = self.pinner.pin_tensor(self.decoder.packed_decoder_weights, self.stream)
        return self

    def __exit__(self, *exc):
        with torch.cuda.device(self.cur.device):
            self.pinner.reset(self.stream)

    def _capture(self, fn):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            fn()
        return graph

    def _select_bucket(self, length: int) -> int:
        for bucket in self.buckets:
            if length <= bucket:
                return bucket
        return self.cfg.max_len

    def _get_encoder(self, bucket_len: int):
        if bucket_len in self.enc_graphs:
            return self.enc_graphs[bucket_len]
        device = self.cur.device
        head_dim = self.cfg.d_model // self.cfg.n_heads
        src = torch.full((1, bucket_len), self.cfg.pad_id, device=device, dtype=torch.long)
        valid = torch.ones_like(src, dtype=torch.bool)
        k_buf = torch.empty((1, self.cfg.n_heads, bucket_len, head_dim), device=device, dtype=torch.float16)
        v_buf = torch.empty_like(k_buf)

        def encode_bucket():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                encoded = self.model.encode(src, src_mask=valid)
                k, v = self.model.decoder_layers[0].cross_attn.project_kv(encoded)
            k_buf.copy_(k)
            v_buf.copy_(v)

        graph = self._capture(encode_bucket)
        graph.replay()  # Populate K/V buffers before any decode warmup.
        entry = (graph, src, valid, k_buf, v_buf)
        self.enc_graphs[bucket_len] = entry
        return entry

    def _capture_decode(self, bucket_len: int, capacity: int):
        _, _, valid, k_buf, v_buf = self.enc_graphs[bucket_len]
        # Static addresses, not static vocabulary: refresh IDs and projection for every sentence.
        ids = weights = None
        if capacity:
            ids = self.cur.new_zeros(capacity)
            weights = self.decoder.embed_w.new_zeros((self.cfg.d_model, capacity))

        def chunk():
            cur, state = self.cur, self.state
            for i in range(self.tokens.numel()):
                logits, state = self.decoder.step_logits(cur, state, k_buf, v_buf, weights, valid)
                idx = logits.argmax(dim=-1)
                cur = idx if ids is None else ids.index_select(0, idx)
                self.tokens[i:i+1].copy_(cur)
            self.cur.copy_(cur)
            self.state.copy_(state)

        return self._capture(chunk), ids, weights

    @torch.inference_mode()
    def translate_greedy(self, src_ids, max_new_tokens=64, shortlist_ids=None):
        if src_ids.ndim != 2 or src_ids.size(0) != 1 or not 0 < src_ids.size(1) <= self.cfg.max_len:
            raise ValueError('Expected one nonempty sentence within model max_len')
        length = src_ids.size(1)
        bucket_len = self._select_bucket(length)
        n = shortlist_ids.numel() if shortlist_ids is not None else 0
        capacity = max(1024, 1 << (n - 1).bit_length()) if n else 0
        key = (bucket_len, capacity)
        device = self.cur.device
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.device(device), torch.cuda.stream(self.stream):
            enc_graph, src, valid, _, _ = self._get_encoder(bucket_len)
            if key not in self.graphs:
                self.graphs[key] = self._capture_decode(bucket_len, capacity)
            graph, ids, weights = self.graphs[key]
            self.start.record()
            src[:, :length].copy_(src_ids)
            valid[:, :length].fill_(True)
            valid[:, length:].fill_(False)
            enc_graph.replay()
            self.encoded.record()
            if n:
                sl = shortlist_ids.reshape(-1)
                ids[:n].copy_(sl)
                # Repeat the first candidate so padding cannot introduce a new winner.
                ids[n:].copy_(sl[:1])
                weights.copy_(self.decoder.shortlist_weights(ids).t())
            self.cur.fill_(self.cfg.bos_id)
            self.state.zero_()
            out = []
            while len(out) < max_new_tokens:
                graph.replay()
                chunk = self.tokens.tolist()[:max_new_tokens - len(out)]
                if self.cfg.eos_id in chunk:
                    out.extend(chunk[:chunk.index(self.cfg.eos_id)])
                    break
                out.extend(chunk)
            self.end.record()
            self.end.synchronize()
            return out, self.start.elapsed_time(self.encoded) / 1000, self.encoded.elapsed_time(self.end) / 1000
