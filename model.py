#!/usr/bin/env python3
"""
Pan Lightweight NMT Core Model Architecture (`model.py`)

Target profile: 10-20 MB INT8 footprint, >1,000 tok/s batch=1 on 4-core CPU.

Features:
  - Deep & Thin Encoder: Pre-RMSNorm + RoPE + SwiGLU + DeepNorm residual scaling.
  - Optional cross-layer weight sharing (`share_enc_layers=True`: every 2 encoder layers share weights).
  - Three switchable decoders (all supporting sentence-level lexical shortlists during greedy inference):
      * `ssru`       : 1-2L SSRU + Cross-Attention (inference supports cached Encoder K/V + lexical shortlist).
      * `ctc`        : 1-step parallel CTC decoder (linear upsampling + lightweight bidirectional layers + lexical shortlist).
      * `ctc_refine` : 2-step iterative refinement decoder (Step 1 CTC draft embedding feedback + Step 2
                       lightweight bidirectional refinement layers + lexical shortlist; joint CTC + Refine CTC training).
  - Lightweight QAT (per-channel INT8 weights + dynamic per-token quint8 activations with STE).
  - Tied-embedding safe initialization (`std=0.02`, `pad_id` zeroed).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Lightweight Weight + Activation INT8/quint8 QAT (Fake Quantization with STE)
# ---------------------------------------------------------------------------

def fake_quant_per_channel_int8(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Symmetric per-output-channel INT8 weight fake quantization with Straight-Through Estimator (STE).
    Computed in FP32 to prevent FP16/BF16 AMP underflow/NaN. Quantization grid: [-127, 127] per row.
    """
    w_f = weight.float()
    reduce_dims = tuple(range(1, w_f.ndim))
    max_abs = w_f.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=eps)
    w_q = (torch.clamp(torch.round(w_f / scale), -127.0, 127.0) * scale).to(weight.dtype)
    return weight + (w_q - weight).detach()


def fake_quant_activation_quint8(x: torch.Tensor, per_token: bool = True, eps: float = 1e-8) -> torch.Tensor:
    """One FP32 affine grid per feature vector; old checkpoints used a single grid."""
    x_f = x.detach().float()
    if per_token:
        x_min, x_max = torch.aminmax(x_f, dim=-1, keepdim=True)
    else:
        x_min, x_max = torch.aminmax(x_f)
    x_min = x_min.clamp_max(0)
    x_max = x_max.clamp_min(0)
    scale = ((x_max - x_min) / 255.0).clamp(min=eps)
    zp = torch.clamp(torch.round(-x_min / scale), 0.0, 255.0)
    x_q = ((torch.clamp(torch.round(x_f / scale + zp), 0.0, 255.0) - zp) * scale).to(x.dtype)
    return x + (x_q - x).detach()


class QATLinear(nn.Linear):
    """
    Drop-in subclass of `nn.Linear` that preserves exact `state_dict` keys (`weight`, `bias`)
    and Parameter identity (crucial for tied embeddings), while applying per-channel INT8
    weight fake quantization and optional dynamic quint8 activation fake
    quantization when `qat_enabled` is True.
    """

    per_token = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qat_enabled: bool = True,
        quantize_activations: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.qat_enabled = qat_enabled
        self.quantize_activations = quantize_activations

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        qat_enabled: bool = True,
        quantize_activations: bool = True,
    ) -> "QATLinear":
        qat_mod = cls.__new__(cls)
        nn.Module.__init__(qat_mod)
        qat_mod.in_features = linear.in_features
        qat_mod.out_features = linear.out_features
        # Preserve exact Parameter object references (keeps tied weights intact)
        qat_mod.weight = linear.weight
        qat_mod.bias = linear.bias
        qat_mod.qat_enabled = qat_enabled
        qat_mod.quantize_activations = quantize_activations
        return qat_mod

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = fake_quant_activation_quint8(input, self.per_token) if self.qat_enabled and self.quantize_activations else input
        w = fake_quant_per_channel_int8(self.weight) if self.qat_enabled else self.weight
        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, qat_enabled={self.qat_enabled}, "
            f"quantize_activations={self.quantize_activations}"
        )


def set_module_qat(module: nn.Module, enabled: bool = True, quantize_activations: bool = True) -> int:
    """
    Recursively wrap `nn.Linear` submodules with `QATLinear` (if not already wrapped)
    and toggle `qat_enabled` and `quantize_activations`. Returns the number of affected linear layers.
    """
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATLinear):
            child.qat_enabled = enabled
            child.quantize_activations = quantize_activations
            count += 1
        elif isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                QATLinear.from_linear(
                    child,
                    qat_enabled=enabled,
                    quantize_activations=quantize_activations,
                ),
            )
            count += 1
        else:
            count += set_module_qat(child, enabled=enabled, quantize_activations=quantize_activations)
    return count


def unwrap_qat_modules(module: nn.Module) -> int:
    """
    Recursively replace `QATLinear` submodules back with plain `nn.Linear`,
    preserving exact `weight`/`bias` Parameter object identity (keeps tied weights intact).
    Returns the number of unwrapped layers.
    """
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATLinear):
            plain = nn.Linear.__new__(nn.Linear)
            nn.Module.__init__(plain)
            plain.in_features = child.in_features
            plain.out_features = child.out_features
            plain.weight = child.weight
            plain.bias = child.bias
            setattr(module, name, plain)
            count += 1
        else:
            count += unwrap_qat_modules(child)
    return count


# ---------------------------------------------------------------------------
# 2. Core Modern Lightweight Building Blocks (RMSNorm, RoPE, SwiGLU, MHA, SSRU)
# ---------------------------------------------------------------------------

_HAS_F_RMS_NORM = hasattr(F, "rms_norm")

try:
    import triton as _triton
    import triton.language as _tl

    _TRITON_SCAN_AVAILABLE = True
except Exception:
    _triton = None
    _tl = None
    _TRITON_SCAN_AVAILABLE = False


if _TRITON_SCAN_AVAILABLE:
    @_triton.jit
    def _ssru_scan_fwd_kernel(
        u_ptr, f_ptr, init_ptr, out_ptr, final_ptr,
        T, D,
        stride_ub, stride_ut,
        stride_fb, stride_ft,
        stride_ib,
        stride_ob, stride_ot,
        stride_sb,
        HAS_INIT_STATE: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
    ):
        pid_b = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        offs_d = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if HAS_INIT_STATE:
            c = _tl.load(init_ptr + pid_b * stride_ib + offs_d, mask=mask_d, other=0.0).to(_tl.float32)
        else:
            c = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        u_base = u_ptr + pid_b * stride_ub + offs_d
        f_base = f_ptr + pid_b * stride_fb + offs_d
        o_base = out_ptr + pid_b * stride_ob + offs_d
        for t in range(T):
            u_t = _tl.load(u_base + t * stride_ut, mask=mask_d, other=0.0).to(_tl.float32)
            f_t = _tl.load(f_base + t * stride_ft, mask=mask_d, other=0.0).to(_tl.float32)
            c = f_t * c + (1.0 - f_t) * u_t
            _tl.store(o_base + t * stride_ot, c, mask=mask_d)
        _tl.store(final_ptr + pid_b * stride_sb + offs_d, c, mask=mask_d)

    @_triton.jit
    def _ssru_scan_bwd_kernel(
        u_ptr, f_ptr, init_ptr, out_ptr,
        grad_out_ptr, grad_final_ptr,
        grad_u_ptr, grad_f_ptr, grad_init_ptr,
        T, D,
        stride_ub, stride_ut,
        stride_fb, stride_ft,
        stride_ib,
        stride_ob, stride_ot,
        stride_gob, stride_got,
        stride_gfb,
        stride_gub, stride_gut,
        stride_gfout_b, stride_gfout_t,
        stride_gib,
        HAS_INIT_STATE: _tl.constexpr,
        HAS_GRAD_STATE: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
    ):
        pid_b = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        offs_d = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        if HAS_GRAD_STATE:
            g_carry = _tl.load(grad_final_ptr + pid_b * stride_gfb + offs_d, mask=mask_d, other=0.0).to(_tl.float32)
        else:
            g_carry = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        u_base = u_ptr + pid_b * stride_ub + offs_d
        f_base = f_ptr + pid_b * stride_fb + offs_d
        o_base = out_ptr + pid_b * stride_ob + offs_d
        go_base = grad_out_ptr + pid_b * stride_gob + offs_d
        gu_base = grad_u_ptr + pid_b * stride_gub + offs_d
        gf_base = grad_f_ptr + pid_b * stride_gfout_b + offs_d
        for idx in range(T):
            t = T - 1 - idx
            go_t = _tl.load(go_base + t * stride_got, mask=mask_d, other=0.0).to(_tl.float32)
            g = go_t + g_carry
            u_t = _tl.load(u_base + t * stride_ut, mask=mask_d, other=0.0).to(_tl.float32)
            f_t = _tl.load(f_base + t * stride_ft, mask=mask_d, other=0.0).to(_tl.float32)
            if t == 0:
                if HAS_INIT_STATE:
                    c_prev = _tl.load(init_ptr + pid_b * stride_ib + offs_d, mask=mask_d, other=0.0).to(_tl.float32)
                else:
                    c_prev = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
            else:
                c_prev = _tl.load(o_base + (t - 1) * stride_ot, mask=mask_d, other=0.0).to(_tl.float32)
            _tl.store(gu_base + t * stride_gut, g * (1.0 - f_t), mask=mask_d)
            _tl.store(gf_base + t * stride_gfout_t, g * (c_prev - u_t), mask=mask_d)
            g_carry = g * f_t
        if HAS_INIT_STATE:
            _tl.store(grad_init_ptr + pid_b * stride_gib + offs_d, g_carry, mask=mask_d)

    class _TritonSSRUScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u: torch.Tensor, f: torch.Tensor, init_state: Optional[torch.Tensor]):
            u_c = u.contiguous().float() if (u.dtype != torch.float32 or not u.is_contiguous()) else u
            f_c = f.contiguous().float() if (f.dtype != torch.float32 or not f.is_contiguous()) else f
            b, t, d = u_c.shape
            has_init = init_state is not None
            init_c = (
                (init_state.contiguous().float() if (init_state.dtype != torch.float32 or not init_state.is_contiguous()) else init_state)
                if has_init
                else u_c.new_empty(0)
            )
            out = torch.empty_like(u_c)
            final = torch.empty((b, d), dtype=torch.float32, device=u_c.device)
            block_d = 64
            grid = (b, _triton.cdiv(d, block_d))
            _ssru_scan_fwd_kernel[grid](
                u_c, f_c, init_c, out, final,
                t, d,
                u_c.stride(0), u_c.stride(1),
                f_c.stride(0), f_c.stride(1),
                init_c.stride(0) if has_init else 0,
                out.stride(0), out.stride(1),
                final.stride(0),
                HAS_INIT_STATE=has_init,
                BLOCK_D=block_d,
            )
            ctx.has_init = has_init
            ctx.save_for_backward(u_c, f_c, init_c, out)
            return out, final

        @staticmethod
        def backward(ctx, grad_out: Optional[torch.Tensor], grad_final: Optional[torch.Tensor]):
            u_c, f_c, init_c, out = ctx.saved_tensors
            b, t, d = u_c.shape
            has_init = ctx.has_init
            has_grad_state = grad_final is not None
            go_c = (
                (grad_out.contiguous().float() if (grad_out.dtype != torch.float32 or not grad_out.is_contiguous()) else grad_out)
                if grad_out is not None
                else torch.zeros_like(out)
            )
            gf_c = (
                (grad_final.contiguous().float() if (grad_final.dtype != torch.float32 or not grad_final.is_contiguous()) else grad_final)
                if has_grad_state
                else u_c.new_empty(0)
            )
            grad_u = torch.empty_like(u_c)
            grad_f = torch.empty_like(f_c)
            grad_init = torch.empty((b, d), dtype=torch.float32, device=u_c.device) if has_init else u_c.new_empty(0)
            block_d = 64
            grid = (b, _triton.cdiv(d, block_d))
            _ssru_scan_bwd_kernel[grid](
                u_c, f_c, init_c, out,
                go_c, gf_c,
                grad_u, grad_f, grad_init,
                t, d,
                u_c.stride(0), u_c.stride(1),
                f_c.stride(0), f_c.stride(1),
                init_c.stride(0) if has_init else 0,
                out.stride(0), out.stride(1),
                go_c.stride(0), go_c.stride(1),
                gf_c.stride(0) if has_grad_state else 0,
                grad_u.stride(0), grad_u.stride(1),
                grad_f.stride(0), grad_f.stride(1),
                grad_init.stride(0) if has_init else 0,
                HAS_INIT_STATE=has_init,
                HAS_GRAD_STATE=has_grad_state,
                BLOCK_D=block_d,
            )
            return grad_u, grad_f, (grad_init if has_init else None)

    def _triton_ssru_scan(
        u: torch.Tensor, f: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _TritonSSRUScan.apply(u, f, state)


def _parallel_ssru_scan(
    u: torch.Tensor,
    f: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized FP32 Hillis-Steele prefix scan for c_t = f_t * c_{t-1} + (1 - f_t) * u_t."""
    t = u.size(1)
    a = f
    b = (1.0 - f) * u
    if state is not None:
        b0 = b[:, :1] + f[:, :1] * state.unsqueeze(1)
        b = b0 if t == 1 else torch.cat((b0, b[:, 1:]), dim=1)
    step = 1
    while step < t:
        a_cur = a[:, step:]
        b = torch.cat((b[:, :step], a_cur * b[:, :-step] + b[:, step:]), dim=1)
        if (step << 1) < t:
            a = torch.cat((a[:, :step], a_cur * a[:, :-step]), dim=1)
        step <<= 1
    return b, b[:, -1]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_F_RMS_NORM:
            if x.dtype == torch.float32:
                return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)
            return F.rms_norm(x.float(), (x.size(-1),), None, self.eps).to(x.dtype) * self.weight
        xf = x if x.dtype == torch.float32 else x.float()
        norm = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        out = xf * norm
        return (out if x.dtype == torch.float32 else out.to(x.dtype)) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [>=T, D/2]
    t = x.size(2)
    # Rotate in FP32 even when the attention projections run under AMP.
    c = cos[:t]
    s = sin[:t]
    if c.dtype != torch.float32:
        c = c.float()
    if s.dtype != torch.float32:
        s = s.float()
    c = c[None, None]
    s = s[None, None]
    xf = x if x.dtype == torch.float32 else x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    if not torch.is_grad_enabled():
        out = torch.empty_like(xf)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
    else:
        out1 = x1 * c - x2 * s
        out2 = x1 * s + x2 * c
        out = torch.stack((out1, out2), dim=-1).flatten(-2)
    return out if out.dtype == x.dtype else out.to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


def normalize_qk(x: torch.Tensor) -> torch.Tensor:
    """Unit RMS per head bounds scaled dot products by sqrt(head_dim)."""
    if _HAS_F_RMS_NORM:
        if x.dtype == torch.float32:
            return F.rms_norm(x, (x.size(-1),), None, 1e-6)
        return F.rms_norm(x.float(), (x.size(-1),), None, 1e-6).to(x.dtype)
    xf = x if x.dtype == torch.float32 else x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
    return out if x.dtype == torch.float32 else out.to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = True, qk_norm: bool = False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.qk_norm = qk_norm
        self.register_parameter("addr_scale", None)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t_q, d = q_in.shape
        q_proj_out = self.q_proj(q_in)
        if t_q == 1:
            q = q_proj_out.view(b, self.n_heads, 1, self.head_dim)
        else:
            q = q_proj_out.view(b, t_q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = normalize_qk(q)
            if self.addr_scale is not None:
                # Scale Q only: cached K/V remain independent of temperature.
                gain = self.addr_scale.clamp(0.25, 4.0)
                if gain.dtype != q.dtype:
                    gain = gain.to(q.dtype)
                q = q * gain[None, :, None, None]

        if cached_kv is not None:
            k, v = cached_kv
        else:
            src = q_in if kv_in is None else kv_in
            k, v = self.project_kv(src)
            if self.use_rope and rope is not None:
                cos, sin = rope
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.reshape(b, 1, d) if t_q == 1 else out.transpose(1, 2).contiguous().view(b, t_q, d)
        return self.o_proj(out)

    def project_kv(self, kv_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t_k, _ = kv_in.shape
        k = self.k_proj(kv_in).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            k = normalize_qk(k)
        v = self.v_proj(kv_in).view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v


class ThinEncoderLayer(nn.Module):
    """Pre-RMSNorm + RoPE Multi-Head Attention + SwiGLU FFN with DeepNorm residual scaling."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, res_scale: float = 1.0, dropout: float = 0.0,
                 qk_norm: bool = False, use_internal_norms: bool = True):
        super().__init__()
        self.norm1 = RMSNorm(d_model) if use_internal_norms else None
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True, qk_norm=qk_norm)
        self.norm2 = RMSNorm(d_model) if use_internal_norms else None
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)
        self.res_scale = res_scale

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
        norm1: Optional[nn.Module] = None,
        norm2: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        n1 = self.norm1 if norm1 is None else norm1
        n2 = self.norm2 if norm2 is None else norm2
        assert n1 is not None and n2 is not None, "Encoder layer norms must be provided"
        x = torch.add(x, self.attn(n1(x), key_padding_mask=src_mask, rope=rope), alpha=self.res_scale)
        x = torch.add(x, self.ffn(n2(x)), alpha=self.res_scale)
        return x


def bound_ssru_update(u: torch.Tensor) -> torch.Tensor:
    if _HAS_F_RMS_NORM:
        if u.dtype == torch.float32:
            return F.rms_norm(u, (u.size(-1),), None, 1.0)
        return F.rms_norm(u.float(), (u.size(-1),), None, 1.0).to(u.dtype)
    uf = u if u.dtype == torch.float32 else u.float()
    out = uf * torch.rsqrt(1.0 + uf.square().mean(dim=-1, keepdim=True))
    return out if u.dtype == torch.float32 else out.to(u.dtype)


class SSRU(nn.Module):
    """
    Simpler Simple Recurrent Unit (Bergamot / Marian style).
    Replaces decoder masked self-attention with fast elementwise recurrence:
      f_t = sigmoid(W_f x_t + b_f)
      c_t = f_t * c_{t-1} + (1 - f_t) * (W_u x_t)
    """

    def __init__(self, d_model: int, soft_bound: bool = True):
        super().__init__()
        self.soft_bound = soft_bound
        self.proj = nn.Linear(d_model, d_model * 2, bias=True)
        nn.init.constant_(self.proj.bias[d_model:], 1.0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        # Keep the GEMM eligible for AMP. Sigmoid, 1-f and the recurrent
        # state need FP32 even when an incoming cached state is half precision.
        proj = self.proj(x)
        if proj.dtype != torch.float32:
            proj = proj.float()
        u, f_logits = proj.chunk(2, dim=-1)
        if self.soft_bound:
            u = bound_ssru_update(u)
        f = torch.sigmoid(f_logits)

        if t == 1:
            u0 = u[:, 0]
            f0 = f[:, 0]
            if state is None:
                c = (1.0 - f0) * u0
            else:
                c_prev = state if state.dtype == torch.float32 else state.float()
                c = torch.lerp(u0, c_prev, f0)
            out = c.unsqueeze(1)
            return (out if out.dtype == x.dtype else out.to(x.dtype)), c

        c_prev = None if state is None else (state if state.dtype == torch.float32 else state.float())
        if u.is_cuda and _TRITON_SCAN_AVAILABLE:
            outs, c = _triton_ssru_scan(u, f, c_prev)
        else:
            outs, c = _parallel_ssru_scan(u, f, c_prev)
        return (outs if outs.dtype == x.dtype else outs.to(x.dtype)), c


class SSRUDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0, qk_norm: bool = False,
                 soft_bound: bool = True, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = res_scale
        self.norm1 = RMSNorm(d_model)
        self.ssru = SSRU(d_model, soft_bound)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False, qk_norm=qk_norm)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        ssru_state: Optional[torch.Tensor] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r, new_state = self.ssru(self.norm1(x), state=ssru_state)
        x = torch.add(x, r, alpha=self.res_scale)
        cross = self.cross_attn(self.norm2(x), kv_in=enc_out, key_padding_mask=src_mask, cached_kv=cached_kv)
        x = torch.add(x, cross, alpha=self.res_scale)
        x = torch.add(x, self.ffn(self.norm3(x)), alpha=self.res_scale)
        return x, new_state


# ---------------------------------------------------------------------------
# 3. Configuration & Full Model (`NMTConfig`, `DeepThinNMT`)
# ---------------------------------------------------------------------------

VALID_DECODER_TYPES = ("ssru", "ctc", "ctc_refine")


@dataclass
class NMTConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 512
    enc_layers: int = 10
    dec_layers: int = 1
    decoder_type: str = "ssru"  # "ssru" | "ctc" | "ctc_refine"
    share_enc_layers: bool = False  # Share weights every 2 encoder layers
    ctc_upsample: int = 2
    ctc_refine_layers: int = 1  # Step-2 refinement bidirectional layer count for "ctc_refine"
    ctc_refine_topk: int = 4  # Top-k soft probability feedback for "ctc_refine" (1 = hard argmax)
    max_len: int = 256
    dropout: float = 0.05
    pad_id: int = 0  # Also CTC blank_id for "ctc" / "ctc_refine"
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    rope_base: float = 10000.0
    qk_norm: bool = False  # Checkpoints predating QK normalization use unnormalized attention.
    qat_per_token: bool = True
    ssru_soft_bound: bool = True
    decoder_res_scale: bool = True
    rms_tied_head: bool = True
    learnable_qk: bool = True
    depth_scaled_init: bool = True
    unshared_enc_norms: bool = True

    def __post_init__(self) -> None:
        if self.decoder_type not in VALID_DECODER_TYPES:
            raise ValueError(f"Unknown decoder_type '{self.decoder_type}', expected one of {VALID_DECODER_TYPES}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.enc_layers < 1 or self.dec_layers < 1:
            raise ValueError("enc_layers and dec_layers must be >= 1")
        if self.ctc_upsample < 1:
            raise ValueError("ctc_upsample must be >= 1")
        if self.ctc_refine_topk < 1:
            raise ValueError("ctc_refine_topk must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NMTConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        # Missing flags identify checkpoints with the original equations and parameter set.
        for name in (
            "qat_per_token", "ssru_soft_bound", "decoder_res_scale", "rms_tied_head",
            "learnable_qk", "depth_scaled_init", "unshared_enc_norms",
        ):
            filtered.setdefault(name, False)
        return cls(**filtered)


class DeepThinNMT(nn.Module):
    def __init__(self, cfg: NMTConfig):
        super().__init__()
        self.cfg = cfg
        self.qat_enabled = False
        self.qat_quantize_activations = True

        # Tied-embedding safe initialization (keeps initial logits O(1))
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[cfg.pad_id].zero_()

        # DeepNorm-style residual scaling for stable deep-thin encoder training
        res_scale = 1.0 / math.sqrt(2.0 * cfg.enc_layers)
        num_unique_enc = (cfg.enc_layers + 1) // 2 if cfg.share_enc_layers else cfg.enc_layers
        use_unshared_norms = cfg.share_enc_layers and cfg.unshared_enc_norms
        self.encoder_layers = nn.ModuleList([
            ThinEncoderLayer(
                cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=res_scale, dropout=cfg.dropout,
                qk_norm=cfg.qk_norm, use_internal_norms=not use_unshared_norms,
            )
            for _ in range(num_unique_enc)
        ])
        self.encoder_norms: Optional[nn.ModuleList] = (
            nn.ModuleList([
                nn.ModuleList([RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)])
                for _ in range(cfg.enc_layers)
            ])
            if use_unshared_norms
            else None
        )
        self.enc_norm = RMSNorm(cfg.d_model)

        # Switchable Decoder
        if cfg.decoder_type == "ssru":
            self.decoder_layers = nn.ModuleList([
                SSRUDecoderLayer(
                    cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout, qk_norm=cfg.qk_norm,
                    soft_bound=cfg.ssru_soft_bound,
                    res_scale=(3 * cfg.dec_layers) ** -0.5 if cfg.decoder_res_scale else 1.0,
                )
                for _ in range(cfg.dec_layers)
            ])
        elif cfg.decoder_type == "ctc":
            self.ctc_upsample_proj = nn.Linear(cfg.d_model, cfg.d_model * cfg.ctc_upsample, bias=False)
            self.ctc_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout, qk_norm=cfg.qk_norm)
                for _ in range(cfg.dec_layers)
            ])
        elif cfg.decoder_type == "ctc_refine":
            # Step 1: Upsample + lightweight bidirectional CTC draft
            self.ctc_upsample_proj = nn.Linear(cfg.d_model, cfg.d_model * cfg.ctc_upsample, bias=False)
            self.ctc_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout, qk_norm=cfg.qk_norm)
                for _ in range(cfg.dec_layers)
            ])
            # Step 2: Feedback Step 1 draft embeddings + lightweight bidirectional refinement
            self.refine_fuse = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.refine_layers = nn.ModuleList([
                ThinEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, res_scale=1.0, dropout=cfg.dropout, qk_norm=cfg.qk_norm)
                for _ in range(cfg.ctc_refine_layers)
            ])
            self.refine_norm = RMSNorm(cfg.d_model)
        else:
            raise ValueError(f"Unknown decoder_type: {cfg.decoder_type}")

        self.dec_norm = RMSNorm(cfg.d_model)

        # Tied output projection (tied-embeddings-all)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.logit_scale = nn.Parameter(torch.ones(())) if cfg.rms_tied_head else None
        if cfg.qk_norm and cfg.learnable_qk:
            for module in self.modules():
                if isinstance(module, MultiHeadAttention):
                    module.addr_scale = nn.Parameter(torch.ones(module.n_heads))

        if cfg.depth_scaled_init:
            with torch.no_grad():
                enc_out_scale = (2.0 * cfg.enc_layers) ** -0.5
                for layer in self.encoder_layers:
                    layer.attn.o_proj.weight.mul_(enc_out_scale)
                    layer.ffn.w_down.weight.mul_(enc_out_scale)
                if cfg.decoder_type == "ssru":
                    dec_out_scale = (3.0 * cfg.dec_layers) ** -0.5
                    for layer in self.decoder_layers:
                        layer.ssru.proj.weight.mul_(dec_out_scale)
                        layer.cross_attn.o_proj.weight.mul_(dec_out_scale)
                        layer.ffn.w_down.weight.mul_(dec_out_scale)
                elif cfg.decoder_type in ("ctc", "ctc_refine"):
                    ctc_out_scale = (2.0 * cfg.dec_layers) ** -0.5
                    for layer in self.ctc_layers:
                        layer.attn.o_proj.weight.mul_(ctc_out_scale)
                        layer.ffn.w_down.weight.mul_(ctc_out_scale)
                    if cfg.decoder_type == "ctc_refine":
                        refine_out_scale = (2.0 * cfg.ctc_refine_layers) ** -0.5
                        for layer in self.refine_layers:
                            layer.attn.o_proj.weight.mul_(refine_out_scale)
                            layer.ffn.w_down.weight.mul_(refine_out_scale)

        # RoPE cache sized for upsampled sequences
        rope_len = cfg.max_len * max(1, cfg.ctc_upsample)
        cos, sin = precompute_rope_cache(rope_len, cfg.d_model // cfg.n_heads, base=cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def enable_qat(self, enabled: bool = True, quantize_activations: bool = True) -> int:
        """Enable or disable Weight + Activation INT8/quint8 fake quantization (STE) on all Linear layers."""
        n_layers = set_module_qat(self, enabled=enabled, quantize_activations=quantize_activations)
        for module in self.modules():
            if isinstance(module, QATLinear):
                module.per_token = self.cfg.qat_per_token
        # Re-verify tied embedding pointer remains intact
        assert self.lm_head.weight is self.embed.weight, "Weight tying broken after QAT wrapping!"
        self.qat_enabled = enabled
        self.qat_quantize_activations = quantize_activations
        return n_layers

    def unwrap_qat(self) -> int:
        """Replace all `QATLinear` wrappers with plain `nn.Linear`, preserving tied weights."""
        n_layers = unwrap_qat_modules(self)
        assert self.lm_head.weight is self.embed.weight, "Weight tying broken after QAT unwrapping!"
        self.qat_enabled = False
        return n_layers

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(0) or self.rope_cos.dtype != torch.float32:
            cos, sin = precompute_rope_cache(
                max(seq_len, self.rope_cos.size(0)),
                self.cfg.d_model // self.cfg.n_heads,
                base=self.cfg.rope_base,
                device=device,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos, self.rope_sin

    def encode(self, src_ids: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(src_ids)
        rope = self._get_rope(src_ids.size(1), src_ids.device)
        # Key masking alone leaves padded queries active. Keep them out of
        # subsequent layers' batch-wide activation quantization ranges.
        padding = ~src_mask.unsqueeze(-1) if src_mask is not None else None
        if padding is not None:
            x = x.masked_fill(padding, 0)
        for i in range(self.cfg.enc_layers):
            layer = self.encoder_layers[i // 2 if self.cfg.share_enc_layers else i]
            if self.encoder_norms is not None:
                n1, n2 = self.encoder_norms[i]
                x = layer(x, src_mask=src_mask, rope=rope, norm1=n1, norm2=n2)
            else:
                x = layer(x, src_mask=src_mask, rope=rope)
            if padding is not None:
                x = x.masked_fill(padding, 0)
        return self.enc_norm(x)

    def output_scales(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """RMS(E) / sqrt(d) is row L2 normalization. Keep the zero blank row trainable."""
        if self.logit_scale is None:
            return None
        norm = torch.linalg.vector_norm(weight.float(), dim=-1)
        return self.logit_scale.float() / norm.masked_fill(norm == 0, 1.0)

    def project_logits(self, h: torch.Tensor, scales: Optional[torch.Tensor] = None) -> torch.Tensor:
        # h already passed through dec_norm or refine_norm. Retain the actual Linear
        # call for QAT, dynamic INT8 packing and static activation calibration hooks.
        logits = self.lm_head(h)
        if self.logit_scale is None:
            return logits
        if scales is None:
            scales = self.output_scales(self.embed.weight)
        return logits * (scales if scales.dtype == logits.dtype else scales.to(logits.dtype))

    def forward_ssru(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        x = self.embed(tgt_in_ids)
        for layer in self.decoder_layers:
            x, _ = layer(x, enc_out, src_mask=src_mask)
        return self.project_logits(self.dec_norm(x))

    def _ctc_step1_hidden(
        self,
        enc_out: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, d = enc_out.shape
        up = self.ctc_upsample_proj(enc_out).view(b, t * self.cfg.ctc_upsample, d)
        up_mask = None
        if src_mask is not None:
            up_mask = src_mask.repeat_interleave(self.cfg.ctc_upsample, dim=1)
        rope = self._get_rope(up.size(1), up.device)
        for layer in self.ctc_layers:
            up = layer(up, src_mask=up_mask, rope=rope)
        h1 = self.dec_norm(up)
        return h1, up_mask

    def _ctc_step1(
        self,
        enc_out: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h1, up_mask = self._ctc_step1_hidden(enc_out, src_mask=src_mask)
        logits1 = self.project_logits(h1)
        return h1, logits1, up_mask

    def forward_ctc(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        _, logits1, _ = self._ctc_step1(enc_out, src_mask=src_mask)
        return logits1

    def _ctc_refine_feedback_emb(
        self,
        logits1: torch.Tensor,
        shortlist_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute Step-1 -> Step-2 feedback embeddings (Variant B-det: Top-k soft probability
        weighted embedding feedback with detached Step-1 logits).

        Detaching `logits1` prevents Step-2 gradients from corrupting Step-1 CTC alignment.
        When `shortlist_w` is provided, gathers directly from the cache-hot shortlist weights.
        """
        logits = logits1.detach()
        k = min(self.cfg.ctc_refine_topk, logits.size(-1))
        if k == 1:
            idx = logits.argmax(dim=-1)
            return F.embedding(idx, shortlist_w) if shortlist_w is not None else self.embed(idx)

        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        probs = F.softmax(top_vals, dim=-1)
        embs = F.embedding(top_idx, shortlist_w) if shortlist_w is not None else self.embed(top_idx)
        return (probs.unsqueeze(-1) * embs).sum(dim=-2).to(embs.dtype)

    def forward_ctc_refine(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        2-step parallel CTC refinement forward pass.
        Returns `(logits_step1, logits_step2)` for joint CTC + Refine CTC optimization.
        """
        enc_out = self.encode(src_ids, src_mask=src_mask)
        h1, logits1, up_mask = self._ctc_step1(enc_out, src_mask=src_mask)

        # Step 1 detached Top-k soft probability feedback into Step 2 refinement
        draft_emb = self._ctc_refine_feedback_emb(logits1)
        h2 = self.refine_fuse(torch.cat([h1, draft_emb], dim=-1))

        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=up_mask, rope=rope)
        logits2 = self.project_logits(self.refine_norm(h2))
        return logits1, logits2

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ):
        if self.cfg.decoder_type == "ssru":
            if tgt_in_ids is None:
                raise ValueError("tgt_in_ids is required when decoder_type == 'ssru'")
            return self.forward_ssru(src_ids, tgt_in_ids, src_mask=src_mask)
        if self.cfg.decoder_type == "ctc":
            return self.forward_ctc(src_ids, src_mask=src_mask)
        if self.cfg.decoder_type == "ctc_refine":
            return self.forward_ctc_refine(src_ids, src_mask=src_mask)
        raise ValueError(f"Unsupported decoder_type: {self.cfg.decoder_type}")

    @staticmethod
    def ctc_collapse(raw_ids: List[int], blank_id: int = 0) -> List[int]:
        collapsed: List[int] = []
        prev = -1
        for tok in raw_ids:
            if tok != prev and tok != blank_id:
                collapsed.append(tok)
            prev = tok
        return collapsed

    def _prepare_shortlist(
        self,
        shortlist_ids: Optional[torch.Tensor],
        ensure_blank: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Prepare sentence-level lexical shortlist token IDs and gathered tied output weights.
        When `ensure_blank=True` (for `ctc` and `ctc_refine`), prepends `self.cfg.pad_id`
        (the CTC blank ID) if it is absent so CTC can always emit blanks.
        """
        if shortlist_ids is None:
            return None, None
        sl_ids = shortlist_ids.reshape(-1).to(device=self.embed.weight.device, dtype=torch.long)
        if ensure_blank:
            blank_id = int(self.cfg.pad_id)
            if not bool((sl_ids == blank_id).any().item()):
                blank_t = torch.tensor([blank_id], device=sl_ids.device, dtype=sl_ids.dtype)
                sl_ids = torch.cat([blank_t, sl_ids], dim=0)
        sl_w = self.embed.weight.index_select(0, sl_ids)
        scales = self.output_scales(sl_w)
        if self.qat_enabled:
            sl_w = fake_quant_per_channel_int8(sl_w)
        if scales is not None:
            sl_w = sl_w * scales.to(sl_w.dtype).unsqueeze(1)
        return sl_ids, sl_w

    def _shortlist_logits(self, h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled and self.qat_quantize_activations and self.cfg.qat_per_token:
            h = fake_quant_activation_quint8(h)
        return F.linear(h, weight)

    @torch.inference_mode()
    def translate_ssru_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 64,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        """Batch=1 fast greedy decoding with cached encoder K/V and optional lexical shortlist."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        cached_kvs = [layer.cross_attn.project_kv(enc_out) for layer in self.decoder_layers]
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        states: List[Optional[torch.Tensor]] = [None] * len(self.decoder_layers)
        cur = torch.tensor([[self.cfg.bos_id]], device=src_ids.device, dtype=torch.long)
        out_tokens: List[int] = []

        sl_ids, sl_w = self._prepare_shortlist(shortlist_ids, ensure_blank=False)
        scales = self.output_scales(self.embed.weight) if sl_w is None else None
        if scales is not None and scales.dtype != self.embed.weight.dtype:
            scales = scales.to(self.embed.weight.dtype)

        for _ in range(max_new_tokens):
            x = self.embed(cur)
            for i, layer in enumerate(self.decoder_layers):
                x, states[i] = layer(x, enc_out, src_mask=None, ssru_state=states[i], cached_kv=cached_kvs[i])
            h = self.dec_norm(x)[:, 0]  # [1, D]
            if sl_w is not None and sl_ids is not None:
                logits = self._shortlist_logits(h, sl_w)
                next_id = int(sl_ids[logits.argmax(dim=-1).item()].item())
            else:
                logits = self.project_logits(h, scales)
                next_id = int(logits.argmax(dim=-1).item())
            if next_id == self.cfg.eos_id:
                break
            out_tokens.append(next_id)
            cur[0, 0] = next_id

        t_dec = time.perf_counter() - t1
        return out_tokens, t_enc, t_dec

    @torch.inference_mode()
    def translate_ctc_greedy(
        self,
        src_ids: torch.Tensor,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        """Batch=1 1-step parallel CTC decoding with optional sentence-level lexical shortlist."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        sl_ids, sl_w = self._prepare_shortlist(shortlist_ids, ensure_blank=True)
        h1, _ = self._ctc_step1_hidden(enc_out, src_mask=None)
        if sl_w is not None and sl_ids is not None:
            logits = self._shortlist_logits(h1, sl_w)
            raw_ids = sl_ids[logits.argmax(dim=-1)[0]].tolist()
        else:
            logits = self.project_logits(h1)
            raw_ids = logits.argmax(dim=-1)[0].tolist()
        collapsed = self.ctc_collapse(raw_ids, blank_id=self.cfg.pad_id)
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec

    @torch.inference_mode()
    def translate_ctc_refine_greedy(
        self,
        src_ids: torch.Tensor,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        """Batch=1 2-step parallel CTC + refinement decoding with optional sentence-level lexical shortlist."""
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        sl_ids, sl_w = self._prepare_shortlist(shortlist_ids, ensure_blank=True)
        h1, _ = self._ctc_step1_hidden(enc_out, src_mask=None)
        if sl_w is not None and sl_ids is not None:
            logits1 = self._shortlist_logits(h1, sl_w)
            # The feedback path consumes input embeddings, not normalized output rows.
            feedback = self.embed(sl_ids) if self.cfg.rms_tied_head or self.cfg.qat_per_token else sl_w
            draft_emb = self._ctc_refine_feedback_emb(logits1, shortlist_w=feedback)
        else:
            logits1 = self.project_logits(h1)
            draft_emb = self._ctc_refine_feedback_emb(logits1)
        h2 = self.refine_fuse(torch.cat([h1, draft_emb], dim=-1))
        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)

        h2_norm = self.refine_norm(h2)
        if sl_w is not None and sl_ids is not None:
            logits2 = self._shortlist_logits(h2_norm, sl_w)
            raw_ids = sl_ids[logits2.argmax(dim=-1)[0]].tolist()
        else:
            logits2 = self.project_logits(h2_norm)
            raw_ids = logits2.argmax(dim=-1)[0].tolist()
        collapsed = self.ctc_collapse(raw_ids, blank_id=self.cfg.pad_id)
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec

    @torch.inference_mode()
    def translate_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 64,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float]:
        if self.cfg.decoder_type == "ssru":
            return self.translate_ssru_greedy(src_ids, max_new_tokens=max_new_tokens, shortlist_ids=shortlist_ids)
        if self.cfg.decoder_type == "ctc":
            return self.translate_ctc_greedy(src_ids, shortlist_ids=shortlist_ids)
        if self.cfg.decoder_type == "ctc_refine":
            return self.translate_ctc_refine_greedy(src_ids, shortlist_ids=shortlist_ids)
        raise ValueError(f"Unsupported decoder_type: {self.cfg.decoder_type}")


# ---------------------------------------------------------------------------
# 4. Parameter Accounting & Footprint Utilities
# ---------------------------------------------------------------------------

def count_unique_parameters(model: nn.Module) -> int:
    """Count unique parameters (deduplicated by object id for tied/shared weights)."""
    return sum({id(p): p.numel() for p in model.parameters()}.values())


def count_component_parameters(model: DeepThinNMT) -> Dict[str, int]:
    """Count unique parameters split into embed, encoder, and decoder components."""
    embed_seen = {id(p): p.numel() for p in model.embed.parameters()}
    enc_seen: Dict[int, int] = {}
    for module in (model.encoder_layers, model.encoder_norms, model.enc_norm):
        if module is None:
            continue
        for p in module.parameters():
            pid = id(p)
            if pid not in embed_seen:
                enc_seen[pid] = p.numel()
    dec_seen: Dict[int, int] = {}
    for p in model.parameters():
        pid = id(p)
        if pid not in embed_seen and pid not in enc_seen:
            dec_seen[pid] = p.numel()
    return {
        "embed_params": sum(embed_seen.values()),
        "enc_params": sum(enc_seen.values()),
        "dec_params": sum(dec_seen.values()),
    }


def estimate_model_size(model: nn.Module) -> Dict[str, float]:
    n_params = count_unique_parameters(model)
    info: Dict[str, float] = {
        "unique_params": n_params,
        "fp32_mb": n_params * 4.0 / (1024 ** 2),
        "fp16_mb": n_params * 2.0 / (1024 ** 2),
        "int8_mb": n_params * 1.0 / (1024 ** 2),
    }
    if isinstance(model, DeepThinNMT):
        info.update(count_component_parameters(model))
    return info
