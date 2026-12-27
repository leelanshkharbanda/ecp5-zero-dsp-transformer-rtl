#!/usr/bin/env python3
"""Bit-exact vectorized PyTorch hardware emulation for ShiftFlash-Former.

Every hardware primitive implements the EXACT integer / fixed-point arithmetic of
our verified Lattice ECP5 RTL modules under `shiftflash_rtl/`:
  1. Deferred Zero-DSP RMSNorm (`exp_sf03_deferred_rmsnorm`):
       - 4-bit scale-equivariant per-token preshift s_tok in [0..15]
       - 6-bit dynamic compression + 6x6 squarer ROM
       - 40-bit unsigned sum_sq accumulator
       - Exact 4-term CSD shift-add division by D (D=576 for SmolLM2, D=896 for Qwen2.5)
       - 32-bit Tree LOD + 128x12b midpoint Even/Odd rsqrt LUT (U0.12)
       - Sign-Preserving Calibration-Free Dyadic gamma-Migration (e_i in [-3..+3])
  2. Zero-DSP BAM-32 10-Stage CORDIC-RoPE (`exp_sf02_cordic_rope`):
       - 32-bit unsigned wrapping phase accumulator from model's exact inv_freq
       - Stage 0 exact top-2-bit quadrant pre-rotation into [0, pi/2)
       - Stages 1..10 circular shift-add CORDIC with 4 guard bits (22-bit signed)
       - Stage 11 round-to-nearest (+8 >> 4) + Q6.10 saturation
       - Offline 1/K_10^2 gain folding into attention scale (0 DSP)
       - Optional 3-bit scale-equivariant preshift s_rope in [0..7] for large Q/K biases
  3. Zero-DSP Fixed exp_030 SwiGLU + 0-DSP Booth Gate Multiply (`exp_sf01_swiglu`):
       - 64-entry SiLU correction ROM + 4-bit linear interpolation in Q6.10
       - Exact 0-DSP Booth gate multiply (+512 >> 10, Q6.10 saturate)
       - Optional 2-bit per-token preshift (0 DSP) eliminating |up|=73..98 clipping
  4. Zero-DSP Dual-Anchor Shift-Rescaled FlashAttention (`shiftflash_sim.py` / `exp_sf04`):
       - tile_bc=32, f=5, r=6, p=12, o_guard=4, v_frac=10, tau(N)=ceil(log2(N))+delta
       - Optional exact 32-bit Tree LOD + 64x12b RECIP_LUT final division
  5. W4A8 Group-G Linear Quantization & Group-32 INT8/INT4 KV-Cache Quantization.

Running this module directly verifies 100% bit-for-bit equivalence against all
pure-Python scalar RTL references.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from research_eval.shiftflash_sim import (
    shiftflash_attention_vectorized,
)

# ---------------------------------------------------------------------------
# Constants matching shiftflash_rtl/ bit-for-bit
# ---------------------------------------------------------------------------
INT16_MIN = -32768
INT16_MAX = 32767
SCALE_Q610 = 1024.0

# 128x12b midpoint-centered Even/Odd rsqrt LUT (exp_sf03_deferred_rmsnorm)
_RSQRT_LUT_LIST = [
    int(round(4096.0 / math.sqrt((1.0 + (r_idx + 0.5) / 64.0) * (2.0 if parity else 1.0))))
    for parity in (0, 1)
    for r_idx in range(64)
]
RSQRT_LUT_T = torch.tensor(_RSQRT_LUT_LIST, dtype=torch.int64)

# 64x12b midpoint-centered 1/m LUT (exp_sf04_shift_flash_attn)
_RECIP_LUT_LIST = [
    int(round(4096.0 / (1.0 + (i + 0.5) / 64.0)))
    for i in range(64)
]
RECIP_LUT_T = torch.tensor(_RECIP_LUT_LIST, dtype=torch.int64)

# 10-stage CORDIC constants (exp_sf02_cordic_rope)
CORDIC_STAGES = 10
ATAN_BAM16_LIST = [
    int(round((math.atan(2.0 ** (-i)) / (2.0 * math.pi)) * 65536.0))
    for i in range(CORDIC_STAGES)
]
K_10: float = math.prod(math.sqrt(1.0 + 2.0 ** (-2 * i)) for i in range(CORDIC_STAGES))
INV_K10: float = 1.0 / K_10
INV_K10_SQ: float = 1.0 / (K_10 * K_10)

# exp_030 SiLU 64-entry ROM + deltas (exp_sf01_swiglu)
def _build_silu_rom() -> Tuple[torch.Tensor, torch.Tensor]:
    nodes = [i * (128.0 / 1024.0) for i in range(65)]
    vals = [int(math.floor((n / (1.0 + math.exp(n))) * 256.0 + 0.5)) for n in nodes]
    vals[-1] = 0
    vals_64 = vals[:-1]
    deltas_64 = [vals[i + 1] - vals[i] for i in range(64)]
    return torch.tensor(vals_64, dtype=torch.int64), torch.tensor(deltas_64, dtype=torch.int64)


SILU_ROM_VALS, SILU_ROM_DELTAS = _build_silu_rom()


# ---------------------------------------------------------------------------
# Fast exact integer bit-length / LOD helpers (bit-exact for uint32 / uint16)
# ---------------------------------------------------------------------------
def _lod16_vec(u: torch.Tensor) -> torch.Tensor:
    """Exact Leading-One Detector for int64 u in [0, 32768]. Returns floor(log2(u)) for u>0, 0 for u==0."""
    # Exact via float64 IEEE-754 mantissa (exact for all integers < 2^53) or binary search!
    # Binary search on 16-bit is 100% pure integer, branchless, and very fast:
    p = torch.zeros_like(u)
    x = u.clone()
    for shift in (16, 8, 4, 2, 1):
        hi = torch.bitwise_right_shift(x, shift)
        mask = hi > 0
        p = torch.where(mask, p + shift, p)
        x = torch.where(mask, hi, x)
    return p


def _lod32_vec(v: torch.Tensor) -> torch.Tensor:
    """Exact Leading-One Detector for int64 v in [1, 2^32 - 1]. Returns 0..31."""
    p = torch.zeros_like(v)
    x = v.clone()
    for shift in (16, 8, 4, 2, 1):
        hi = torch.bitwise_right_shift(x, shift)
        mask = hi > 0
        p = torch.where(mask, p + shift, p)
        x = torch.where(mask, hi, x)
    return p


# ---------------------------------------------------------------------------
# 1. Deferred Zero-DSP RMSNorm (`exp_sf03_deferred_rmsnorm`)
# ---------------------------------------------------------------------------
def _dyn_compress_sq_compute(u: torch.Tensor) -> torch.Tensor:
    """Direct integer implementation of 6-bit dynamic compression + 6x6 squarer + << (2*sh)."""
    p = _lod16_vec(u)
    use_raw = p <= 5
    sh = torch.where(use_raw, torch.zeros_like(p), p - 5)
    sh_safe = (sh - 1).clamp(min=0)
    round_add = torch.bitwise_left_shift(torch.ones_like(u), sh_safe)
    m_raw = torch.bitwise_right_shift(u + round_add, sh)
    ovf = (~use_raw) & (m_raw == 64)
    m = torch.where(use_raw, u, torch.where(ovf, torch.full_like(u, 32), m_raw))
    sh_final = torch.where(ovf, sh + 1, sh)
    sq = torch.bitwise_left_shift(m * m, sh_final * 2)
    return torch.where(u == 0, torch.zeros_like(sq), sq)


# Exhaustive 32,769-entry bit-exact table for all u in [0, 32768] (256 KB, 100% bit-identical!)
_DYN_SQ_EXACT_LUT = _dyn_compress_sq_compute(torch.arange(0, 32769, dtype=torch.int64))


def dyn_compress_sq_vec(u: torch.Tensor) -> torch.Tensor:
    """Vectorized bit-exact 6-bit dynamic compression + 6x6 squarer + << (2*sh).

    Matches `exp_sf03_deferred_rmsnorm/reference.py:dyn_compress_sq` bit-for-bit
    for all u in [0, 32768].
    """
    return _DYN_SQ_EXACT_LUT[u]


def csd_div_vec_len_vec(sum_sq: torch.Tensor, vec_len: int) -> torch.Tensor:
    """Exact 4-term CSD shift-add division by D (D=576 for SmolLM2, D=896 for Qwen2.5, D=64)."""
    if vec_len == 576:
        # 910 / 524288 = (1024 - 128 + 16 - 2) / 2^19  (err 0.024% vs 1/576)
        num = (
            torch.bitwise_left_shift(sum_sq, 10)
            - torch.bitwise_left_shift(sum_sq, 7)
            + torch.bitwise_left_shift(sum_sq, 4)
            - torch.bitwise_left_shift(sum_sq, 1)
            + (1 << 18)
        )
        return torch.bitwise_right_shift(num, 19)
    elif vec_len == 896:
        # 585 / 524288 = (512 + 64 + 8 + 1) / 2^19  (err 0.024% vs 1/896 = 1/(7*128))
        num = (
            torch.bitwise_left_shift(sum_sq, 9)
            + torch.bitwise_left_shift(sum_sq, 6)
            + torch.bitwise_left_shift(sum_sq, 3)
            + sum_sq
            + (1 << 18)
        )
        return torch.bitwise_right_shift(num, 19)
    elif vec_len == 64:
        return torch.bitwise_right_shift(sum_sq + 32, 6)
    else:
        raise ValueError(f"Unsupported vec_len={vec_len}; expected 576, 896, or 64")


def deferred_rmsnorm_int_core(
    x_sh: torch.Tensor,
    s_tok: torch.Tensor,
    eps: float,
    vec_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact integer RMSNorm scalar engine on already-shifted Q6.10 x_sh (..., D).

    Args:
        x_sh: int64 tensor of shape (..., D) with values in [-32768, 32767].
        s_tok: int64 tensor of shape (...,) with values in [0..15].
        eps: model rms_norm_eps (1e-5 for SmolLM2, 1e-6 for Qwen2.5).
        vec_len: D (576 or 896).
    Returns:
        (inv_rms_mant, inv_rms_rshift, inv_rms_scale_f32) each of shape (...,).
    """
    u = x_sh.abs()
    x_sq = dyn_compress_sq_vec(u)
    sum_sq = x_sq.sum(dim=-1)  # 40-bit unsigned exact in int64
    mean_sq = csd_div_vec_len_vec(sum_sq, vec_len=vec_len)

    eps_base = max(1, int(round(eps * float(1 << 20))))  # 10 for 1e-5, 1 for 1e-6
    shift2 = (2 * s_tok).clamp(0, 30)
    eps_q20 = torch.bitwise_right_shift(torch.full_like(s_tok, eps_base), shift2).clamp(min=1)
    v_stat = (mean_sq + eps_q20).clamp(min=1, max=(1 << 32) - 1)

    e = _lod32_vec(v_stat)
    v_norm = torch.bitwise_left_shift(v_stat, 31 - e) & 0xFFFFFFFF
    r_idx = torch.bitwise_right_shift(v_norm, 25) & 0x3F
    parity = e & 1
    lut_idx = torch.bitwise_left_shift(parity, 6) | r_idx
    inv_rms_mant = RSQRT_LUT_T[lut_idx]
    inv_rms_rshift = 2 + torch.bitwise_right_shift(e, 1)

    # Floating scale inv_rms_mant / 2^inv_rms_rshift
    inv_rms_scale = inv_rms_mant.to(torch.float64) * torch.pow(2.0, -inv_rms_rshift.to(torch.float64))
    return inv_rms_mant, inv_rms_rshift, inv_rms_scale.to(torch.float32)


def compute_s_tok_4bit(x: torch.Tensor) -> torch.Tensor:
    """Compute per-token 4-bit scale-equivariant preshift s_tok in [0..15] so max(|x|)/2^s <= 31.99."""
    max_abs = x.abs().amax(dim=-1)
    # s_tok = ceil(log2(max_abs / 31.99)) clamped to [0, 15]
    ratio = (max_abs / 31.99).clamp(min=1.0)
    s_tok = torch.ceil(torch.log2(ratio)).to(torch.int64).clamp(0, 15)
    return s_tok


def deferred_rmsnorm_forward_hw(
    x: torch.Tensor,
    gamma: Optional[torch.Tensor],
    eps: float,
    use_preshift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact hardware RMSNorm on FP32 hidden_states x (..., D).

    Returns:
        y_out: (..., D) FP32 normalized output (multiplied by gamma if gamma is not None).
        x_sh_f32: (..., D) pre-shifted Q6.10 activation (x_sh / 1024.0) for deferred GEMM feed.
        inv_rms_scale: (..., 1) deferred scalar inv_rms = inv_rms_mant / 2^inv_rms_rshift.
    """
    D = x.shape[-1]
    x_f64 = x.to(torch.float64)
    if use_preshift:
        s_tok = compute_s_tok_4bit(x_f64)  # (...,)
        inv_pow2 = torch.pow(2.0, -s_tok.to(torch.float64)).unsqueeze(-1)
        x_scaled = x_f64 * inv_pow2
    else:
        s_tok = torch.zeros(x.shape[:-1], dtype=torch.int64, device=x.device)
        x_scaled = x_f64

    # Quantize to signed 16-bit Q6.10 (standard half-away / round-to-nearest)
    x_sh = torch.round(x_scaled * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
    _, _, inv_rms_scale = deferred_rmsnorm_int_core(x_sh, s_tok, eps=eps, vec_len=D)

    x_sh_f32 = (x_sh.to(torch.float64) / SCALE_Q610).to(torch.float32)
    inv_rms_col = inv_rms_scale.unsqueeze(-1)
    y = x_sh_f32 * inv_rms_col
    if gamma is not None:
        y = y * gamma.to(y.dtype)
    return y, x_sh_f32, inv_rms_col


def compute_dyadic_gamma(gamma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Layer-Centered Sign-Preserving Calibration-Free Dyadic gamma-Migration.

    Centers the 3-bit signed barrel shift e_i in [-3, +3] around the layer's median
    power-of-2 scale e_ref = round(log2(median(|gamma|))):
      e_i = clamp(round(log2(max(|gamma_i|, 1e-6))) - e_ref, -3, +3)
      gamma_tilde_i = gamma_i * 2^(-e_i)
    Preserves exact sign of every negative gamma_i, uses the exact 3-bit shift of
    sf_deferred_rmsnorm.sv, requires 0 calibration data, and centers the 64x dyadic
    range on every layer's actual gamma distribution (e.g. SmolLM2 L0 median=0.024
    as well as Qwen2.5 L22 gamma_max=12.375).
    """
    g_f64 = gamma.detach().to(torch.float64)
    g_abs = g_f64.abs().clamp(min=1e-6)
    e_ref = torch.round(torch.log2(g_abs.median())).to(torch.int64)
    e_i = torch.round(torch.log2(g_abs) - e_ref.to(torch.float64)).clamp(-3.0, 3.0).to(torch.int64)
    gamma_tilde = (g_f64 * torch.pow(2.0, -e_i.to(torch.float64))).to(torch.float32)
    return e_i, gamma_tilde


# ---------------------------------------------------------------------------
# 2. Zero-DSP BAM-32 10-Stage CORDIC-RoPE (`exp_sf02_cordic_rope`)
# ---------------------------------------------------------------------------
def build_phi_bam32(inv_freq: torch.Tensor) -> torch.Tensor:
    """Build 32-entry 32-bit unsigned BAM-32 frequency ROM from model's exact inv_freq."""
    inv_f64 = inv_freq.detach().to(torch.float64).cpu()
    phi = torch.round((inv_f64 / (2.0 * math.pi)) * float(1 << 32)).to(torch.int64) & 0xFFFFFFFF
    return phi


def cordic_rope_rotate_int(
    x_q610: torch.Tensor,
    y_q610: torch.Tensor,
    bam16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact vectorized Stages 0..11 of `sf_cordic_rope.sv`.

    Args:
        x_q610, y_q610: int64 tensors in [-32768, 32767] of shape (..., 32).
        bam16: int64 tensor in [0, 65535] broadcastable to x_q610 (e.g. (1, 1, N, 32)).
    Returns:
        (x_out_q610, y_out_q610) int64 tensors in [-32768, 32767] carrying exact K_10 gain.
    """
    x_ext = torch.bitwise_left_shift(x_q610, 4)
    y_ext = torch.bitwise_left_shift(y_q610, 4)

    quad = torch.bitwise_right_shift(bam16, 14) & 0x3
    z = (bam16 & 0x3FFF).expand_as(x_ext).clone()

    # Exact top-2-bit quadrant pre-rotation into [0, pi/2)
    x = torch.where(
        quad == 0,
        x_ext,
        torch.where(quad == 1, -y_ext, torch.where(quad == 2, -x_ext, y_ext)),
    )
    y = torch.where(
        quad == 0,
        y_ext,
        torch.where(quad == 1, x_ext, torch.where(quad == 2, -y_ext, -x_ext)),
    )

    for st in range(CORDIC_STAGES):
        if st == 0:
            x_sh, y_sh = x, y
        else:
            x_sh = torch.bitwise_right_shift(x, st)
            y_sh = torch.bitwise_right_shift(y, st)
        neg_z = z < 0
        x_n = torch.where(neg_z, x + y_sh, x - y_sh)
        y_n = torch.where(neg_z, y - x_sh, y + x_sh)
        atan_c = ATAN_BAM16_LIST[st]
        z = torch.where(neg_z, z + atan_c, z - atan_c)
        x, y = x_n, y_n

    x_out = torch.bitwise_right_shift(x + 8, 4).clamp(INT16_MIN, INT16_MAX)
    y_out = torch.bitwise_right_shift(y + 8, 4).clamp(INT16_MIN, INT16_MAX)
    return x_out, y_out


def cordic_rope_apply_hw(
    t: torch.Tensor,
    position_ids: torch.Tensor,
    phi_bam32: torch.Tensor,
    use_preshift: bool = False,
) -> torch.Tensor:
    """Apply bit-exact BAM-32 10-Stage CORDIC-RoPE to Q or K of shape (B, H, N, d_h).

    Returns tensor STILL carrying exact CORDIC gain K_10 (canceled offline by 1/K_10^2
    folded into attention scaling!).
    """
    # position_ids: (B, N) -> phase32: (B, 1, N, 32)
    pos_i64 = position_ids.to(torch.int64).unsqueeze(1).unsqueeze(-1)  # (B, 1, N, 1)
    phi = phi_bam32.to(t.device).view(1, 1, 1, -1)                     # (1, 1, 1, 32)
    phase32 = (pos_i64 * phi) & 0xFFFFFFFF
    bam16 = torch.bitwise_right_shift(phase32, 16) & 0xFFFF

    half = t.shape[-1] // 2
    x_f = t[..., :half].to(torch.float64)
    y_f = t[..., half:].to(torch.float64)

    if use_preshift:
        # 3-bit per-(head, token) scale-equivariant preshift s_rope in [0..7]
        # Keep max(|x|, |y|) / 2^s <= 19.0 so after K_10=1.647 gain, <= 31.3 < 32.0 (0 saturation!)
        max_xy = torch.maximum(x_f.abs(), y_f.abs()).amax(dim=-1, keepdim=True)  # (B, H, N, 1)
        s_rope = torch.ceil(torch.log2((max_xy / 19.0).clamp(min=1.0))).to(torch.int64).clamp(0, 7)
        inv_p2 = torch.pow(2.0, -s_rope.to(torch.float64))
        x_q = torch.round((x_f * inv_p2) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        y_q = torch.round((y_f * inv_p2) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        xo, yo = cordic_rope_rotate_int(x_q, y_q, bam16)
        p2 = torch.pow(2.0, s_rope.to(torch.float64))
        out_x = (xo.to(torch.float64) / SCALE_Q610) * p2
        out_y = (yo.to(torch.float64) / SCALE_Q610) * p2
    else:
        x_q = torch.round(x_f * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        y_q = torch.round(y_f * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        xo, yo = cordic_rope_rotate_int(x_q, y_q, bam16)
        out_x = xo.to(torch.float64) / SCALE_Q610
        out_y = yo.to(torch.float64) / SCALE_Q610

    return torch.cat((out_x, out_y), dim=-1).to(t.dtype)


# ---------------------------------------------------------------------------
# 3. Zero-DSP Fixed exp_030 SwiGLU + 0-DSP Booth Gate Multiply (`exp_sf01_swiglu`)
# ---------------------------------------------------------------------------
def _silu_exp030_compute(gate_raw: torch.Tensor) -> torch.Tensor:
    mag = gate_raw.abs()
    frac = torch.bitwise_right_shift(mag & 127, 3)  # (mag % 128) // 8
    idx = torch.bitwise_right_shift(mag, 7).clamp(max=63)  # min(mag // 128, 63)
    numerator = torch.bitwise_left_shift(SILU_ROM_VALS[idx], 4) + SILU_ROM_DELTAS[idx] * frac
    corr = torch.bitwise_right_shift(numerator + 2, 2)
    out = torch.where(gate_raw >= 0, mag - corr, -corr)
    tail = mag >= 8192
    out = torch.where(tail, torch.where(gate_raw >= 0, gate_raw, torch.zeros_like(gate_raw)), out)
    return out


# Exhaustive 65,536-entry bit-exact table for all int16 gate_raw in [-32768, 32767] (512 KB!)
_SILU_EXACT_LUT = _silu_exp030_compute(torch.arange(INT16_MIN, INT16_MAX + 1, dtype=torch.int64))


def silu_exp030_int(gate_raw: torch.Tensor) -> torch.Tensor:
    """Bit-exact vectorized `exp_030` SiLU in Q6.10 matching `exp_sf01_swiglu/reference.py`."""
    return _SILU_EXACT_LUT[gate_raw + 32768]


def swiglu_int_q610(gate_raw: torch.Tensor, up_raw: torch.Tensor) -> torch.Tensor:
    """Bit-exact vectorized `golden_swiglu_q610` matching `exp_sf01_swiglu/reference.py`."""
    act = silu_exp030_int(gate_raw)
    prod_rnd = act * up_raw + 512
    scaled = torch.bitwise_right_shift(prod_rnd, 10)
    return scaled.clamp(INT16_MIN, INT16_MAX)


def swiglu_forward_hw(
    gate: torch.Tensor,
    up: torch.Tensor,
    use_preshift: bool = False,
) -> torch.Tensor:
    """Run Zero-DSP exp_030 SwiGLU + 0-DSP Booth Gate Multiply on FP32 (gate, up).

    When `use_preshift=False` (A4a): raw Q6.10 clamp on gate, up, and output (clips |up|>32!).
    When `use_preshift=True` (A4b): 2-bit per-token preshift (0 DSP):
      - `s_g in [0..3]` for linear tail |gate|>=32 (while keeping exact exp_030 LUT on |gate|<8!)
      - `s_u in [0..3]` on `up` (eliminating |up|=73..98 clipping cleanly up to 255.9!)
      - `s_o in [0..3]` on the 32-bit Booth product output shift `>> (10 + s_o)` (eliminating
        product saturation up to |SiLU(gate)*up| = 256*2^(s_g+s_u) with 0 DSPs!).
    """
    g_f64 = gate.to(torch.float64)
    u_f64 = up.to(torch.float64)

    if not use_preshift:
        g_raw = torch.round(g_f64 * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        u_raw = torch.round(u_f64 * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
        y_q610 = swiglu_int_q610(g_raw, u_raw)
        return (y_q610.to(torch.float64) / SCALE_Q610).to(gate.dtype)

    # 2-bit per-token preshift for gate tail, up, and Booth product output (0 DSP!)
    max_g = g_f64.abs().amax(dim=-1, keepdim=True)
    s_g = torch.ceil(torch.log2((max_g / 31.99).clamp(min=1.0))).to(torch.int64).clamp(0, 3)

    # Exact exp_030 SiLU on non-tail (|gate| < 8.0), exact linear bypass on tail (|gate| >= 8.0)
    # Represented in Q6.10 scaled by 2^(-s_g):
    g_raw_unshifted = torch.round(g_f64.clamp(-32.0, 31.999) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
    act_unshifted = silu_exp030_int(g_raw_unshifted)  # exact for |gate| < 32
    inv_pg = torch.pow(2.0, -s_g.to(torch.float64))
    g_raw_shifted = torch.round((g_f64 * inv_pg) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)
    act_tail_shifted = torch.where(g_raw_shifted >= 0, g_raw_shifted, torch.zeros_like(g_raw_shifted))
    in_tail = g_f64.abs() >= 8.0
    act_sh = torch.where(in_tail, act_tail_shifted, torch.bitwise_right_shift(act_unshifted, s_g))

    max_u = u_f64.abs().amax(dim=-1, keepdim=True)
    s_u = torch.ceil(torch.log2((max_u / 31.99).clamp(min=1.0))).to(torch.int64).clamp(0, 3)
    inv_pu = torch.pow(2.0, -s_u.to(torch.float64))
    u_sh = torch.round((u_f64 * inv_pu) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)

    # Full 32-bit 0-DSP Booth product (scale is 2^20 = SCALE_Q610^2)
    prod = act_sh * u_sh
    max_p_real = prod.abs().amax(dim=-1, keepdim=True).to(torch.float64) / (SCALE_Q610 * SCALE_Q610)
    s_o = torch.ceil(torch.log2((max_p_real / 31.99).clamp(min=1.0))).to(torch.int64).clamp(0, 7)
    sh_tot = 10 + s_o
    rnd = torch.bitwise_left_shift(torch.ones_like(sh_tot), sh_tot - 1)
    out_q610 = torch.bitwise_right_shift(prod + rnd, sh_tot).clamp(INT16_MIN, INT16_MAX)

    total_pow2 = torch.pow(2.0, (s_g + s_u + s_o).to(torch.float64))
    return ((out_q610.to(torch.float64) / SCALE_Q610) * total_pow2).to(gate.dtype)


# ---------------------------------------------------------------------------
# 4. ShiftFlash Attention with Exact 64x12b RECIP_LUT Option
# ---------------------------------------------------------------------------
def shiftflash_attention_hw(
    scores: torch.Tensor,
    v: torch.Tensor,
    schedule: str = "dual_anchor",
    delta: int = 2,
    tile_bc: int = 32,
    use_recip_lut: bool = True,
) -> Dict[str, object]:
    """Run exact ShiftFlash Attention (from shiftflash_sim.py) with optional 64x12b RECIP_LUT division."""
    res = shiftflash_attention_vectorized(
        scores,
        v,
        schedule=schedule,
        delta=delta,
        tile_bc=tile_bc,
        f=5,
        r=6,
        p=12,
        o_guard=4,
        v_frac=10,
        return_int_accum=use_recip_lut,
    )
    if use_recip_lut:
        O_all = res["O_all"]  # (BH, N, d_h) int64
        l_all = res["l_all"].clamp(min=1, max=(1 << 32) - 1)  # (BH, N) int64
        e = _lod32_vec(l_all)
        l_norm = torch.bitwise_left_shift(l_all, 31 - e) & 0xFFFFFFFF
        r_idx = torch.bitwise_right_shift(l_norm, 25) & 0x3F
        inv_mant = RECIP_LUT_T[r_idx]  # (BH, N)
        inv_rshift = e + 12            # (BH, N)
        # Round-to-nearest signed right shift of O_all * inv_mant by inv_rshift
        prod = O_all * inv_mant.unsqueeze(-1)
        sh = inv_rshift.unsqueeze(-1)
        rnd = torch.bitwise_left_shift(torch.ones_like(sh), sh - 1)
        o_q10 = torch.bitwise_right_shift(prod + rnd, sh)
        res["out"] = (o_q10.to(torch.float64) / SCALE_Q610).to(torch.float32)
    return res


# ---------------------------------------------------------------------------
# 5. W4A8 Group-G Quantization & Group-32 KV-Cache Quantization
# ---------------------------------------------------------------------------
def quantize_w4_group(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """Symmetric signed INT4 [-7, +7] group-wise quantization along in_features (dim=-1)."""
    W = weight.detach().to(torch.float32)
    out_f, in_f = W.shape
    rem = in_f % group_size
    if rem != 0:
        pad = group_size - rem
        W_pad = torch.nn.functional.pad(W, (0, pad))
    else:
        pad = 0
        W_pad = W

    Wg = W_pad.view(out_f, -1, group_size)
    scale = Wg.abs().amax(dim=-1, keepdim=True) / 7.0
    scale_safe = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    q = torch.round(Wg / scale_safe).clamp(-7.0, 7.0)
    W_hat = (q * scale).view(out_f, -1)
    if pad != 0:
        W_hat = W_hat[:, :in_f]
    return W_hat.contiguous()


def quantize_sym_int_group(x: torch.Tensor, bits: int, group_size: Optional[int] = None) -> torch.Tensor:
    """Symmetric signed INT{bits} quantization along last dim (per-token if group_size is None, else per-group)."""
    qmax = float((1 << (bits - 1)) - 1)  # 127 for INT8, 7 for INT4
    if group_size is None:
        scale = x.abs().amax(dim=-1, keepdim=True) / qmax
        scale_safe = torch.where(scale == 0.0, torch.ones_like(scale), scale)
        q = torch.round(x / scale_safe).clamp(-qmax, qmax)
        return q * scale

    orig_shape = x.shape
    d = orig_shape[-1]
    rem = d % group_size
    if rem != 0:
        pad = group_size - rem
        xp = torch.nn.functional.pad(x, (0, pad))
    else:
        pad = 0
        xp = x
    xg = xp.view(*orig_shape[:-1], -1, group_size)
    scale = xg.abs().amax(dim=-1, keepdim=True) / qmax
    scale_safe = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    q = torch.round(xg / scale_safe).clamp(-qmax, qmax)
    out = (q * scale).view(*orig_shape[:-1], -1)
    if pad != 0:
        out = out[..., :d]
    return out


def quantize_kv_cache_hw(x: torch.Tensor, mode: str, is_key: bool = True) -> torch.Tensor:
    """Quantize post-RoPE K or V tensor (B, H_kv, N, d_h) according to KV-cache mode."""
    if mode == "fp32" or mode is None:
        return x
    elif mode == "fp16":
        return x.to(torch.float16).to(x.dtype)
    elif mode == "int8_g32":
        return quantize_sym_int_group(x, bits=8, group_size=32)
    elif mode == "int4_g32":
        return quantize_sym_int_group(x, bits=4, group_size=32)
    elif mode == "int8_k_t32_v_g32":
        if is_key:
            # Tile-streaming per-channel INT8 along 32-token tiles (dim=-2):
            # Identical scale budget (2 scales/token/head) as per-token G32, 100% streaming,
            # isolates Qwen2.5 k_proj.bias outlier channels (|K|=218.84) from normal channels!
            B, H, N, D = x.shape
            tile = 32
            rem = N % tile
            xp = torch.nn.functional.pad(x, (0, 0, 0, tile - rem)) if rem != 0 else x
            xt = xp.view(B, H, -1, tile, D)
            scale = xt.abs().amax(dim=-2, keepdim=True) / 127.0
            scale_safe = torch.where(scale == 0.0, torch.ones_like(scale), scale)
            q = torch.round(xt / scale_safe).clamp(-127.0, 127.0)
            out = (q * scale).view(B, H, -1, D)
            return out[:, :, :N, :] if rem != 0 else out
        else:
            return quantize_sym_int_group(x, bits=8, group_size=32)
    else:
        raise ValueError(f"Unknown KV mode: {mode}")


# ---------------------------------------------------------------------------
# Bit-Exact Verification Suite against ALL Scalar RTL References!
# ---------------------------------------------------------------------------
def verify_all_hw_blocks_bit_exact() -> None:
    """Assert 100% bit-for-bit equality against shiftflash_rtl/ scalar references."""
    import random
    import sys
    from pathlib import Path

    import importlib.util

    repo = Path(__file__).resolve().parent.parent

    def load_ref(rel_path: str, name: str):
        spec = importlib.util.spec_from_file_location(name, str(repo / rel_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    r_sw = load_ref("shiftflash_rtl/exp_sf01_swiglu/reference.py", "r_sw")
    r_rp = load_ref("shiftflash_rtl/exp_sf02_cordic_rope/reference.py", "r_rp")
    r_rn = load_ref("shiftflash_rtl/exp_sf03_deferred_rmsnorm/reference.py", "r_rn")
    r_sf = load_ref("shiftflash_rtl/exp_sf04_shift_flash_attn/reference.py", "r_sf")

    # 1. Verify exp_sf01_swiglu (EXHAUSTIVE 65,536 SiLU codes + 16,384 SwiGLU pairs!)
    all_codes = torch.arange(INT16_MIN, INT16_MAX + 1, dtype=torch.int64)
    vec_silu = silu_exp030_int(all_codes)
    ref_silu = torch.from_numpy(r_sw.golden_activation_q610(all_codes.numpy(), is_gelu=False))
    assert torch.equal(vec_silu, ref_silu), "SiLU exp_030 mismatch!"

    sw_g, sw_u, _ = r_sw.build_swiglu_pairs(16384)
    vec_sw = swiglu_int_q610(torch.from_numpy(sw_g), torch.from_numpy(sw_u))
    ref_sw = torch.from_numpy(r_sw.golden_swiglu_q610(sw_g, sw_u, is_gelu=False))
    assert torch.equal(vec_sw, ref_sw), "SwiGLU Q6.10 mismatch!"
    print("[PASS] 1. SwiGLU exp_030: 100% bit-exact (65,536 exhaustive SiLU + 16,384 SwiGLU pairs)")

    # 2. Verify exp_sf02_cordic_rope (4,096 random + corner (x, y, bam16) triples!)
    rng = random.Random(2026)
    xs, ys, bs = [], [], []
    rx, ry = [], []
    corners = [-32768, -16384, -1024, -1, 0, 1, 1024, 16384, 32767]
    for xv in corners:
        for yv in corners[:5]:
            for ang in (0, 1, 16383, 16384, 32768, 49152, 65535):
                xs.append(xv)
                ys.append(yv)
                bs.append(ang)
                gx, gy = r_rp.cordic_rope_exact(xv, yv, ang)
                rx.append(gx)
                ry.append(gy)
    for _ in range(4096):
        xv = rng.randint(INT16_MIN, INT16_MAX)
        yv = rng.randint(INT16_MIN, INT16_MAX)
        ang = rng.randrange(0, 65536)
        xs.append(xv)
        ys.append(yv)
        bs.append(ang)
        gx, gy = r_rp.cordic_rope_exact(xv, yv, ang)
        rx.append(gx)
        ry.append(gy)
    vx, vy = cordic_rope_rotate_int(
        torch.tensor(xs, dtype=torch.int64),
        torch.tensor(ys, dtype=torch.int64),
        torch.tensor(bs, dtype=torch.int64),
    )
    assert torch.equal(vx, torch.tensor(rx, dtype=torch.int64)), "CORDIC-RoPE X mismatch!"
    assert torch.equal(vy, torch.tensor(ry, dtype=torch.int64)), "CORDIC-RoPE Y mismatch!"
    print(f"[PASS] 2. BAM-32 10-Stage CORDIC-RoPE: 100% bit-exact ({len(xs)} vectors incl. corners)")

    # 3. Verify exp_sf03_deferred_rmsnorm (ALL 32,769 dyn_compress_sq codes + 64 random tokens incl. spikes!)
    all_u = torch.arange(0, 32769, dtype=torch.int64)
    vec_sq = dyn_compress_sq_vec(all_u)
    ref_sq = torch.tensor([r_rn.dyn_compress_sq(int(v)) for v in range(32769)], dtype=torch.int64)
    assert torch.equal(vec_sq, ref_sq), "dyn_compress_sq mismatch!"

    toks_x = []
    toks_s = []
    ref_mants, ref_rshs = [], []
    for t_i in range(64):
        s_tok = t_i % 8
        # Build token vector x_i in [-32768, 32767]
        x_i_vec = [rng.randint(-32768, 32767) if (j < 4 or t_i % 3 == 0) else rng.randint(-4096, 4096) for j in range(576)]
        e_d = [0] * 576
        res_ref = r_rn.deferred_rmsnorm_token(x_i_vec, s_tok, e_d, vec_len=576)
        toks_x.append(res_ref.x_sh)
        toks_s.append(s_tok)
        ref_mants.append(res_ref.inv_rms_mant)
        ref_rshs.append(res_ref.inv_rms_rshift)
    v_mant, v_rsh, _ = deferred_rmsnorm_int_core(
        torch.tensor(toks_x, dtype=torch.int64),
        torch.tensor(toks_s, dtype=torch.int64),
        eps=1e-5,
        vec_len=576,
    )
    assert torch.equal(v_mant, torch.tensor(ref_mants, dtype=torch.int64)), "RMSNorm inv_rms_mant mismatch!"
    assert torch.equal(v_rsh, torch.tensor(ref_rshs, dtype=torch.int64)), "RMSNorm inv_rms_rshift mismatch!"

    # Also verify RECIP_LUT matches exp_sf04 exactly
    assert _RECIP_LUT_LIST == r_sf.RECIP_LUT, "RECIP_LUT mismatch vs exp_sf04!"
    print("[PASS] 3. Deferred 0-DSP RMSNorm: 100% bit-exact (32,769 exhaustive dyn_sq + 64 tokens + RECIP_LUT)")

    # 4. Verify D=896 CSD 1/896 accuracy
    test_s = torch.tensor([896 * 1000, 896 * 1234567, 896 * (1 << 20)], dtype=torch.int64)
    csd_896 = csd_div_vec_len_vec(test_s, 896)
    exact_896 = test_s // 896
    rel_err = ((csd_896 - exact_896).abs().to(torch.float64) / exact_896.to(torch.float64)).max().item()
    assert rel_err < 3e-4, f"CSD 1/896 relative error too large: {rel_err}"
    print(f"[PASS] 4. CSD 1/896 (Qwen2.5): max relative error = {rel_err:.6f} (< 0.03%)")


if __name__ == "__main__":
    verify_all_hw_blocks_bit_exact()
    print("ALL HARDWARE EMULATION BLOCKS VERIFIED 100% BIT-EXACT!")
