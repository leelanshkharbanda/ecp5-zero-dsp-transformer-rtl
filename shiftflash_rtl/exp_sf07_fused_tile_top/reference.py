#!/usr/bin/env python3
"""Independent exact integer golden model & test vector generator for
sf_fused_tile_top (ShiftFlash-Former Experiment SF07 / Phase 8C):
  16x sf_ecp5_2x_w4a8_pe (32 parallel W4 x A8 MAC lanes, 16 MULT18X18D DSPs)
+ 1x  sf_unified_nongemm_top (0 DSPs, 0 EBRs)

Models bit-for-bit:
  - Mode 0 (Fused Deferred RMSNorm + Direct Zero-BRAM Wire + 32-Ch W4A8 GEMM):
      * 32-bit Q22.10 wide input with 4-bit s_tok (0..15)
      * 1-cycle x_mig_o -> symmetric 8-bit clamp a_gemm = clamp(x_mig_o[15:8], -127, 127)
      * 16-row x 32-lane W4 distributed weight bank (signed [-8, +7])
      * 32 parallel 20-bit signed MAC accumulators + eof snapshot (gemm_done_o)
      * Concurrent 0-DSP (inv_rms_mant_o, inv_rms_rshift_o) scalar epilogue
  - Mode 1: Dual-Anchor Shift-FlashAttn (TILE_BC=32, O_GUARD_BITS=4)
  - Mode 2: BAM-32 10-Stage Circular CORDIC-RoPE (accumulator + override)
  - Mode 3: Unified Q6.10 SiLU / GELU / SwiGLU / GEGLU

Includes real exported SmolLM2-135M tensors from
`research_eval/real_vectors/smollm2_real_vectors.json` (including Layer 12
Token 0 massive_activation_peak |x|=20,049.58 with s_tok=11!).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

NUM_PACKED_DSP = 16
NUM_LANES = 2 * NUM_PACKED_DSP  # 32 parallel W4 x A8 channels
W_ROWS = 16
VEC_LEN = 576
TILE_BC = 32
O_GUARD_BITS = 4
D_HEAD = 64
NUM_ROPE_PAIRS = D_HEAD // 2
SCALE_Q610 = 1024.0
INT16_MIN = -32768
INT16_MAX = 32767
EPS_FP64 = 1e-5

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_VECTORS_PATH = REPO_ROOT / "research_eval" / "real_vectors" / "smollm2_real_vectors.json"

# -----------------------------------------------------------------------------
# Exact LUTs (identical to RTL)
# -----------------------------------------------------------------------------
RSQRT_LUT: List[int] = [
    int(round(4096.0 / math.sqrt((1.0 + (r + 0.5) / 64.0) * (2.0 if p else 1.0))))
    for p in (0, 1)
    for r in range(64)
]

RECIP_LUT: List[int] = [
    int(round(4096.0 / (1.0 + (r + 0.5) / 64.0)))
    for r in range(64)
]

EXP2_LUT: List[int] = [
    int(round((2.0 ** (-(i + 0.5) / 32.0)) * 4096.0))
    for i in range(32)
]

THETA_BASE = 10000.0
THETA_FP64: List[float] = [
    THETA_BASE ** (-2.0 * k / float(D_HEAD)) for k in range(NUM_ROPE_PAIRS)
]
PHI_BAM32: List[int] = [
    int(round((theta / (2.0 * math.pi)) * (1 << 32))) & 0xFFFFFFFF
    for theta in THETA_FP64
]
ATAN_BAM16: List[int] = [
    int(round((math.atan(2.0 ** (-i)) / (2.0 * math.pi)) * 65536.0))
    for i in range(10)
]
K_10: float = math.prod(math.sqrt(1.0 + 2.0 ** (-2 * i)) for i in range(10))
INV_K10: float = 1.0 / K_10

GELU_VALS: List[int] = [
    0, 15, 26, 34, 40, 43, 44, 43, 41, 37, 34, 29, 26, 21, 18, 14,
    12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0,
]
GELU_DELTAS: List[int] = [
    (GELU_VALS[i + 1] if i + 1 < 32 else 0) - GELU_VALS[i] for i in range(32)
]


def _build_silu_luts() -> Tuple[List[int], List[int]]:
    vals = []
    for i in range(65):
        x = i * (128.0 / 1024.0)
        corr = x / (1.0 + math.exp(x))
        vals.append(int(math.floor(corr * 256.0 + 0.5)))
    vals[-1] = 0
    v64 = vals[:-1]
    d64 = [vals[i + 1] - vals[i] for i in range(64)]
    return v64, d64


SILU_VALS, SILU_DELTAS = _build_silu_luts()


# -----------------------------------------------------------------------------
# Bit-Exact Integer Helpers
# -----------------------------------------------------------------------------
def sat16(val: int) -> int:
    if val > INT16_MAX:
        return INT16_MAX
    if val < INT16_MIN:
        return INT16_MIN
    return int(val)


def s16(x: int) -> int:
    x &= 0xFFFF
    return x - 0x10000 if (x & 0x8000) else x


def s20(x: int) -> int:
    x &= 0xFFFFF
    return x - 0x100000 if (x & 0x80000) else x


def s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def lod32(val: int) -> int:
    val &= 0xFFFFFFFF
    return 0 if val == 0 else val.bit_length() - 1


def round_rshift_u32(val: int, sh: int) -> int:
    val &= 0xFFFFFFFF
    if sh <= 0:
        return val
    if sh >= 32:
        return 0
    return ((val >> sh) + ((val >> (sh - 1)) & 1)) & 0xFFFFFFFF


def round_rshift_s64(val: int, sh: int) -> int:
    if sh <= 0:
        return val
    if sh >= 62:
        return 0
    return (val + (1 << (sh - 1))) >> sh


def sym_clamp_a8_from_q610(x_mig_q610: int) -> int:
    """Exact RTL direct fusion wire: clamp(x_mig[15:8], -127, 127)."""
    raw = s16(x_mig_q610) >> 8
    return -127 if raw == -128 else raw


# -----------------------------------------------------------------------------
# Mode 0: Fused Deferred RMSNorm + Direct Zero-BRAM 32-Ch W4xA8 GEMM
# -----------------------------------------------------------------------------
def dyn_compress_sq(u: int) -> int:
    assert 0 <= u <= 32768
    if u == 0:
        return 0
    p = u.bit_length() - 1
    if p <= 5:
        m = u
        sh = 0
    else:
        sh = p - 5
        m_raw = (u + (1 << (sh - 1))) >> sh
        if m_raw == 64:
            m = 32
            sh += 1
        else:
            m = m_raw
    return (m * m) << (2 * sh)


def fused_rmsnorm_gemm_token_exact(
    x_wide_vec: Sequence[int],
    s_tok: int,
    e_dyadic_vec: Sequence[int],
    w_rows_seq: Sequence[int],
    w_bank: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    assert len(x_wide_vec) == VEC_LEN and len(e_dyadic_vec) == VEC_LEN
    assert len(w_rows_seq) == VEC_LEN
    assert 0 <= s_tok <= 15

    x_sh_list: List[int] = []
    x_mig_list: List[int] = []
    a_gemm_list: List[int] = []
    acc_lanes: List[int] = [0] * NUM_LANES
    sum_sq = 0

    for k in range(VEC_LEN):
        xw = s32(x_wide_vec[k])
        ed = e_dyadic_vec[k]
        assert -4 <= ed <= 3
        x_sh = s16((xw >> s_tok) & 0xFFFF)
        shifted = (x_sh << ed) if ed >= 0 else (x_sh >> (-ed))
        x_mig = sat16(shifted)
        a_gemm = sym_clamp_a8_from_q610(x_mig)

        x_sh_list.append(x_sh)
        x_mig_list.append(x_mig)
        a_gemm_list.append(a_gemm)
        sum_sq += dyn_compress_sq(abs(x_sh))

        w_row = w_bank[w_rows_seq[k]]
        for ch in range(NUM_LANES):
            acc_lanes[ch] = s20(acc_lanes[ch] + w_row[ch] * a_gemm)

    mean_sq = (
        (sum_sq << 10)
        - (sum_sq << 7)
        + (sum_sq << 4)
        - (sum_sq << 1)
        + (1 << 18)
    ) >> 19
    if s_tok == 0:
        eps_q20 = 10
    elif s_tok == 1:
        eps_q20 = 2
    else:
        eps_q20 = 1
    v_stat = (mean_sq + eps_q20) & 0xFFFFFFFF
    e = lod32(v_stat)
    norm_val = (v_stat << (31 - e)) & 0xFFFFFFFF
    idx = (norm_val >> 25) & 0x3F
    p_odd = e & 1
    mant = RSQRT_LUT[(p_odd << 6) | idx]
    rshift = 2 + (e >> 1)

    return {
        "x_sh": x_sh_list,
        "x_mig": x_mig_list,
        "a_gemm": a_gemm_list,
        "acc_lanes": acc_lanes,
        "mant": mant,
        "rshift": rshift,
    }


def choose_s_tok_safe(x_real: Sequence[float]) -> int:
    """Choose 4-bit s_tok (0..15) so max|x_wide >>> s_tok| <= 16383 (2x headroom, 0 clipping)."""
    ma = max((abs(v) for v in x_real), default=0.0)
    if ma <= 15.9:
        return 0
    return min(15, max(0, int(math.ceil(math.log2(ma / 15.9)))))


def dyadic_decompose_gamma(gamma: Sequence[float]) -> Tuple[List[int], List[float]]:
    e_list: List[int] = []
    res_list: List[float] = []
    for g in gamma:
        ag = abs(g)
        if ag < 1e-12:
            ed = -4
        else:
            ed = int(round(math.log2(ag)))
            ed = max(-4, min(3, ed))
        e_list.append(ed)
        res_list.append(g / (2.0 ** ed))
    return e_list, res_list


# -----------------------------------------------------------------------------
# Mode 1: Dual-Anchor Shift-FlashAttn
# -----------------------------------------------------------------------------
def csd_log2e_q10(s_q10: int) -> int:
    s = s16(s_q10)
    return s + (s >> 1) - (s >> 4) + (s >> 7) - (s >> 9)


def dual_anchor_order(num_tiles: int) -> List[int]:
    if num_tiles <= 1:
        return [0]
    if num_tiles == 2:
        return [0, 1]
    return [0, num_tiles - 1] + list(range(num_tiles - 2, 0, -1))


def flash_attn_row_exact(
    scores_q10: Sequence[int],
    v_q10: Sequence[Sequence[int]],
    tile_order: Sequence[int],
    tau: int,
) -> Dict[str, Any]:
    n = len(scores_q10)
    d_h = len(v_q10[0])
    assert n % TILE_BC == 0

    m_int = 0
    l_acc = 0
    o_acc = [0] * d_h

    tile_metas: List[Tuple[int, int, int]] = []
    weights_out: List[Tuple[int, int]] = []

    tiles_skipped = 0
    elems_skipped = 0
    rescales = 0
    num_tiles = len(tile_order)

    for step, tid in enumerate(tile_order):
        base = tid * TILE_BC
        is_first = (step == 0)
        is_last = (step == num_tiles - 1)
        z_tile = [csd_log2e_q10(scores_q10[base + j]) for j in range(TILE_BC)]
        z_max = max(z_tile)
        m_tile = (z_max + 1023) >> 10

        if is_first:
            tile_v_skip, rescale_en, dm = 0, 0, 0
            m_int = m_tile
        elif (m_int - m_tile) >= tau:
            tile_v_skip, rescale_en, dm = 1, 0, 0
        elif m_tile > m_int:
            tile_v_skip, rescale_en = 0, 1
            diff = m_tile - m_int
            dm = 31 if diff > 31 else diff
            m_int = m_tile
        else:
            tile_v_skip, rescale_en, dm = 0, 0, 0

        tile_metas.append((tile_v_skip, rescale_en, dm))

        if tile_v_skip:
            tiles_skipped += 1
            elems_skipped += TILE_BC
            continue

        if is_first:
            l_acc = 0
            o_acc = [0] * d_h
        elif rescale_en:
            rescales += 1
            l_acc = round_rshift_u32(l_acc, dm)
            o_acc = [round_rshift_s64(x, dm) for x in o_acc]

        for j in range(TILE_BC):
            d_q10 = (m_int << 10) - z_tile[j]
            if d_q10 < 0:
                d_q10 = 0
            k = (d_q10 >> 10) & 0xFF
            f_idx = (d_q10 >> 5) & 0x1F
            elem_skip = 1 if k >= tau else 0
            if elem_skip or k >= 16:
                w_o = 0
            else:
                w_raw = (EXP2_LUT[f_idx] << O_GUARD_BITS) & 0xFFFF
                if k == 0:
                    w_o = w_raw
                else:
                    w_o = ((w_raw >> k) + ((w_raw >> (k - 1)) & 1)) & 0xFFFF
            tstart = 1 if j == 0 else 0
            tend = 1 if j == TILE_BC - 1 else 0
            rstart = 1 if (is_first and j == 0) else 0
            rend = 1 if (is_last and j == TILE_BC - 1) else 0
            flags5 = (rend << 4) | (rstart << 3) | (tend << 2) | (tstart << 1) | elem_skip
            weights_out.append((w_o, flags5))
            if elem_skip:
                elems_skipped += 1
            else:
                l_acc = (l_acc + w_o) & 0xFFFFFFFF
                vj = v_q10[base + j]
                for c in range(d_h):
                    o_acc[c] += w_o * vj[c]

    e = lod32(l_acc)
    l_norm = (l_acc << (31 - e)) & 0xFFFFFFFF
    r_idx = (l_norm >> 25) & 0x3F
    mant = RECIP_LUT[r_idx]
    rshift = e + 12
    o_q10 = [round_rshift_s64(x * mant, rshift) for x in o_acc]

    return {
        "tile_metas": tile_metas,
        "weights_out": weights_out,
        "mant": mant,
        "rshift": rshift,
        "l_acc": l_acc,
        "o_q10": o_q10,
        "tiles_skipped": tiles_skipped,
        "tiles_total": num_tiles,
        "elems_skipped": elems_skipped,
        "rescales": rescales,
    }


def fp64_attention(scores_fp: Sequence[float], v_fp: Sequence[Sequence[float]]) -> List[float]:
    n = len(scores_fp)
    d_h = len(v_fp[0])
    smax = max(scores_fp)
    exps = [math.exp(s - smax) for s in scores_fp]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    out = [0.0] * d_h
    for j in range(n):
        pj = probs[j]
        vj = v_fp[j]
        for c in range(d_h):
            out[c] += pj * vj[c]
    return out


# -----------------------------------------------------------------------------
# Mode 2: BAM-32 10-Stage Circular CORDIC-RoPE
# -----------------------------------------------------------------------------
def cordic_rope_exact(x_q610: int, y_q610: int, bam16: int) -> Tuple[int, int]:
    x_ext = s16(x_q610) << 4
    y_ext = s16(y_q610) << 4
    bam16 &= 0xFFFF
    quad = (bam16 >> 14) & 0x3
    z = bam16 & 0x3FFF
    if quad == 0:
        x, y = x_ext, y_ext
    elif quad == 1:
        x, y = -y_ext, x_ext
    elif quad == 2:
        x, y = -x_ext, -y_ext
    else:
        x, y = y_ext, -x_ext

    for st in range(10):
        x_sh = x >> st
        y_sh = y >> st
        if z < 0:
            x, y, z = x + y_sh, y - x_sh, z + ATAN_BAM16[st]
        else:
            x, y, z = x - y_sh, y + x_sh, z - ATAN_BAM16[st]
    return sat16((x + 8) >> 4), sat16((y + 8) >> 4)


def bam16_at_pos(pos: int, pair_idx: int) -> int:
    phase32 = (pos * PHI_BAM32[pair_idx]) & 0xFFFFFFFF
    return (phase32 >> 16) & 0xFFFF


def fp64_rope(x_f: float, y_f: float, angle_rad: float) -> Tuple[float, float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return x_f * c - y_f * s, x_f * s + y_f * c


# -----------------------------------------------------------------------------
# Mode 3: Unified Q6.10 SiLU / GELU / SwiGLU / GEGLU
# -----------------------------------------------------------------------------
def swiglu_exact(submode: int, gate_q610: int, up_q610: int) -> int:
    g = s16(gate_q610)
    u = s16(up_q610)
    is_gelu = (submode & 1) != 0
    is_mul = (submode & 2) != 0
    mag = abs(g)
    tail_raw = 4096 if is_gelu else 8192
    if mag >= tail_raw:
        act = g if g >= 0 else 0
    else:
        seg = (mag >> 7) & (0x1F if is_gelu else 0x3F)
        frac = (mag >> 3) & 0xF
        val = GELU_VALS[seg] if is_gelu else SILU_VALS[seg]
        dlt = GELU_DELTAS[seg] if is_gelu else SILU_DELTAS[seg]
        corr = ((val << 4) + dlt * frac + 2) >> 2
        act = (mag - corr) if g >= 0 else (-corr)
    if not is_mul:
        return sat16(act)
    prod_rnd = act * u + 512
    return sat16(prod_rnd >> 10)


def fp64_silu_scalar(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return x * ex / (1.0 + ex)


def fp64_gelu_scalar(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


# -----------------------------------------------------------------------------
# Build Full Fused Tile Suite (16-DSP W4A8 GEMM + Unified Non-GEMM + Real SmolLM2)
# -----------------------------------------------------------------------------
def build_suite() -> Dict[str, Any]:
    rng = random.Random(20260707)

    # 16-row x 32-lane W4 weight bank (signed [-8, +7]), covering corners (-8, +7, 0)
    # and zero-mean realistic quantized weights across all 16 packed DSPs (32 channels)
    w_bank: List[List[int]] = []
    for row in range(W_ROWS):
        row_w: List[int] = []
        for ch in range(NUM_LANES):
            if row == 0:
                # Exercise all 16 signed W4 codes across lanes 0..31
                w_val = ((ch % 16) - 8)
            elif row == 1:
                # Extreme corners (-8, +7)
                w_val = -8 if ((ch & 1) == 0) else 7
            else:
                w_val = rng.randint(-7, 7)
            row_w.append(w_val)
        w_bank.append(row_w)

    # 1a. Synthetic Fused Deferred-RMSNorm + 32-Ch W4A8 GEMM (6 tokens, II=1 back-to-back)
    syn_rms_specs = [
        ("syn_normal_s0", 0, 1.2, 0.0, False),
        ("syn_normal_s1", 1, 2.5, 0.0, False),
        ("syn_outlier_s3", 3, 1.5, 180.0, False),
        ("syn_massive_20k_s11", 11, 2.0, 20050.0, False),
        ("syn_extreme_1m_s15", 15, 5.0, 950000.0, False),
        ("syn_all_zero_s0", 0, 0.0, 0.0, True),
    ]
    syn_rms = []
    for t_idx, (name, s_tok, sigma, spike, all_zero) in enumerate(syn_rms_specs):
        x_real = [0.0 if all_zero else rng.gauss(0.0, sigma) for _ in range(VEC_LEN)]
        if spike > 0.0:
            x_real[0] = spike
            x_real[137] = -0.61 * spike
            x_real[507] = 0.37 * spike
        e_d = [rng.randint(-3, 2) for _ in range(VEC_LEN)]
        w_rows_seq = [(k + t_idx * 3) & 0xF for k in range(VEC_LEN)]
        x_wide = [int(round(v * SCALE_Q610)) for v in x_real]
        res = fused_rmsnorm_gemm_token_exact(x_wide, s_tok, e_d, w_rows_seq, w_bank)
        rms_fp = math.sqrt(sum(v * v for v in x_real) / VEC_LEN + EPS_FP64)
        y_fp_norm = [v / rms_fp for v in x_real]
        gemm_fp64 = [
            sum((y_fp_norm[k] * (2.0 ** e_d[k])) * w_bank[w_rows_seq[k]][ch] for k in range(VEC_LEN))
            for ch in range(NUM_LANES)
        ]
        syn_rms.append({
            "name": name,
            "s_tok": s_tok,
            "x_wide": x_wide,
            "e_dyadic": e_d,
            "w_rows": w_rows_seq,
            "x_mig": res["x_mig"],
            "acc_lanes": res["acc_lanes"],
            "mant": res["mant"],
            "rshift": res["rshift"],
            "gemm_fp64": gemm_fp64,
        })

    # 1b. Real SmolLM2-135M Fused Deferred-RMSNorm + 32-Ch W4A8 GEMM (all 4 real tokens,
    # including Layer 12 Token 0 massive_activation_peak |x|=20,049.58 with s_tok=11!)
    real_data = json.loads(REAL_VECTORS_PATH.read_text(encoding="utf-8"))
    real_rms = []
    for t_idx, entry in enumerate(real_data["rmsnorm_vectors"]):
        x_real = entry["x"]
        gamma = entry["gamma"]
        s_tok = choose_s_tok_safe(x_real)
        if entry["name"] == "massive_activation_peak":
            assert s_tok == 11, f"Expected s_tok=11 for massive_activation_peak, got {s_tok}"
        e_d, _ = dyadic_decompose_gamma(gamma)
        w_rows_seq = [(k + (t_idx + 5) * 3) & 0xF for k in range(VEC_LEN)]
        x_wide = [int(round(v * SCALE_Q610)) for v in x_real]
        res = fused_rmsnorm_gemm_token_exact(x_wide, s_tok, e_d, w_rows_seq, w_bank)
        rms_fp = math.sqrt(sum(v * v for v in x_real) / VEC_LEN + entry.get("eps", EPS_FP64))
        y_fp_norm = [v / rms_fp for v in x_real]
        gemm_fp64 = [
            sum((y_fp_norm[k] * (2.0 ** e_d[k])) * w_bank[w_rows_seq[k]][ch] for k in range(VEC_LEN))
            for ch in range(NUM_LANES)
        ]
        real_rms.append({
            "name": entry["name"],
            "s_tok": s_tok,
            "x_wide": x_wide,
            "e_dyadic": e_d,
            "w_rows": w_rows_seq,
            "x_mig": res["x_mig"],
            "acc_lanes": res["acc_lanes"],
            "mant": res["mant"],
            "rshift": res["rshift"],
            "gemm_fp64": gemm_fp64,
        })

    # 2. CORDIC-RoPE (phase accumulator 32 tokens x 32 pairs + 256 override + real Q/K pairs)
    rope_acc = []
    phase_acc = [0] * NUM_ROPE_PAIRS
    for tok in range(32):
        for k in range(NUM_ROPE_PAIRS):
            xq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
            yq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = cordic_rope_exact(xq, yq, bam16)
            fx, fy = fp64_rope(xq / SCALE_Q610, yq / SCALE_Q610, tok * THETA_FP64[k])
            rope_acc.append((k, 1, 0, xq, yq, bam16, gx, gy, fx, fy))
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    rope_ovr = []
    for row in real_data["attention_rows"]:
        q = row["q_fp32_r4"]
        pos = row["query_pos"]
        for k in range(NUM_ROPE_PAIRS):
            xq = sat16(int(round(q[2 * k] * SCALE_Q610)))
            yq = sat16(int(round(q[2 * k + 1] * SCALE_Q610)))
            bam16 = bam16_at_pos(pos, k)
            gx, gy = cordic_rope_exact(xq, yq, bam16)
            fx, fy = fp64_rope(q[2 * k], q[2 * k + 1], pos * THETA_FP64[k])
            rope_ovr.append((k, 0, 1, xq, yq, bam16, gx, gy, fx, fy))

    # 3. Shift-FlashAttn (real SmolLM2-135M attention rows, N=256, dual-anchor)
    attn_cases = []
    for row in real_data["attention_rows"]:
        bank = real_data["attention_kv_banks"][row["kv_bank_idx"]]
        v_scale = float(bank["fixed_scale"])
        n = row["N"]
        order = dual_anchor_order(n // TILE_BC)
        tau = int(math.ceil(math.log2(n))) + 2
        scores_fp = row["scores_fp32_r4"]
        scores_q10 = [sat16(int(round(s * SCALE_Q610))) for s in scores_fp]
        v_q10 = [
            [sat16(int(round((val / v_scale) * SCALE_Q610))) for val in vrow]
            for vrow in bank["V_int"]
        ]
        v_fp = [[val / v_scale for val in vrow] for vrow in bank["V_int"]]
        ref = flash_attn_row_exact(scores_q10, v_q10, order, tau=tau)
        fp_out = fp64_attention(scores_fp, v_fp)
        streamed_scores = []
        for tid in order:
            streamed_scores.extend(scores_q10[tid * TILE_BC : (tid + 1) * TILE_BC])
        attn_cases.append({
            "name": row["name"],
            "n": n,
            "tau": tau,
            "tile_order": order,
            "streamed_scores": streamed_scores,
            "v_q10": v_q10,
            "ref": ref,
            "fp64_out": fp_out,
        })

    # 4. Unified SwiGLU / GELU / SiLU / GEGLU (2048 interleaved + real SmolLM2)
    swiglu_recs = []
    corners = [-32768, -8192, -1024, 0, 1024, 4096, 8192, 32767]
    for i in range(2048):
        sub = i % 4
        if i < len(corners) * len(corners):
            g = corners[i // len(corners)]
            u = corners[i % len(corners)]
        else:
            g = sat16(int(round(rng.gauss(0.0, 2.5) * SCALE_Q610)))
            u = sat16(int(round(rng.gauss(0.0, 1.5) * SCALE_Q610)))
        gold = swiglu_exact(sub, g, u)
        gf, uf = g / SCALE_Q610, u / SCALE_Q610
        act_fp = fp64_gelu_scalar(gf) if (sub & 1) else fp64_silu_scalar(gf)
        fp_val = (act_fp * uf) if (sub & 2) else act_fp
        is_act = 1 if (abs(g) <= 8192 and abs(u) <= 3584) else 0
        swiglu_recs.append((sub, is_act, g, u, gold, fp_val))

    for entry in real_data["swiglu_vectors"][:2]:
        for g, u in zip(entry["gate_q610"], entry["up_q610"]):
            gold = swiglu_exact(2, g, u)
            fp_val = fp64_silu_scalar(g / SCALE_Q610) * (u / SCALE_Q610)
            is_act = 1 if (-31.9 <= fp_val <= 31.9) else 0
            swiglu_recs.append((2, is_act, g, u, gold, fp_val))

    return {
        "w_bank": w_bank,
        "syn_rms": syn_rms,
        "real_rms": real_rms,
        "rope_acc": rope_acc,
        "rope_ovr": rope_ovr,
        "attn_cases": attn_cases,
        "swiglu_recs": swiglu_recs,
    }


def _write_fused_rms_list(out, items: List[Dict[str, Any]]) -> None:
    out.write(struct.pack("<I", len(items)))
    for it in items:
        nb = it["name"].encode("ascii")
        out.write(struct.pack("<IIHH", len(nb), it["s_tok"], it["mant"], it["rshift"]))
        out.write(nb)
        out.write(struct.pack(f"<{VEC_LEN}i", *it["x_wide"]))
        out.write(struct.pack(f"<{VEC_LEN}b", *it["e_dyadic"]))
        out.write(struct.pack(f"<{VEC_LEN}B", *it["w_rows"]))
        out.write(struct.pack(f"<{VEC_LEN}h", *it["x_mig"]))
        out.write(struct.pack(f"<{NUM_LANES}i", *it["acc_lanes"]))
        out.write(struct.pack(f"<{NUM_LANES}d", *it["gemm_fp64"]))


def emit_binary(out) -> None:
    suite = build_suite()
    out.write(struct.pack("<IIIIII d", 0x53463037, NUM_LANES, W_ROWS, VEC_LEN, TILE_BC, D_HEAD, K_10))

    # Write 16 x 32 signed int8 weight bank
    flat_w = [w for row in suite["w_bank"] for w in row]
    out.write(struct.pack(f"<{W_ROWS * NUM_LANES}b", *flat_w))

    _write_fused_rms_list(out, suite["syn_rms"])
    _write_fused_rms_list(out, suite["real_rms"])

    for rope_list in (suite["rope_acc"], suite["rope_ovr"]):
        out.write(struct.pack("<I", len(rope_list)))
        for rec in rope_list:
            out.write(struct.pack("<BBBhhHhhdd", *rec))

    out.write(struct.pack("<I", len(suite["attn_cases"])))
    for it in suite["attn_cases"]:
        nb = it["name"].encode("ascii")
        ref = it["ref"]
        order = it["tile_order"]
        out.write(struct.pack("<IIII", len(nb), it["n"], it["tau"], len(order)))
        out.write(nb)
        out.write(struct.pack(f"<{len(order)}I", *order))
        out.write(struct.pack(f"<{len(it['streamed_scores'])}h", *it["streamed_scores"]))
        flat_v = [val for row in it["v_q10"] for val in row]
        out.write(struct.pack(f"<{len(flat_v)}h", *flat_v))
        out.write(struct.pack(f"<{D_HEAD}d", *it["fp64_out"]))
        out.write(struct.pack("<I", len(ref["tile_metas"])))
        for ts, rsc, dm in ref["tile_metas"]:
            out.write(struct.pack("<3B", ts, rsc, dm))
        wlist = ref["weights_out"]
        out.write(struct.pack("<I", len(wlist)))
        for wo, flg in wlist:
            out.write(struct.pack("<HB", wo, flg))
        out.write(struct.pack("<HHII", ref["mant"], ref["rshift"], ref["l_acc"], ref["rescales"]))
        out.write(struct.pack(f"<{D_HEAD}q", *ref["o_q10"]))

    out.write(struct.pack("<I", len(suite["swiglu_recs"])))
    for rec in suite["swiglu_recs"]:
        out.write(struct.pack("<BBhhhd", *rec))

    out.flush()


def cos_rmse(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    cos = dot / (na * nb) if (na > 0 and nb > 0) else 1.0
    rmse = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))
    mae = max(abs(x - y) for x, y in zip(a, b))
    return cos, rmse, mae


def self_check() -> None:
    suite = build_suite()
    print("=== Fused Deferred RMSNorm -> 32-Ch W4xA8 GEMM + Epilogue (REAL SmolLM2-135M) ===")
    for it in suite["real_rms"]:
        scale = it["mant"] / float(1 << it["rshift"])
        # a_gemm = x_mig >> 8 => scale relative to Q6.10 is 2^2 = 4.0
        y_hw = [(acc * scale) / 4.0 for acc in it["acc_lanes"]]
        c, r, m = cos_rmse(y_hw, it["gemm_fp64"])
        max_acc = max(abs(a) for a in it["acc_lanes"])
        print(
            f"  {it['name']:26s} s_tok={it['s_tok']:2d} max|acc|={max_acc:6d} | "
            f"32-ch fused GEMM epilogue cos={c:.8f} rmse={r:.6f} mae={m:.6f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-binary", action="store_true")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary(sys.stdout.buffer)
        return 0
    self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
