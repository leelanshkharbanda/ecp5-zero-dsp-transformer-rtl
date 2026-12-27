#!/usr/bin/env python3
"""Independent exact integer golden model & test vector generator for
sf_unified_nongemm_top (ShiftFlash-Former Experiment SF06).

Models ALL 4 physically resource-shared zero-DSP non-GEMM engines bit-for-bit:
  - Mode 0: Deferred RMSNorm + Dyadic Gamma-Migration (4-bit s_tok 0..15,
            32-bit Q22.10 wide residual stream {data_b_i, data_a_i} covering
            massive activations up to |x| = 1,048,576 with zero clipping)
  - Mode 1: Dual-Anchor Shift-FlashAttn (TILE_BC=32, O_GUARD_BITS=4)
  - Mode 2: BAM-32 10-Stage Circular CORDIC-RoPE (phase accumulator & override)
  - Mode 3: Unified Q6.10 SiLU / GELU / SwiGLU / GEGLU

Loads real exported SmolLM2-135M tensors from
`research_eval/real_vectors/smollm2_real_vectors.json` alongside synthetic
full-layer back-to-back II=1 workloads and streams a packed binary bundle via
`--emit-binary` to `tb/tb_main.cpp`.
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
# Shared & Per-Engine Exact LUTs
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


# -----------------------------------------------------------------------------
# Mode 0: Deferred RMSNorm + Dyadic Gamma-Migration (4-bit s_tok, 32-bit input)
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


def rmsnorm_token_exact(
    x_wide_vec: Sequence[int],
    s_tok: int,
    e_dyadic_vec: Sequence[int],
) -> Dict[str, Any]:
    assert len(x_wide_vec) == VEC_LEN and len(e_dyadic_vec) == VEC_LEN
    assert 0 <= s_tok <= 15
    x_sh_list: List[int] = []
    x_mig_list: List[int] = []
    sum_sq = 0
    for xw, ed in zip(x_wide_vec, e_dyadic_vec):
        assert -4 <= ed <= 3
        xw_s = s32(xw)
        x_sh = s16((xw_s >> s_tok) & 0xFFFF)
        shifted = (x_sh << ed) if ed >= 0 else (x_sh >> (-ed))
        x_mig = sat16(shifted)
        x_sh_list.append(x_sh)
        x_mig_list.append(x_mig)
        sum_sq += dyn_compress_sq(abs(x_sh))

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
    v_norm = (v_stat << (31 - e)) & 0xFFFFFFFF
    r_idx = (v_norm >> 25) & 0x3F
    parity = e & 1
    mant = RSQRT_LUT[(parity << 6) | r_idx]
    rshift = 2 + (e >> 1)
    return {
        "x_sh": x_sh_list,
        "x_mig": x_mig_list,
        "v_stat": v_stat,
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
    weights_out: List[Tuple[int, int]] = []  # (w_o, flags_5b)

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
# Build Synthetic Full-Layer + Real SmolLM2-135M Test Suite
# -----------------------------------------------------------------------------
def build_suite() -> Dict[str, Any]:
    rng = random.Random(20260606)

    # 1. Synthetic Full-Layer Sequence (RMSNorm -> RoPE -> FlashAttn -> RMSNorm -> SwiGLU)
    # 1a. Synthetic RMSNorm (6 tokens: normal s=0, s=1, outlier s=3, massive s=11, ultra 1M s=15, all-zero s=0)
    syn_rms_specs = [
        ("syn_normal_s0", 0, 1.2, 0.0, False),
        ("syn_normal_s1", 1, 2.5, 0.0, False),
        ("syn_outlier_s3", 3, 1.5, 180.0, False),
        ("syn_massive_20k_s11", 11, 2.0, 20050.0, False),
        ("syn_extreme_1m_s15", 15, 5.0, 950000.0, False),
        ("syn_all_zero_s0", 0, 0.0, 0.0, True),
    ]
    syn_rms = []
    for name, s_tok, sigma, spike, all_zero in syn_rms_specs:
        x_real = [0.0 if all_zero else rng.gauss(0.0, sigma) for _ in range(VEC_LEN)]
        if spike > 0.0:
            x_real[0] = spike
            x_real[137] = -0.61 * spike
            x_real[507] = 0.37 * spike
        e_d = [rng.randint(-3, 2) for _ in range(VEC_LEN)]
        x_wide = [int(round(v * SCALE_Q610)) for v in x_real]
        # Keep inside signed 31-bit so x_wide >>> s_tok fits in signed 16-bit
        res = rmsnorm_token_exact(x_wide, s_tok, e_d)
        rms_fp = math.sqrt(sum(v * v for v in x_real) / VEC_LEN + EPS_FP64)
        y_fp = [v / rms_fp for v in x_real]
        syn_rms.append({
            "name": name,
            "s_tok": s_tok,
            "x_wide": x_wide,
            "e_dyadic": e_d,
            "gamma_res": [1.0] * VEC_LEN,
            "x_mig": res["x_mig"],
            "x_sh": res["x_sh"],
            "mant": res["mant"],
            "rshift": res["rshift"],
            "y_fp_plain": y_fp,
            "y_fp_gamma": y_fp,
        })

    # 1b. Synthetic RoPE (accumulator streaming 64 tokens x 32 pairs + phase_clr + 256 override edge pairs)
    syn_rope_acc = []
    phase_acc = [0] * NUM_ROPE_PAIRS
    for tok in range(64):
        for k in range(NUM_ROPE_PAIRS):
            xq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
            yq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = cordic_rope_exact(xq, yq, bam16)
            fx, fy = fp64_rope(xq / SCALE_Q610, yq / SCALE_Q610, tok * THETA_FP64[k])
            syn_rope_acc.append((k, 1, 0, xq, yq, bam16, gx, gy, fx, fy))
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    syn_rope_ovr = []
    for i in range(256):
        xq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
        yq = sat16(int(round(rng.gauss(0.0, 2.0) * SCALE_Q610)))
        pos = [0, 17, 255, 2047, 32767, 131071, 1048575][i % 7]
        k = i % NUM_ROPE_PAIRS
        bam16 = bam16_at_pos(pos, k)
        gx, gy = cordic_rope_exact(xq, yq, bam16)
        fx, fy = fp64_rope(xq / SCALE_Q610, yq / SCALE_Q610, pos * THETA_FP64[k])
        syn_rope_ovr.append((k, 0, 1, xq, yq, bam16, gx, gy, fx, fy))

    # 1c. Synthetic FlashAttn (3 rows x N=256, tau=10: sink+local, mid-needle with rescale, uniform)
    syn_attn = []
    order_256 = dual_anchor_order(256 // TILE_BC)
    for arch in ("sink_local", "mid_needle_rescale", "uniform"):
        scores_f = [rng.gauss(0.0, 1.2) for _ in range(256)]
        if arch == "sink_local":
            scores_f[0] += 13.0
            for d in range(8):
                scores_f[255 - d] += 9.5 * math.exp(-d / 4.0)
        elif arch == "mid_needle_rescale":
            scores_f[0] += 4.0
            scores_f[135] += 14.5
        scores_q10 = [sat16(int(round(v * SCALE_Q610))) for v in scores_f]
        v_q10 = [
            [sat16(int(round(rng.gauss(0.0, 1.0) * SCALE_Q610))) for _ in range(D_HEAD)]
            for _ in range(256)
        ]
        ref = flash_attn_row_exact(scores_q10, v_q10, order_256, tau=10)
        fp_out = fp64_attention([s / SCALE_Q610 for s in scores_q10], [[vv / SCALE_Q610 for vv in row] for row in v_q10])
        streamed_scores = []
        for tid in order_256:
            streamed_scores.extend(scores_q10[tid * TILE_BC : (tid + 1) * TILE_BC])
        syn_attn.append({
            "name": f"syn_{arch}",
            "n": 256,
            "tau": 10,
            "tile_order": order_256,
            "streamed_scores": streamed_scores,
            "v_q10": v_q10,
            "ref": ref,
            "fp64_out": fp_out,
        })

    # 1d. Synthetic SwiGLU / GELU / SiLU / GEGLU (4096 interleaved II=1 vectors)
    syn_swiglu = []
    corners = [-32768, -8192, -1024, 0, 1024, 4096, 8192, 32767]
    for i in range(4096):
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
        syn_swiglu.append((sub, g, u, gold, is_act, fp_val))

    # -------------------------------------------------------------------------
    # 2. REAL SmolLM2-135M Tensors (loaded from smollm2_real_vectors.json!)
    # -------------------------------------------------------------------------
    real_data = json.loads(REAL_VECTORS_PATH.read_text(encoding="utf-8"))

    # 2a. Real SmolLM2-135M RMSNorm (all 4 tokens, including Layer 12 Token 0 |x|=20,049.58 with s_tok=11!)
    real_rms = []
    for entry in real_data["rmsnorm_vectors"]:
        x_real = entry["x"]
        gamma = entry["gamma"]
        s_tok = choose_s_tok_safe(x_real)
        if entry["name"] == "massive_activation_peak":
            assert s_tok == 11, f"Expected s_tok=11 for massive_activation_peak, got {s_tok}"
        e_d, gamma_res = dyadic_decompose_gamma(gamma)
        x_wide = [int(round(v * SCALE_Q610)) for v in x_real]
        res = rmsnorm_token_exact(x_wide, s_tok, e_d)
        rms_fp = math.sqrt(sum(v * v for v in x_real) / VEC_LEN + entry.get("eps", EPS_FP64))
        y_fp_plain = [v / rms_fp for v in x_real]
        y_fp_gamma = [yp * g for yp, g in zip(y_fp_plain, gamma)]
        real_rms.append({
            "name": entry["name"],
            "layer": entry["layer"],
            "pos": entry["pos"],
            "max_abs_x": max(abs(v) for v in x_real),
            "s_tok": s_tok,
            "x_wide": x_wide,
            "e_dyadic": e_d,
            "gamma_res": gamma_res,
            "x_mig": res["x_mig"],
            "x_sh": res["x_sh"],
            "mant": res["mant"],
            "rshift": res["rshift"],
            "y_fp_plain": y_fp_plain,
            "y_fp_gamma": y_fp_gamma,
        })

    # 2b. Real SmolLM2-135M RoPE (4 real Q vectors at pos=255 + 16 real K vectors from both KV banks)
    real_rope = []
    for row in real_data["attention_rows"]:
        q = row["q_fp32_r4"]
        pos = row["query_pos"]
        for k in range(NUM_ROPE_PAIRS):
            xq = sat16(int(round(q[2 * k] * SCALE_Q610)))
            yq = sat16(int(round(q[2 * k + 1] * SCALE_Q610)))
            bam16 = bam16_at_pos(pos, k)
            gx, gy = cordic_rope_exact(xq, yq, bam16)
            fx, fy = fp64_rope(q[2 * k], q[2 * k + 1], pos * THETA_FP64[k])
            real_rope.append((k, 0, 1, xq, yq, bam16, gx, gy, fx, fy))
    for bank in real_data["attention_kv_banks"]:
        scale_in = float(bank["fixed_scale"])  # 256.0
        for pos in (0, 1, 15, 63, 127, 191, 240, 255):
            kvec = bank["K_int"][pos]
            for k in range(NUM_ROPE_PAIRS):
                xf = kvec[2 * k] / scale_in
                yf = kvec[2 * k + 1] / scale_in
                xq = sat16(int(round(xf * SCALE_Q610)))
                yq = sat16(int(round(yf * SCALE_Q610)))
                bam16 = bam16_at_pos(pos, k)
                gx, gy = cordic_rope_exact(xq, yq, bam16)
                fx, fy = fp64_rope(xf, yf, pos * THETA_FP64[k])
                real_rope.append((k, 0, 1, xq, yq, bam16, gx, gy, fx, fy))

    # 2c. Real SmolLM2-135M Attention Rows (all 4 rows, N=256, dual-anchor order, tau=10)
    real_attn = []
    for row in real_data["attention_rows"]:
        bank = real_data["attention_kv_banks"][row["kv_bank_idx"]]
        v_scale = float(bank["fixed_scale"])  # 256.0 -> multiply Q8.8 by 4 for Q6.10!
        n = row["N"]
        order = dual_anchor_order(n // TILE_BC)
        tau = int(math.ceil(math.log2(n))) + 2  # delta=2 -> tau=10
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
        real_attn.append({
            "name": row["name"],
            "n": n,
            "tau": tau,
            "tile_order": order,
            "streamed_scores": streamed_scores,
            "v_q10": v_q10,
            "ref": ref,
            "fp64_out": fp_out,
        })

    # 2d. Real SmolLM2-135M SwiGLU vectors (all 4 vectors x 1536 = 6144 real pairs!)
    real_swiglu = []
    for entry in real_data["swiglu_vectors"]:
        gates = entry["gate_q610"]
        ups = entry["up_q610"]
        recs = []
        for g, u in zip(gates, ups):
            gold = swiglu_exact(2, g, u)
            gf, uf = g / SCALE_Q610, u / SCALE_Q610
            fp_val = fp64_silu_scalar(gf) * uf
            # Unclipped FP64 inside Q6.10 active range
            is_act = 1 if (-31.9 <= fp_val <= 31.9) else 0
            recs.append((2, g, u, gold, is_act, fp_val))
        real_swiglu.append({
            "name": entry["name"],
            "layer": entry["layer"],
            "pos": entry["pos"],
            "recs": recs,
        })

    return {
        "syn_rms": syn_rms,
        "syn_rope_acc": syn_rope_acc,
        "syn_rope_ovr": syn_rope_ovr,
        "syn_attn": syn_attn,
        "syn_swiglu": syn_swiglu,
        "real_rms": real_rms,
        "real_rope": real_rope,
        "real_attn": real_attn,
        "real_swiglu": real_swiglu,
    }


def _write_rms_list(out, items: List[Dict[str, Any]]) -> None:
    out.write(struct.pack("<I", len(items)))
    for it in items:
        nb = it["name"].encode("ascii")
        out.write(struct.pack("<IIHH", len(nb), it["s_tok"], it["mant"], it["rshift"]))
        out.write(nb)
        out.write(struct.pack(f"<{VEC_LEN}i", *it["x_wide"]))
        out.write(struct.pack(f"<{VEC_LEN}b", *it["e_dyadic"]))
        out.write(struct.pack(f"<{VEC_LEN}h", *it["x_mig"]))
        out.write(struct.pack(f"<{VEC_LEN}h", *it["x_sh"]))
        out.write(struct.pack(f"<{VEC_LEN}d", *it["gamma_res"]))
        out.write(struct.pack(f"<{VEC_LEN}d", *it["y_fp_plain"]))
        out.write(struct.pack(f"<{VEC_LEN}d", *it["y_fp_gamma"]))


def _write_rope_list(out, items: List[Tuple[int, int, int, int, int, int, int, int, float, float]]) -> None:
    out.write(struct.pack("<I", len(items)))
    for rec in items:
        out.write(struct.pack("<BBBhhHhhdd", *rec))


def _write_attn_list(out, items: List[Dict[str, Any]]) -> None:
    out.write(struct.pack("<I", len(items)))
    for it in items:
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


def _write_swiglu_recs(out, recs: List[Tuple[int, int, int, int, int, float]]) -> None:
    out.write(struct.pack("<I", len(recs)))
    for sub, g, u, gold, is_act, fpv in recs:
        out.write(struct.pack("<BBhhhd", sub, is_act, g, u, gold, fpv))


def emit_binary(out) -> None:
    suite = build_suite()
    out.write(struct.pack("<IIII d", 0x53463036, VEC_LEN, TILE_BC, D_HEAD, K_10))
    _write_rms_list(out, suite["syn_rms"])
    _write_rope_list(out, suite["syn_rope_acc"])
    _write_rope_list(out, suite["syn_rope_ovr"])
    _write_attn_list(out, suite["syn_attn"])
    _write_swiglu_recs(out, suite["syn_swiglu"])

    # Real SmolLM2-135M section
    _write_rms_list(out, suite["real_rms"])
    _write_rope_list(out, suite["real_rope"])
    _write_attn_list(out, suite["real_attn"])
    out.write(struct.pack("<I", len(suite["real_swiglu"])))
    for grp in suite["real_swiglu"]:
        nb = grp["name"].encode("ascii")
        out.write(struct.pack("<III", len(nb), grp["layer"], grp["pos"]))
        out.write(nb)
        _write_swiglu_recs(out, grp["recs"])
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
    print("=== REAL SmolLM2-135M RMSNorm ===")
    for it in suite["real_rms"]:
        scale = it["mant"] / float(1 << it["rshift"])
        y_plain = [(xs * scale) / SCALE_Q610 for xs in it["x_sh"]]
        y_gam = [(xm * gr * scale) / SCALE_Q610 for xm, gr in zip(it["x_mig"], it["gamma_res"])]
        cp, rp, mp = cos_rmse(y_plain, it["y_fp_plain"])
        cg, rg, mg = cos_rmse(y_gam, it["y_fp_gamma"])
        print(
            f"  {it['name']:26s} s_tok={it['s_tok']:2d} max|x|={it['max_abs_x']:10.2f} | "
            f"plain cos={cp:.8f} rmse={rp:.6f} | dyadic_gamma cos={cg:.8f} rmse={rg:.6f}"
        )
    print("=== REAL SmolLM2-135M Shift-FlashAttn ===")
    for it in suite["real_attn"]:
        ref = it["ref"]
        o_hw = [v / SCALE_Q610 for v in ref["o_q10"]]
        c, r, m = cos_rmse(o_hw, it["fp64_out"])
        print(
            f"  {it['name']:32s} skip={ref['tiles_skipped']}/{ref['tiles_total']} "
            f"resc={ref['rescales']} | cos={c:.8f} rmse={r:.6f} mae={m:.6f}"
        )
    print("=== REAL SmolLM2-135M CORDIC-RoPE ===")
    hw_v, fp_v = [], []
    for _, _, _, _, _, _, gx, gy, fx, fy in suite["real_rope"]:
        hw_v.extend([(gx / SCALE_Q610) * INV_K10, (gy / SCALE_Q610) * INV_K10])
        fp_v.extend([fx, fy])
    c, r, m = cos_rmse(hw_v, fp_v)
    print(f"  {len(suite['real_rope'])} real Q/K pairs | cos={c:.8f} rmse={r:.6f} mae={m:.6f}")
    print("=== REAL SmolLM2-135M SwiGLU ===")
    for grp in suite["real_swiglu"]:
        hw_all = [rec[3] / SCALE_Q610 for rec in grp["recs"]]
        fp_all = [rec[5] for rec in grp["recs"]]
        hw_act = [rec[3] / SCALE_Q610 for rec in grp["recs"] if rec[4]]
        fp_act = [rec[5] for rec in grp["recs"] if rec[4]]
        ca, ra, ma = cos_rmse(hw_act, fp_act)
        c0, r0, m0 = cos_rmse(hw_all, fp_all)
        print(
            f"  {grp['name']:20s} n_act={len(hw_act):4d}/{len(hw_all)} | "
            f"in_range cos={ca:.8f} rmse={ra:.6f} | full cos={c0:.8f} rmse={r0:.6f}"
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
