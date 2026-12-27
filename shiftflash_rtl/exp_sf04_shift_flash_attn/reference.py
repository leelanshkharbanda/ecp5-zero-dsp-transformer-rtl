#!/usr/bin/env python3
"""Bit-exact integer golden model and benchmark generator for sf_shift_flash_attn.

Matches rtl/sf_shift_flash_attn.sv cycle-for-cycle and bit-for-bit:
  - TILE_BC = 32, O_GUARD_BITS = 4
  - 4-term CSD log2(e): z = s + (s >>> 1) - (s >>> 4) + (s >>> 7) - (s >>> 9)
  - Integer-ceiling tile max: M_tile = (z_max_tile + 1023) >>> 10
  - Whole-tile V-skip: !is_first_row && (M_int - M_tile >= tau)
  - Exact power-of-2 rescale: !is_first_row && (M_tile > M_int), dM = clamp(M_tile - M_int, 0, 31)
  - Pass 2 weights: d_q10 = (M_int << 10) - z_j, k = d_q10 >> 10, f_idx = (d_q10 >> 5) & 0x1F
    * Element skip if k >= tau -> w = 0, elem_v_skip = 1
    * Else 32x12b midpoint 2^-f ROM shifted left by 4 and right by k (round-to-nearest)
  - Final normalization: 32-bit Tree LOD on l_acc + 64x12b midpoint 1/m ROM -> (inv_l_mant, inv_l_rshift)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from typing import Dict, List, Tuple

TILE_BC = 32
O_GUARD_BITS = 4
D_HEAD = 64

# 32x12b midpoint-centered 2^-f ROM: round(2^(-(i + 0.5) / 32) * 4096), values in [2070, 4052]
EXP_LUT: List[int] = [
    int(round((2.0 ** (-(i + 0.5) / 32.0)) * 4096.0)) for i in range(32)
]

# 64x12b midpoint-centered 1/m ROM: round(4096 / (1 + (i + 0.5) / 64)), values in [2056, 4064]
RECIP_LUT: List[int] = [
    int(round(4096.0 / (1.0 + (i + 0.5) / 64.0))) for i in range(64)
]


def s16(x: int) -> int:
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x


def clamp_s16(x: int) -> int:
    if x > 32767:
        return 32767
    if x < -32768:
        return -32768
    return int(x)


def csd_log2e_q10(s_q10: int) -> int:
    """4-term CSD log2(e) in signed 18-bit arithmetic (exact RTL match)."""
    s = s16(s_q10)
    # Python >> on negative ints is arithmetic right shift (same as Verilog >>> on signed)
    z = s + (s >> 1) - (s >> 4) + (s >> 7) - (s >> 9)
    return z


def round_rshift_u32(val: int, sh: int) -> int:
    """Round-to-nearest unsigned right shift matching RTL: (val >> sh) + bit(sh-1)."""
    if sh <= 0:
        return val & 0xFFFFFFFF
    if sh >= 32:
        return 0
    return ((val >> sh) + ((val >> (sh - 1)) & 1)) & 0xFFFFFFFF


def round_rshift_s64(val: int, sh: int) -> int:
    """Round-to-nearest signed arithmetic right shift for O_acc."""
    if sh <= 0:
        return val
    if sh >= 62:
        return 0
    return (val + (1 << (sh - 1))) >> sh


def weight_from_exp(exp_val: int, k: int, tau: int) -> Tuple[int, int]:
    """Compute (w_o, elem_v_skip_o) matching RTL Pass 2."""
    if k >= tau:
        return 0, 1
    w_raw = (exp_val << O_GUARD_BITS) & 0xFFFF
    if k == 0:
        return w_raw, 0
    if k >= 16:
        return 0, 0
    w = (w_raw >> k) + ((w_raw >> (k - 1)) & 1)
    return w & 0xFFFF, 0


def lod32(val: int) -> int:
    """Leading-one detector for unsigned 32-bit integer (returns 0..31)."""
    val &= 0xFFFFFFFF
    if val == 0:
        return 0
    return val.bit_length() - 1


def norm_from_l_acc(l_acc: int) -> Tuple[int, int]:
    """Compute (inv_l_mant_o [11:0], inv_l_rshift_o [5:0]) from 32-bit l_acc."""
    l_acc &= 0xFFFFFFFF
    e = lod32(l_acc)
    l_norm = (l_acc << (31 - e)) & 0xFFFFFFFF
    r_idx = (l_norm >> 25) & 0x3F
    inv_mant = RECIP_LUT[r_idx]
    inv_rshift = e + 12
    return inv_mant, inv_rshift


def dual_anchor_order(num_tiles: int) -> List[int]:
    if num_tiles <= 1:
        return [0]
    if num_tiles == 2:
        return [0, 1]
    return [0, num_tiles - 1] + list(range(num_tiles - 2, 0, -1))


def simulate_row_rtl_exact(
    scores_q10: List[int],
    v_q10: List[List[int]],
    tile_order: List[int],
    tau: int,
) -> Dict[str, object]:
    """Bit-exact scalar model of sf_shift_flash_attn + downstream O_acc."""
    n = len(scores_q10)
    d_h = len(v_q10[0])
    assert n % TILE_BC == 0

    m_int = 0
    l_acc = 0
    o_acc = [0] * d_h

    tile_metas: List[Tuple[int, int, int]] = []  # (tile_v_skip, rescale_en, dM)
    weights_out: List[Tuple[int, int, int, int]] = []  # (w_o, elem_v_skip, w_tstart, w_tend)

    tiles_skipped = 0
    elems_skipped = 0
    rescales = 0

    for step, tid in enumerate(tile_order):
        base = tid * TILE_BC
        is_first = (step == 0)
        z_tile = [csd_log2e_q10(scores_q10[base + j]) for j in range(TILE_BC)]
        z_max = max(z_tile)
        m_tile = (z_max + 1023) >> 10

        if is_first:
            tile_v_skip = 0
            rescale_en = 0
            dm = 0
            m_int = m_tile
        else:
            if (m_int - m_tile) >= tau:
                tile_v_skip = 1
                rescale_en = 0
                dm = 0
            elif m_tile > m_int:
                tile_v_skip = 0
                rescale_en = 1
                diff = m_tile - m_int
                dm = 31 if diff > 31 else diff
                m_int = m_tile
            else:
                tile_v_skip = 0
                rescale_en = 0
                dm = 0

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
            w_o, elem_skip = weight_from_exp(EXP_LUT[f_idx], k, tau)
            weights_out.append((w_o, elem_skip, 1 if j == 0 else 0, 1 if j == TILE_BC - 1 else 0))
            if elem_skip:
                elems_skipped += 1
            else:
                l_acc = (l_acc + w_o) & 0xFFFFFFFF
                vj = v_q10[base + j]
                for c in range(d_h):
                    o_acc[c] += w_o * vj[c]

    inv_mant, inv_rshift = norm_from_l_acc(l_acc)
    o_q10 = [round_rshift_s64(x * inv_mant, inv_rshift) for x in o_acc]

    return {
        "tile_metas": tile_metas,
        "weights_out": weights_out,
        "inv_l_mant": inv_mant,
        "inv_l_rshift": inv_rshift,
        "l_acc": l_acc,
        "o_q10": o_q10,
        "tiles_skipped": tiles_skipped,
        "tiles_total": len(tile_order),
        "elems_skipped": elems_skipped,
        "elems_total": n,
        "rescales": rescales,
    }


def fp64_attention(scores_q10: List[int], v_q10: List[List[int]]) -> List[float]:
    """Exact IEEE-754 FP64 attention reference on the quantized Q6.10 inputs."""
    n = len(scores_q10)
    d_h = len(v_q10[0])
    sf = [s / 1024.0 for s in scores_q10]
    smax = max(sf)
    exps = [math.exp(x - smax) for x in sf]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    out = [0.0] * d_h
    for j in range(n):
        pj = probs[j]
        vj = v_q10[j]
        for c in range(d_h):
            out[c] += pj * (vj[c] / 1024.0)
    return out


def gen_archetype_row(name: str, n: int, rng: random.Random) -> Tuple[List[int], List[List[int]]]:
    """Generate deterministic Q6.10 (scores, V) for the requested LLM attention archetype."""
    scores_f = [rng.gauss(0.0, 1.2) for _ in range(n)]
    if name == "sink_local":
        scores_f[0] += 13.0
        scores_f[1] += 4.5
        scores_f[2] += 3.0
        for d in range(16):
            scores_f[n - 1 - d] += 10.5 * math.exp(-d / 5.0)
    elif name == "pure_local":
        for d in range(16):
            scores_f[n - 1 - d] += 12.5 * math.exp(-d / 4.5)
    elif name == "mid_needle":
        scores_f[0] += 6.0
        for d in range(8):
            scores_f[n - 1 - d] += 5.5 * math.exp(-d / 3.0)
        needle_idx = (n // 2) + 7
        scores_f[needle_idx] += 14.5
        scores_f[needle_idx - 1] += 5.0
    elif name == "uniform":
        scores_f = [rng.gauss(0.0, 1.0) for _ in range(n)]
    elif name == "adv_26_rescale_ramp":
        # Dual-anchor order for N=1024 (32 tiles): [0, 31, 30, ..., 1]
        # Make steps 1..26 (tiles 31, 30, ..., 6) strictly increase M_tile by +1 per step -> 26 rescales!
        num_tiles = n // TILE_BC
        order = dual_anchor_order(num_tiles)
        scores_f = [-22.0] * n
        for step, tid in enumerate(order):
            base = tid * TILE_BC
            if step == 0:
                peak_s = -16.0
            elif step <= 26:
                # +0.72 in score => +1.04 in log2(e)*score => guarantees M_tile increases by >=1 each step!
                peak_s = -16.0 + 0.72 * step
            else:
                peak_s = -16.0 + 0.72 * 26 - 1.5 * (step - 26)
            for j in range(TILE_BC):
                # Deterministic spread within tile so max is at j=17 and others trail below
                offset = 0.0 if j == 17 else -0.15 * ((j * 7 + step) % 11) - 0.1
                scores_f[base + j] = peak_s + offset
    else:
        raise ValueError(f"Unknown archetype: {name}")

    scores_q10 = [clamp_s16(int(round(x * 1024.0))) for x in scores_f]
    v_q10 = [
        [clamp_s16(int(round(rng.gauss(0.0, 1.0) * 1024.0))) for _ in range(D_HEAD)]
        for _ in range(n)
    ]
    return scores_q10, v_q10


def build_benchmark_suite() -> List[Dict[str, object]]:
    """Build all 9 workloads (4 archetypes x {256, 1024} + adversarial 26-rescale ramp)."""
    rng = random.Random(20260401)
    configs = [
        ("sink_local_256", "sink_local", 256, 4, 11),
        ("pure_local_256", "pure_local", 256, 4, 11),
        ("mid_needle_256", "mid_needle", 256, 4, 11),
        ("uniform_256", "uniform", 256, 4, 11),
        ("sink_local_1024", "sink_local", 1024, 2, 13),
        ("pure_local_1024", "pure_local", 1024, 2, 13),
        ("mid_needle_1024", "mid_needle", 1024, 2, 13),
        ("uniform_1024", "uniform", 1024, 2, 13),
        ("adv_26_rescale_ramp_1024", "adv_26_rescale_ramp", 1024, 2, 13),
    ]
    suite = []
    for key, arch, n, num_rows, tau in configs:
        order = dual_anchor_order(n // TILE_BC)
        rows = []
        for _ in range(num_rows):
            scores_q10, v_q10 = gen_archetype_row(arch, n, rng)
            ref = simulate_row_rtl_exact(scores_q10, v_q10, order, tau)
            fp64_out = fp64_attention(scores_q10, v_q10)
            rows.append(
                {
                    "scores_q10": scores_q10,
                    "v_q10": v_q10,
                    "ref": ref,
                    "fp64_out": fp64_out,
                }
            )
        suite.append(
            {
                "name": key,
                "archetype": arch,
                "n": n,
                "tau": tau,
                "tile_order": order,
                "rows": rows,
            }
        )
    return suite


def emit_binary(out_stream) -> None:
    """Emit packed binary test vectors for Verilator tb_main.cpp."""
    suite = build_benchmark_suite()
    # Header: magic, num_workloads, d_head, tile_bc
    out_stream.write(struct.pack("<4I", 0x53463034, len(suite), D_HEAD, TILE_BC))
    for w in suite:
        name_b = w["name"].encode("ascii")
        order = w["tile_order"]
        rows = w["rows"]
        out_stream.write(
            struct.pack("<5I", len(name_b), w["n"], w["tau"], len(order), len(rows))
        )
        out_stream.write(name_b)
        out_stream.write(struct.pack(f"<{len(order)}I", *order))
        for r in rows:
            ref = r["ref"]
            # Streamed scores in tile_order (so TB can feed directly at II=1!)
            streamed_scores = []
            for tid in order:
                base = tid * TILE_BC
                streamed_scores.extend(r["scores_q10"][base : base + TILE_BC])
            out_stream.write(struct.pack(f"<{len(streamed_scores)}h", *streamed_scores))
            # V matrix in original token order [n][d_h]
            flat_v = [val for row_v in r["v_q10"] for val in row_v]
            out_stream.write(struct.pack(f"<{len(flat_v)}h", *flat_v))
            # FP64 golden attention output [d_h]
            out_stream.write(struct.pack(f"<{D_HEAD}d", *r["fp64_out"]))
            # Expected tile_metas: len(order) x (skip, rescale, dm)
            out_stream.write(struct.pack("<I", len(ref["tile_metas"])))
            for tskip, rsc, dm in ref["tile_metas"]:
                out_stream.write(struct.pack("<3B", tskip, rsc, dm))
            # Expected weights_out: num_w x (w_o [u16], elem_skip [u8], tstart [u8], tend [u8])
            wlist = ref["weights_out"]
            out_stream.write(struct.pack("<I", len(wlist)))
            for wo, eskip, tstart, tend in wlist:
                out_stream.write(struct.pack("<H3B", wo, eskip, tstart, tend))
            # Expected final norm + o_q10
            out_stream.write(
                struct.pack("<HHII", ref["inv_l_mant"], ref["inv_l_rshift"], ref["l_acc"], ref["rescales"])
            )
            out_stream.write(struct.pack(f"<{D_HEAD}q", *ref["o_q10"]))
    out_stream.flush()


def self_check() -> None:
    suite = build_benchmark_suite()
    summary = {}
    for w in suite:
        max_ae = 0.0
        sq_err = 0.0
        dot = 0.0
        na = 0.0
        nb = 0.0
        cnt = 0
        t_skip = 0
        t_tot = 0
        e_skip = 0
        e_tot = 0
        resc = 0
        for r in w["rows"]:
            ref = r["ref"]
            fp = r["fp64_out"]
            t_skip += ref["tiles_skipped"]
            t_tot += ref["tiles_total"]
            e_skip += ref["elems_skipped"]
            e_tot += ref["elems_total"]
            resc += ref["rescales"]
            for c in range(D_HEAD):
                act = ref["o_q10"][c] / 1024.0
                exp = fp[c]
                err = abs(act - exp)
                if err > max_ae:
                    max_ae = err
                sq_err += err * err
                dot += act * exp
                na += act * act
                nb += exp * exp
                cnt += 1
        mse = sq_err / cnt
        cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0 and nb > 0 else 1.0
        summary[w["name"]] = {
            "N": w["n"],
            "tau": w["tau"],
            "cosine": round(cos, 8),
            "rmse": round(math.sqrt(mse), 6),
            "max_abs_err": round(max_ae, 6),
            "tile_v_skip_pct": round(100.0 * t_skip / t_tot, 2),
            "elem_v_skip_pct": round(100.0 * e_skip / e_tot, 2),
            "rescales_per_row": round(resc / len(w["rows"]), 2),
        }
    print(json.dumps({"exp_lut_range": [min(EXP_LUT), max(EXP_LUT)], "recip_lut_range": [min(RECIP_LUT), max(RECIP_LUT)], "summary": summary}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-binary", action="store_true")
    parser.add_argument("--dump-luts", action="store_true")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary(sys.stdout.buffer)
        return 0
    if args.dump_luts:
        print("EXP_LUT =", EXP_LUT)
        print("RECIP_LUT =", RECIP_LUT)
        return 0
    self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
