#!/usr/bin/env python3
"""Bit-exact integer golden model for sf_flash_attn_dsp_baseline.

Conventional Multiplier-Rescaled Online FlashAttention Softmax baseline:
  - 4x MULT18X18D DSP multipliers:
      1) z = (s * log2e_q12 + 2048) >>> 12             (1 DSP)
      2) l_acc_rescaled = l_acc * exp_diff             (1 DSP)
      3) o_lane0_rescaled = o_lane0 * exp_diff         (1 DSP)
      4) o_lane1_rescaled = o_lane1 * exp_diff         (1 DSP)
  - Exact fractional running max m_q10 (no integer ceiling, no whole-tile V-skip!)
  - Same 32x12b midpoint 2^-f ROM, same 32-bit Tree LOD + 64x12b 1/m ROM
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
LOG2E_Q12 = 5909  # round(log2(e) * 4096) = 5909 -> 1.442626953

EXP_LUT: List[int] = [
    int(round((2.0 ** (-(i + 0.5) / 32.0)) * 4096.0)) for i in range(32)
]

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


def clamp_s18(x: int) -> int:
    if x > 131071:
        return 131071
    if x < -131072:
        return -131072
    return int(x)


def dsp_log2e_q10(s_q10: int, log2e_q12: int = LOG2E_Q12) -> int:
    prod = s16(s_q10) * s16(log2e_q12)
    return (prod + 2048) >> 12


def exp2_q12_from_delta_q10(delta_q10: int) -> int:
    """Compute unsigned 12-bit Q0.12 exp_diff = 2^(-delta_q10 / 1024)."""
    if delta_q10 <= 0:
        return 4095
    k = delta_q10 >> 10
    f_idx = (delta_q10 >> 5) & 0x1F
    if k >= 12:
        return 0
    ev = EXP_LUT[f_idx]
    if k == 0:
        return ev
    return (ev >> k) + ((ev >> (k - 1)) & 1)


def weight_from_d_q10(d_q10: int) -> int:
    if d_q10 < 0:
        d_q10 = 0
    k = (d_q10 >> 10) & 0xFF
    f_idx = (d_q10 >> 5) & 0x1F
    if k >= 16:
        return 0
    w_raw = (EXP_LUT[f_idx] << O_GUARD_BITS) & 0xFFFF
    if k == 0:
        return w_raw
    return ((w_raw >> k) + ((w_raw >> (k - 1)) & 1)) & 0xFFFF


def dsp_rescale_l_acc(l_acc: int, exp_diff: int) -> int:
    """17x12 unsigned DSP rescale matching RTL coarse-shift + 1 MULT18X18D."""
    l_acc &= 0x0FFFFFFF  # 28-bit unsigned
    if (l_acc >> 25) != 0:
        sh = 12
        l_mant = (l_acc >> 12) & 0x1FFFF
    elif (l_acc >> 21) != 0:
        sh = 8
        l_mant = (l_acc >> 8) & 0x1FFFF
    elif (l_acc >> 17) != 0:
        sh = 4
        l_mant = (l_acc >> 4) & 0x1FFFF
    else:
        sh = 0
        l_mant = l_acc & 0x1FFFF
    prod = l_mant * exp_diff
    scaled = (prod + 2048) >> 12
    return (scaled << sh) & 0x0FFFFFFF


def dsp_rescale_o_lane(o_lane_s18: int, exp_diff: int) -> int:
    """18x14 signed DSP lane rescaler matching RTL."""
    o_lane_s18 = clamp_s18(o_lane_s18)
    prod = o_lane_s18 * exp_diff
    return clamp_s18((prod + 2048) >> 12)


def round_rshift_s64(val: int, sh: int) -> int:
    if sh <= 0:
        return val
    if sh >= 62:
        return 0
    return (val + (1 << (sh - 1))) >> sh


def lod32(val: int) -> int:
    val &= 0xFFFFFFFF
    if val == 0:
        return 0
    return val.bit_length() - 1


def norm_from_l_acc(l_acc: int) -> Tuple[int, int]:
    l_acc &= 0xFFFFFFFF
    e = lod32(l_acc)
    l_norm = (l_acc << (31 - e)) & 0xFFFFFFFF
    r_idx = (l_norm >> 25) & 0x3F
    return RECIP_LUT[r_idx], e + 12


def forward_order(num_tiles: int) -> List[int]:
    return list(range(num_tiles))


def dual_anchor_order(num_tiles: int) -> List[int]:
    if num_tiles <= 1:
        return [0]
    if num_tiles == 2:
        return [0, 1]
    return [0, num_tiles - 1] + list(range(num_tiles - 2, 0, -1))


def simulate_row_dsp_exact(
    scores_q10: List[int],
    v_q10: List[List[int]],
    tile_order: List[int],
) -> Dict[str, object]:
    n = len(scores_q10)
    d_h = len(v_q10[0])

    m_cur = 0
    l_row_acc = 0
    o_acc = [0] * d_h

    tile_metas: List[Tuple[int, int]] = []  # (rescale_en, exp_diff)
    weights_out: List[Tuple[int, int, int]] = []  # (w_o, tstart, tend)
    rescales = 0

    for step, tid in enumerate(tile_order):
        base = tid * TILE_BC
        is_first = (step == 0)
        z_tile = [dsp_log2e_q10(scores_q10[base + j]) for j in range(TILE_BC)]
        z_max = max(z_tile)

        if is_first:
            rescale_en = 0
            exp_diff = 4095
            m_cur = z_max
        elif z_max > m_cur:
            rescale_en = 1
            exp_diff = exp2_q12_from_delta_q10(z_max - m_cur)
            m_cur = z_max
        else:
            rescale_en = 0
            exp_diff = 4095

        tile_metas.append((rescale_en, exp_diff))

        if is_first:
            l_row_acc = 0
            o_acc = [0] * d_h
        elif rescale_en:
            rescales += 1
            l_row_acc = dsp_rescale_l_acc(l_row_acc, exp_diff)
            o_acc = [round_rshift_s64(x * exp_diff, 12) for x in o_acc]

        l_tile_acc = 0
        for j in range(TILE_BC):
            d_q10 = m_cur - z_tile[j]
            w_o = weight_from_d_q10(d_q10)
            weights_out.append((w_o, 1 if j == 0 else 0, 1 if j == TILE_BC - 1 else 0))
            l_tile_acc += w_o
            vj = v_q10[base + j]
            for c in range(d_h):
                o_acc[c] += w_o * vj[c]

        l_row_acc = (l_row_acc + l_tile_acc) & 0x0FFFFFFF

    inv_mant, inv_rshift = norm_from_l_acc(l_row_acc)
    o_q10 = [round_rshift_s64(x * inv_mant, inv_rshift) for x in o_acc]

    return {
        "tile_metas": tile_metas,
        "weights_out": weights_out,
        "inv_l_mant": inv_mant,
        "inv_l_rshift": inv_rshift,
        "l_acc": l_row_acc,
        "o_q10": o_q10,
        "rescales": rescales,
    }


def fp64_attention(scores_q10: List[int], v_q10: List[List[int]]) -> List[float]:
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
        num_tiles = n // TILE_BC
        order = dual_anchor_order(num_tiles)
        scores_f = [-22.0] * n
        for step, tid in enumerate(order):
            base = tid * TILE_BC
            if step == 0:
                peak_s = -16.0
            elif step <= 26:
                peak_s = -16.0 + 0.72 * step
            else:
                peak_s = -16.0 + 0.72 * 26 - 1.5 * (step - 26)
            for j in range(TILE_BC):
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


def build_benchmark_suite() -> Tuple[List[Dict[str, object]], List[Tuple[int, int, int, int, int]]]:
    rng = random.Random(20260401)
    configs = [
        ("sink_local_256", "sink_local", 256, 4),
        ("pure_local_256", "pure_local", 256, 4),
        ("mid_needle_256", "mid_needle", 256, 4),
        ("uniform_256", "uniform", 256, 4),
        ("sink_local_1024", "sink_local", 1024, 2),
        ("pure_local_1024", "pure_local", 1024, 2),
        ("mid_needle_1024", "mid_needle", 1024, 2),
        ("uniform_1024", "uniform", 1024, 2),
        ("adv_26_rescale_ramp_1024", "adv_26_rescale_ramp", 1024, 2),
    ]
    suite = []
    for key, arch, n, num_rows in configs:
        order = dual_anchor_order(n // TILE_BC)
        rows = []
        for _ in range(num_rows):
            scores_q10, v_q10 = gen_archetype_row(arch, n, rng)
            ref = simulate_row_dsp_exact(scores_q10, v_q10, order)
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
                "tile_order": order,
                "rows": rows,
            }
        )

    # Also build 256 random 2-lane O_acc DSP rescaler vectors for direct bit-exact verification
    o_lane_vecs = []
    for _ in range(256):
        o0 = rng.randint(-131072, 131071)
        o1 = rng.randint(-131072, 131071)
        ed = rng.randint(0, 4095)
        r0 = dsp_rescale_o_lane(o0, ed)
        r1 = dsp_rescale_o_lane(o1, ed)
        o_lane_vecs.append((o0, o1, ed, r0, r1))

    return suite, o_lane_vecs


def emit_binary(out_stream) -> None:
    suite, o_lane_vecs = build_benchmark_suite()
    out_stream.write(
        struct.pack("<5I", 0x53463044, len(suite), D_HEAD, TILE_BC, len(o_lane_vecs))
    )
    for o0, o1, ed, r0, r1 in o_lane_vecs:
        out_stream.write(struct.pack("<iiHii", o0, o1, ed, r0, r1))

    for w in suite:
        name_b = w["name"].encode("ascii")
        order = w["tile_order"]
        rows = w["rows"]
        out_stream.write(struct.pack("<4I", len(name_b), w["n"], len(order), len(rows)))
        out_stream.write(name_b)
        out_stream.write(struct.pack(f"<{len(order)}I", *order))
        for r in rows:
            ref = r["ref"]
            streamed_scores = []
            for tid in order:
                base = tid * TILE_BC
                streamed_scores.extend(r["scores_q10"][base : base + TILE_BC])
            out_stream.write(struct.pack(f"<{len(streamed_scores)}h", *streamed_scores))
            flat_v = [val for row_v in r["v_q10"] for val in row_v]
            out_stream.write(struct.pack(f"<{len(flat_v)}h", *flat_v))
            out_stream.write(struct.pack(f"<{D_HEAD}d", *r["fp64_out"]))
            out_stream.write(struct.pack("<I", len(ref["tile_metas"])))
            for rsc, ed in ref["tile_metas"]:
                out_stream.write(struct.pack("<BH", rsc, ed))
            wlist = ref["weights_out"]
            out_stream.write(struct.pack("<I", len(wlist)))
            for wo, tstart, tend in wlist:
                out_stream.write(struct.pack("<HBB", wo, tstart, tend))
            out_stream.write(
                struct.pack("<HHII", ref["inv_l_mant"], ref["inv_l_rshift"], ref["l_acc"], ref["rescales"])
            )
            out_stream.write(struct.pack(f"<{D_HEAD}q", *ref["o_q10"]))
    out_stream.flush()


def self_check() -> None:
    suite, _ = build_benchmark_suite()
    summary = {}
    for w in suite:
        max_ae = 0.0
        sq_err = 0.0
        dot = 0.0
        na = 0.0
        nb = 0.0
        cnt = 0
        resc = 0
        for r in w["rows"]:
            ref = r["ref"]
            fp = r["fp64_out"]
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
            "cosine": round(cos, 8),
            "rmse": round(math.sqrt(mse), 6),
            "max_abs_err": round(max_ae, 6),
            "tile_v_skip_pct": 0.0,
            "rescales_per_row": round(resc / len(w["rows"]), 2),
        }
    print(json.dumps(summary, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-binary", action="store_true")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary(sys.stdout.buffer)
        return 0
    self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
