#!/usr/bin/env python3
"""Independent Python golden integer model & FP64 reference for sf_swiglu_core.

Modes:
  0: SiLU(gate)                  (Q6.10 -> Q6.10, all 65,536 codes)
  1: GELU(gate)                  (Q6.10 -> Q6.10, all 65,536 codes)
  2: SwiGLU(gate, up)            (Q6.10 x Q6.10 -> Q6.10, 16,384 deterministic pairs)

Binary stream protocol (--emit-binary) for Verilator testbench:
  Header: uint32 n_silu (65536), uint32 n_gelu (65536), uint32 n_swiglu (16384), uint32 n_stream (4096)
  Section 1 (SiLU):   n_silu   records of (int16 gate, int16 gold_y, float64 fp64_y)
  Section 2 (GELU):   n_gelu   records of (int16 gate, int16 gold_y, float64 fp64_y)
  Section 3 (SwiGLU): n_swiglu records of (int16 gate, int16 up, int16 gold_y, uint16 is_active, float64 fp64_y)
  Section 4 (Stream): n_stream records of (uint8 mode, int16 gate, int16 up, int16 gold_y)
"""

from __future__ import annotations

import argparse
import math
import struct
import sys

import numpy as np

SCALE = 1024.0
GRID_STEP_RAW = 128
FRACTION_BITS = 4
FRACTION_QUANTUM_RAW = 8
ROM_SCALE = 256.0
INT16_MIN = -32768
INT16_MAX = 32767

GELU_VALUES = np.array(
    [
        0, 15, 26, 34, 40, 43, 44, 43, 41, 37, 34, 29, 26, 21, 18, 14,
        12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0,
    ],
    dtype=np.int64,
)


def silu_rom_values() -> np.ndarray:
    nodes = np.arange(65, dtype=np.float64) * (GRID_STEP_RAW / SCALE)
    correction = nodes / (1.0 + np.exp(nodes))
    rounded = np.floor(correction * ROM_SCALE + 0.5).astype(np.int64)
    rounded[-1] = 0
    return rounded[:-1]


def rom_tables(is_gelu: bool) -> tuple[np.ndarray, np.ndarray]:
    vals = GELU_VALUES if is_gelu else silu_rom_values()
    ext = np.concatenate((vals, np.array([0], dtype=np.int64)))
    return vals, np.diff(ext)


def fp64_silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = x[pos] / (1.0 + np.exp(-x[pos]))
    neg = ~pos
    ex = np.exp(x[neg])
    out[neg] = x[neg] * ex / (1.0 + ex)
    return out


def fp64_gelu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    erf_vals = np.fromiter(
        (math.erf(float(v) * inv_sqrt2) for v in x.flat),
        dtype=np.float64,
        count=x.size,
    ).reshape(x.shape)
    return 0.5 * x * (1.0 + erf_vals)


def golden_activation_q610(raw_codes: np.ndarray, is_gelu: bool) -> np.ndarray:
    raw = np.asarray(raw_codes, dtype=np.int64)
    mag = np.abs(raw)
    frac = (mag % GRID_STEP_RAW) // FRACTION_QUANTUM_RAW
    vals, deltas = rom_tables(is_gelu)
    intervals = 32 if is_gelu else 64
    tail_raw = 4096 if is_gelu else 8192

    idx = np.minimum(mag // GRID_STEP_RAW, intervals - 1)
    numerator = (vals[idx] << FRACTION_BITS) + deltas[idx] * frac
    corr = (numerator + 2) >> 2
    out = np.where(raw >= 0, mag - corr, -corr)
    tail = mag >= tail_raw
    out = np.where(tail, np.where(raw >= 0, raw, 0), out)
    return out.astype(np.int64)


def golden_swiglu_q610(gate_raw: np.ndarray, up_raw: np.ndarray, is_gelu: bool = False) -> np.ndarray:
    act = golden_activation_q610(gate_raw, is_gelu=is_gelu)
    up = np.asarray(up_raw, dtype=np.int64)
    prod_rnd = act * up + 512
    scaled = prod_rnd >> 10
    return np.clip(scaled, INT16_MIN, INT16_MAX).astype(np.int64)


def build_swiglu_pairs(count: int = 16384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    corners = np.array(
        [-32768, -32767, -16384, -8192, -4096, -2048, -1024, -512, -1, 0,
         1, 512, 1024, 2048, 4096, 8192, 16384, 32766, 32767],
        dtype=np.int64,
    )
    cg, cu = np.meshgrid(corners, corners, indexing="ij")
    cg = cg.ravel()
    cu = cu.ravel()

    rng = np.random.default_rng(20260417)
    n_rem = count - cg.size
    n_active = int(n_rem * 0.85)
    n_full = n_rem - n_active

    # Active non-saturating LLM regime: gate in [-8, 8], up in [-3.5, 3.5]
    ag = rng.integers(-8192, 8193, size=n_active, dtype=np.int64)
    au = rng.integers(-3584, 3585, size=n_active, dtype=np.int64)

    # Full dynamic range stress (including saturation overflow/underflow)
    fg = rng.integers(INT16_MIN, INT16_MAX + 1, size=n_full, dtype=np.int64)
    fu = rng.integers(INT16_MIN, INT16_MAX + 1, size=n_full, dtype=np.int64)

    gate = np.concatenate((cg, ag, fg))
    up = np.concatenate((cu, au, fu))
    assert gate.size == count and up.size == count

    # Active mask: |gate| <= 8.0 and |up| <= 3.5 so exact SiLU(gate)*up is inside Q6.10
    is_active = (np.abs(gate) <= 8192) & (np.abs(up) <= 3584)
    return gate, up, is_active


def build_interleaved_stream(count: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260418)
    modes = np.array([i % 3 for i in range(count)], dtype=np.uint8)
    gates = rng.integers(INT16_MIN, INT16_MAX + 1, size=count, dtype=np.int64)
    ups = rng.integers(INT16_MIN, INT16_MAX + 1, size=count, dtype=np.int64)

    # Inject explicit corners at the start of the II=1 stream
    corner_gates = [-32768, -8192, -1024, 0, 1024, 4096, 8192, 32767]
    corner_ups = [-32768, -4096, -1024, 0, 1024, 4096, 16384, 32767]
    for i, (g, u) in enumerate(zip(corner_gates, corner_ups)):
        gates[i] = g
        ups[i] = u

    gold = np.empty(count, dtype=np.int64)
    m0 = modes == 0
    m1 = modes == 1
    m2 = modes == 2
    gold[m0] = golden_activation_q610(gates[m0], is_gelu=False)
    gold[m1] = golden_activation_q610(gates[m1], is_gelu=True)
    gold[m2] = golden_swiglu_q610(gates[m2], ups[m2], is_gelu=False)
    return modes, gates, ups, gold


def emit_binary() -> None:
    all_codes = np.arange(INT16_MIN, INT16_MAX + 1, dtype=np.int64)
    all_x = all_codes.astype(np.float64) / SCALE

    silu_gold = golden_activation_q610(all_codes, is_gelu=False)
    silu_fp64 = fp64_silu(all_x)

    gelu_gold = golden_activation_q610(all_codes, is_gelu=True)
    gelu_fp64 = fp64_gelu(all_x)

    sw_g, sw_u, sw_act = build_swiglu_pairs(16384)
    sw_gold = golden_swiglu_q610(sw_g, sw_u, is_gelu=False)
    sw_fp64 = fp64_silu(sw_g.astype(np.float64) / SCALE) * (sw_u.astype(np.float64) / SCALE)

    st_m, st_g, st_u, st_y = build_interleaved_stream(4096)

    out = sys.stdout.buffer
    out.write(struct.pack("<IIII", all_codes.size, all_codes.size, sw_g.size, st_m.size))

    # Section 1: SiLU (65536)
    s1_dtype = np.dtype([("gate", "<i2"), ("gold", "<i2"), ("fp64", "<f8")], align=False)
    s1 = np.empty(all_codes.size, dtype=s1_dtype)
    s1["gate"] = all_codes.astype(np.int16)
    s1["gold"] = silu_gold.astype(np.int16)
    s1["fp64"] = silu_fp64
    out.write(s1.tobytes())

    # Section 2: GELU (65536)
    s2 = np.empty(all_codes.size, dtype=s1_dtype)
    s2["gate"] = all_codes.astype(np.int16)
    s2["gold"] = gelu_gold.astype(np.int16)
    s2["fp64"] = gelu_fp64
    out.write(s2.tobytes())

    # Section 3: SwiGLU (16384)
    s3_dtype = np.dtype(
        [("gate", "<i2"), ("up", "<i2"), ("gold", "<i2"), ("active", "<u2"), ("fp64", "<f8")],
        align=False,
    )
    s3 = np.empty(sw_g.size, dtype=s3_dtype)
    s3["gate"] = sw_g.astype(np.int16)
    s3["up"] = sw_u.astype(np.int16)
    s3["gold"] = sw_gold.astype(np.int16)
    s3["active"] = sw_act.astype(np.uint16)
    s3["fp64"] = sw_fp64
    out.write(s3.tobytes())

    # Section 4: Interleaved II=1 stream (4096)
    s4_dtype = np.dtype(
        [("mode", "<u1"), ("pad", "<u1"), ("gate", "<i2"), ("up", "<i2"), ("gold", "<i2")],
        align=False,
    )
    s4 = np.empty(st_m.size, dtype=s4_dtype)
    s4["mode"] = st_m
    s4["pad"] = 0
    s4["gate"] = st_g.astype(np.int16)
    s4["up"] = st_u.astype(np.int16)
    s4["gold"] = st_y.astype(np.int16)
    out.write(s4.tobytes())
    out.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-binary", action="store_true", help="Emit golden test vectors as binary to stdout")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary()
        return 0
    # Self-check summary
    all_codes = np.arange(INT16_MIN, INT16_MAX + 1, dtype=np.int64)
    x = all_codes.astype(np.float64) / SCALE
    act_mask = (x >= -8.0) & (x <= 8.0)
    for name, is_gelu, fn in (("silu", False, fp64_silu), ("gelu", True, fp64_gelu)):
        y = golden_activation_q610(all_codes, is_gelu=is_gelu).astype(np.float64) / SCALE
        err = y[act_mask] - fn(x[act_mask])
        print(f"{name}: active_max_abs_err={np.max(np.abs(err)):.6e} active_mse={np.mean(err**2):.6e}")
    sw_g, sw_u, sw_act = build_swiglu_pairs(16384)
    sw_y = golden_swiglu_q610(sw_g, sw_u).astype(np.float64) / SCALE
    sw_ref = fp64_silu(sw_g.astype(np.float64) / SCALE) * (sw_u.astype(np.float64) / SCALE)
    err = sw_y[sw_act] - sw_ref[sw_act]
    print(f"swiglu: active_max_abs_err={np.max(np.abs(err)):.6e} active_mse={np.mean(err**2):.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
