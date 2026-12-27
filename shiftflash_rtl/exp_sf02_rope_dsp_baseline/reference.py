#!/usr/bin/env python3
"""Independent exact integer golden model for 4-DSP + BRAM RoPE Baseline.

Matches rtl/sf_rope_dsp_baseline.sv bit-for-bit:
  - Identical 32-entry x 32-bit BAM-32 RoPE frequency table & phase accumulator
  - 1024-entry x 32-bit Q2.14 {cos, sin} quarter-wave LUT (4096-entry full circle)
  - 4x 16x16 signed multiplies: x*cos - y*sin, x*sin + y*cos
  - Round-to-nearest (+8192 >> 14) and saturate to signed Q6.10 (unit gain)
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
from typing import List, Tuple

SCALE_Q610 = 1024.0
D_HEAD = 64
NUM_PAIRS = D_HEAD // 2
THETA_BASE = 10000.0

THETA_FP64: List[float] = [
    THETA_BASE ** (-2.0 * k / float(D_HEAD)) for k in range(NUM_PAIRS)
]

PHI_BAM32: List[int] = [
    int(round((theta / (2.0 * math.pi)) * (1 << 32))) & 0xFFFFFFFF
    for theta in THETA_FP64
]

SINCOS_ROM: List[Tuple[int, int]] = [
    (
        int(round(math.cos((idx / 1024.0) * (math.pi / 2.0)) * 16384.0)),
        int(round(math.sin((idx / 1024.0) * (math.pi / 2.0)) * 16384.0)),
    )
    for idx in range(1024)
]

CTX_1M_POSITIONS: List[int] = [0, 17, 511, 2047, 32767, 131071, 1048575]


def clamp_s16(val: int) -> int:
    if val > 32767:
        return 32767
    if val < -32768:
        return -32768
    return val


def dsp_rope_exact(x_q610: int, y_q610: int, bam16: int) -> Tuple[int, int]:
    """Bit-exact integer model of stages 0..5 of sf_rope_dsp_baseline.sv."""
    assert -32768 <= x_q610 <= 32767
    assert -32768 <= y_q610 <= 32767
    bam16_rnd = (bam16 + 8) & 0xFFFF
    quad = (bam16_rnd >> 14) & 0x3
    addr = (bam16_rnd >> 4) & 0x3FF

    cos_q, sin_q = SINCOS_ROM[addr]
    if quad == 0:
        cos_t, sin_t = cos_q, sin_q
    elif quad == 1:
        cos_t, sin_t = -sin_q, cos_q
    elif quad == 2:
        cos_t, sin_t = -cos_q, -sin_q
    else:
        cos_t, sin_t = sin_q, -cos_q

    p_xc = x_q610 * cos_t
    p_ys = y_q610 * sin_t
    p_xs = x_q610 * sin_t
    p_yc = y_q610 * cos_t

    x_acc = p_xc - p_ys
    y_acc = p_xs + p_yc

    x_rnd = (x_acc + 8192) >> 14
    y_rnd = (y_acc + 8192) >> 14
    return clamp_s16(x_rnd), clamp_s16(y_rnd)


def fp64_rope_exact(x_q610: int, y_q610: int, angle_rad: float) -> Tuple[float, float]:
    xf = x_q610 / SCALE_Q610
    yf = y_q610 / SCALE_Q610
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return xf * c - yf * s, xf * s + yf * c


def bam16_at_pos(pos: int, pair_idx: int) -> int:
    phase32 = (pos * PHI_BAM32[pair_idx]) & 0xFFFFFFFF
    return (phase32 >> 16) & 0xFFFF


def quantize_q610(val: float) -> int:
    return clamp_s16(int(round(val * SCALE_Q610)))


def emit_binary_vectors() -> None:
    # Identical RNG seed and structure as exp_sf02_cordic_rope/reference.py!
    rng = random.Random(20261226)
    out = sys.stdout.buffer

    # 1. Direct override sweep (32,768 vectors)
    override_recs: List[Tuple[int, int, int, int, int, float, float]] = []
    edge_vals = [-32768, -32767, -16384, -4096, -1024, -1, 0, 1, 1024, 4096, 16384, 32767]
    edge_angles = [0, 1, 8192, 16383, 16384, 16385, 24576, 32767, 32768, 40960, 49151, 49152, 57344, 65535]
    for xv in edge_vals:
        for yv in edge_vals[:6]:
            for ang in edge_angles:
                gx, gy = dsp_rope_exact(xv, yv, ang)
                rad = (ang / 65536.0) * 2.0 * math.pi
                fx, fy = fp64_rope_exact(xv, yv, rad)
                override_recs.append((xv, yv, ang, gx, gy, fx, fy))
    while len(override_recs) < 32768:
        xv = quantize_q610(rng.gauss(0.0, 2.0))
        yv = quantize_q610(rng.gauss(0.0, 2.0))
        ang = rng.randrange(0, 65536)
        gx, gy = dsp_rope_exact(xv, yv, ang)
        rad = (ang / 65536.0) * 2.0 * math.pi
        fx, fy = fp64_rope_exact(xv, yv, rad)
        override_recs.append((xv, yv, ang, gx, gy, fx, fy))

    # 2. 1M-context multi-position suite (identical Q/K vectors as CORDIC-RoPE!)
    n_pos = len(CTX_1M_POSITIONS)
    n_heads_per_pos = 64
    ctx_recs: List[Tuple[int, int, int, int, int, int, int, int, int, int, int, int, float, float, float, float]] = []
    for p_idx, pos in enumerate(CTX_1M_POSITIONS):
        pos_q = pos
        pos_k = (pos * 13) // 31
        for _ in range(n_heads_per_pos):
            for k in range(NUM_PAIRS):
                qx = quantize_q610(rng.gauss(0.0, 1.5))
                qy = quantize_q610(rng.gauss(0.0, 1.5))
                kx = quantize_q610(rng.gauss(0.0, 1.5))
                ky = quantize_q610(rng.gauss(0.0, 1.5))
                bam16_q = bam16_at_pos(pos_q, k)
                bam16_k = bam16_at_pos(pos_k, k)
                gqx, gqy = dsp_rope_exact(qx, qy, bam16_q)
                gkx, gky = dsp_rope_exact(kx, ky, bam16_k)
                fqx, fqy = fp64_rope_exact(qx, qy, pos_q * THETA_FP64[k])
                fkx, fky = fp64_rope_exact(kx, ky, pos_k * THETA_FP64[k])
                ctx_recs.append((p_idx, k, bam16_q, bam16_k, qx, qy, gqx, gqy, kx, ky, gkx, gky, fqx, fqy, fkx, fky))

    # 3. Continuous II=1 phase-accumulator streaming suite
    stream_recs: List[Tuple[int, int, int, int, int, int, int]] = []
    phase_acc = [0] * NUM_PAIRS
    for _ in range(2048):
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.8))
            yv = quantize_q610(rng.gauss(0.0, 1.8))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = dsp_rope_exact(xv, yv, bam16)
            stream_recs.append((k, 0x5, xv, yv, gx, gy, bam16))
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    stream_recs.append((0, 0x2, 0, 0, 0, 0, 0))
    phase_acc = [0] * NUM_PAIRS
    for _ in range(32):
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = dsp_rope_exact(xv, yv, bam16)
            stream_recs.append((k, 0x4, xv, yv, gx, gy, bam16))
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = dsp_rope_exact(xv, yv, bam16)
            stream_recs.append((k, 0x5, xv, yv, gx, gy, bam16))
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    # 4. 1M-step hardware accumulator endurance checkpoints
    endurance_pairs = [0, 1, 15, 31]
    endurance_recs: List[Tuple[int, int, int, int, int, int]] = []
    for k in endurance_pairs:
        for pos in CTX_1M_POSITIONS:
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = bam16_at_pos(pos, k)
            gx, gy = dsp_rope_exact(xv, yv, bam16)
            endurance_recs.append((k, pos, xv, yv, gx, gy))

    # Unit gain: k_gain = 1.0
    out.write(
        struct.pack(
            "<IIIIII d",
            len(override_recs),
            len(ctx_recs),
            n_pos,
            n_heads_per_pos,
            len(stream_recs),
            len(endurance_recs),
            1.0,
        )
    )
    for pos in CTX_1M_POSITIONS:
        out.write(struct.pack("<I", pos))

    for xv, yv, ang, gx, gy, fx, fy in override_recs:
        out.write(struct.pack("<hhHhhdd", xv, yv, ang, gx, gy, fx, fy))

    for rec in ctx_recs:
        out.write(struct.pack("<BBHHhhhhhhhhdddd", *rec))

    for k, flags, xv, yv, gx, gy, bam16 in stream_recs:
        out.write(struct.pack("<BBhhhhH", k, flags, xv, yv, gx, gy, bam16))

    for k, pos, xv, yv, gx, gy in endurance_recs:
        out.write(struct.pack("<IIhhhh", k, pos, xv, yv, gx, gy))

    out.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-binary", action="store_true", help="Emit binary test vectors to stdout")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary_vectors()
    else:
        print("DSP+BRAM RoPE baseline reference ready (1024x32 Q2.14 quarter-wave LUT, unit gain)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
