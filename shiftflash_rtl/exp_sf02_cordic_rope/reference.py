#!/usr/bin/env python3
"""Independent exact integer golden model for Zero-DSP BAM-32 CORDIC-RoPE.

Matches rtl/sf_cordic_rope.sv bit-for-bit:
  - 32-entry x 32-bit BAM-32 RoPE frequency table (d_head=64, theta_base=10000.0)
  - 32-bit unsigned wrapping phase accumulator with 1-cycle clear mask
  - Stage 0 exact top-2-bit quadrant pre-rotation into [0, pi/2)
  - Stages 1..10 circular CORDIC with 4 internal guard bits (22-bit signed)
    and 16-bit ATAN_BAM16[0..9] constants
  - Stage 11 round-to-nearest (+8 >> 4) and saturate to signed Q6.10
  - Unscaled CORDIC gain K_10 folded offline as 1/K_10^2 into 1/sqrt(d_head)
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
CORDIC_STAGES = 10

THETA_FP64: List[float] = [
    THETA_BASE ** (-2.0 * k / float(D_HEAD)) for k in range(NUM_PAIRS)
]

PHI_BAM32: List[int] = [
    int(round((theta / (2.0 * math.pi)) * (1 << 32))) & 0xFFFFFFFF
    for theta in THETA_FP64
]

ATAN_BAM16: List[int] = [
    int(round((math.atan(2.0 ** (-i)) / (2.0 * math.pi)) * 65536.0))
    for i in range(CORDIC_STAGES)
]

K_10: float = math.prod(math.sqrt(1.0 + 2.0 ** (-2 * i)) for i in range(CORDIC_STAGES))
INV_K10: float = 1.0 / K_10
INV_K10_SQ: float = 1.0 / (K_10 * K_10)

CTX_1M_POSITIONS: List[int] = [0, 17, 511, 2047, 32767, 131071, 1048575]


def clamp_s16(val: int) -> int:
    if val > 32767:
        return 32767
    if val < -32768:
        return -32768
    return val


def cordic_rope_exact(x_q610: int, y_q610: int, bam16: int) -> Tuple[int, int]:
    """Bit-exact integer model of stages 0..11 of sf_cordic_rope.sv."""
    assert -32768 <= x_q610 <= 32767
    assert -32768 <= y_q610 <= 32767
    bam16 &= 0xFFFF

    x_ext = x_q610 << 4
    y_ext = y_q610 << 4

    quad = (bam16 >> 14) & 0x3
    z = bam16 & 0x3FFF  # signed 16-bit in [0, 16383]

    if quad == 0:
        x, y = x_ext, y_ext
    elif quad == 1:
        x, y = -y_ext, x_ext
    elif quad == 2:
        x, y = -x_ext, -y_ext
    else:
        x, y = y_ext, -x_ext

    # 10 pipelined shift-add micro-rotations (22-bit signed internal)
    for st in range(CORDIC_STAGES):
        x_sh = x >> st
        y_sh = y >> st
        if z < 0:
            x_n = x + y_sh
            y_n = y - x_sh
            z_n = z + ATAN_BAM16[st]
        else:
            x_n = x - y_sh
            y_n = y + x_sh
            z_n = z - ATAN_BAM16[st]
        # Verify internal 22-bit signed non-overflow invariant
        assert -(1 << 21) <= x_n < (1 << 21), f"x overflow at stage {st}: {x_n}"
        assert -(1 << 21) <= y_n < (1 << 21), f"y overflow at stage {st}: {y_n}"
        assert -32768 <= z_n <= 32767, f"z overflow at stage {st}: {z_n}"
        x, y, z = x_n, y_n, z_n

    # Stage 11: round-to-nearest (+8 >> 4) and saturate to signed Q6.10
    x_rnd = (x + 8) >> 4
    y_rnd = (y + 8) >> 4
    return clamp_s16(x_rnd), clamp_s16(y_rnd)


def fp64_rope_exact(x_q610: int, y_q610: int, angle_rad: float) -> Tuple[float, float]:
    """Exact FP64 reference RoPE rotation (unit gain)."""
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
    rng = random.Random(20261226)
    out = sys.stdout.buffer

    # 1. Direct override sweep (32,768 vectors covering corners, full quadrants, random Q6.10)
    override_recs: List[Tuple[int, int, int, int, int, float, float]] = []
    edge_vals = [-32768, -32767, -16384, -4096, -1024, -1, 0, 1, 1024, 4096, 16384, 32767]
    edge_angles = [0, 1, 8192, 16383, 16384, 16385, 24576, 32767, 32768, 40960, 49151, 49152, 57344, 65535]
    for xv in edge_vals:
        for yv in edge_vals[:6]:
            for ang in edge_angles:
                gx, gy = cordic_rope_exact(xv, yv, ang)
                rad = (ang / 65536.0) * 2.0 * math.pi
                fx, fy = fp64_rope_exact(xv, yv, rad)
                override_recs.append((xv, yv, ang, gx, gy, fx, fy))
    while len(override_recs) < 32768:
        # Realistic LLM Q/K activations N(0, 2.0) in Q6.10 (no saturation after K_10 gain)
        xv = quantize_q610(rng.gauss(0.0, 2.0))
        yv = quantize_q610(rng.gauss(0.0, 2.0))
        ang = rng.randrange(0, 65536)
        gx, gy = cordic_rope_exact(xv, yv, ang)
        rad = (ang / 65536.0) * 2.0 * math.pi
        fx, fy = fp64_rope_exact(xv, yv, rad)
        override_recs.append((xv, yv, ang, gx, gy, fx, fy))

    # 2. 1M-context multi-position suite:
    #    7 positions x 64 (Q, K) head pairs x 32 freq pairs = 14,336 Q + 14,336 K = 28,672 pairs
    #    Q is rotated at pos_q = pos, K is rotated at distinct pos_k = (pos * 13) // 31
    #    so QK^T/sqrt(64) directly measures relative-position phase accuracy!
    n_pos = len(CTX_1M_POSITIONS)
    n_heads_per_pos = 64
    ctx_recs: List[Tuple[int, int, int, int, int, int, int, int, int, int, int, int, float, float, float, float]] = []
    for p_idx, pos in enumerate(CTX_1M_POSITIONS):
        pos_q = pos
        pos_k = (pos * 13) // 31
        for s_idx in range(n_heads_per_pos):
            for k in range(NUM_PAIRS):
                qx = quantize_q610(rng.gauss(0.0, 1.5))
                qy = quantize_q610(rng.gauss(0.0, 1.5))
                kx = quantize_q610(rng.gauss(0.0, 1.5))
                ky = quantize_q610(rng.gauss(0.0, 1.5))
                bam16_q = bam16_at_pos(pos_q, k)
                bam16_k = bam16_at_pos(pos_k, k)
                gqx, gqy = cordic_rope_exact(qx, qy, bam16_q)
                gkx, gky = cordic_rope_exact(kx, ky, bam16_k)
                # True FP64 RoPE angle = pos * 10000^(-2k/64) (exact FP64, not quantized!)
                fqx, fqy = fp64_rope_exact(qx, qy, pos_q * THETA_FP64[k])
                fkx, fky = fp64_rope_exact(kx, ky, pos_k * THETA_FP64[k])
                ctx_recs.append((p_idx, k, bam16_q, bam16_k, qx, qy, gqx, gqy, kx, ky, gkx, gky, fqx, fqy, fkx, fky))

    # 3. Continuous II=1 phase-accumulator streaming suite (2048 tokens x 32 pairs = 65,536 vectors)
    #    Plus phase_clr + 32 tokens of Q(adv=0)/K(adv=1) = 2,048 vectors
    stream_recs: List[Tuple[int, int, int, int, int, int, int]] = []
    phase_acc = [0] * NUM_PAIRS
    for tok in range(2048):
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.8))
            yv = quantize_q610(rng.gauss(0.0, 1.8))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = cordic_rope_exact(xv, yv, bam16)
            flags = 0x5  # bit2=valid_in=1, bit0=phase_adv=1
            stream_recs.append((k, flags, xv, yv, gx, gy, bam16))
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    # Pulse phase_clr=1 (valid_in=0) then 32 tokens of Q(adv=0) followed by K(adv=1)
    stream_recs.append((0, 0x2, 0, 0, 0, 0, 0))  # valid_in=0, phase_clr=1
    phase_acc = [0] * NUM_PAIRS
    for tok in range(32):
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = cordic_rope_exact(xv, yv, bam16)
            stream_recs.append((k, 0x4, xv, yv, gx, gy, bam16))  # valid_in=1, adv=0
        for k in range(NUM_PAIRS):
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = (phase_acc[k] >> 16) & 0xFFFF
            gx, gy = cordic_rope_exact(xv, yv, bam16)
            stream_recs.append((k, 0x5, xv, yv, gx, gy, bam16))  # valid_in=1, adv=1
            phase_acc[k] = (phase_acc[k] + PHI_BAM32[k]) & 0xFFFFFFFF

    # 4. 1M-step hardware accumulator endurance checkpoints for k in [0, 1, 15, 31]
    endurance_pairs = [0, 1, 15, 31]
    endurance_recs: List[Tuple[int, int, int, int, int, int]] = []
    for k in endurance_pairs:
        for pos in CTX_1M_POSITIONS:
            xv = quantize_q610(rng.gauss(0.0, 1.5))
            yv = quantize_q610(rng.gauss(0.0, 1.5))
            bam16 = bam16_at_pos(pos, k)
            gx, gy = cordic_rope_exact(xv, yv, bam16)
            endurance_recs.append((k, pos, xv, yv, gx, gy))

    # Header: n_override, n_ctx, n_pos, n_heads_per_pos, n_stream, n_endurance, K_10
    out.write(
        struct.pack(
            "<IIIIII d",
            len(override_recs),
            len(ctx_recs),
            n_pos,
            n_heads_per_pos,
            len(stream_recs),
            len(endurance_recs),
            K_10,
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


def run_self_check() -> None:
    rng = random.Random(42)
    print(f"K_10 = {K_10:.12f}, 1/K_10^2 = {INV_K10_SQ:.12f}")
    for pos in CTX_1M_POSITIONS:
        pos_q = pos
        pos_k = (pos * 13) // 31
        dot_sq_err = 0.0
        max_score_err = 0.0
        vec_dot = 0.0
        vec_na = 0.0
        vec_nb = 0.0
        n_heads = 64
        for _ in range(n_heads):
            hw_score = 0.0
            fp_score = 0.0
            for k in range(NUM_PAIRS):
                qx = quantize_q610(rng.gauss(0.0, 1.5))
                qy = quantize_q610(rng.gauss(0.0, 1.5))
                kx = quantize_q610(rng.gauss(0.0, 1.5))
                ky = quantize_q610(rng.gauss(0.0, 1.5))
                gqx, gqy = cordic_rope_exact(qx, qy, bam16_at_pos(pos_q, k))
                gkx, gky = cordic_rope_exact(kx, ky, bam16_at_pos(pos_k, k))
                fqx, fqy = fp64_rope_exact(qx, qy, pos_q * THETA_FP64[k])
                fkx, fky = fp64_rope_exact(kx, ky, pos_k * THETA_FP64[k])

                hqx, hqy = (gqx / SCALE_Q610) * INV_K10, (gqy / SCALE_Q610) * INV_K10
                hkx, hky = (gkx / SCALE_Q610) * INV_K10, (gky / SCALE_Q610) * INV_K10
                vec_dot += hqx * fqx + hqy * fqy + hkx * fkx + hky * fky
                vec_na += hqx * hqx + hqy * hqy + hkx * hkx + hky * hky
                vec_nb += fqx * fqx + fqy * fqy + fkx * fkx + fky * fky

                # Offline 1/K_10^2 folded into 1/sqrt(64)
                hw_score += ((gqx / SCALE_Q610) * (gkx / SCALE_Q610) + (gqy / SCALE_Q610) * (gky / SCALE_Q610)) * INV_K10_SQ / 8.0
                fp_score += (fqx * fkx + fqy * fky) / 8.0
            se = abs(hw_score - fp_score)
            if se > max_score_err:
                max_score_err = se
            dot_sq_err += se * se
        cos_sim = vec_dot / (math.sqrt(vec_na) * math.sqrt(vec_nb))
        print(
            f"pos_q={pos_q:7d} pos_k={pos_k:7d} | rot_cosine={cos_sim:.9f} | "
            f"QKt_max_err={max_score_err:.6e} | QKt_rmse={math.sqrt(dot_sq_err/n_heads):.6e}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-binary", action="store_true", help="Emit binary test vectors to stdout")
    args = parser.parse_args()
    if args.emit_binary:
        emit_binary_vectors()
    else:
        run_self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
