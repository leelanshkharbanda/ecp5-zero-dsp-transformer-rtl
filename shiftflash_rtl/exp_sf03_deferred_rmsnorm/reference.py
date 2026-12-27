#!/usr/bin/env python3
"""Bit-exact Python golden model for sf_deferred_rmsnorm (Hardware-Fused Deferred
Zero-DSP RMSNorm + Dyadic gamma-Migration, VEC_LEN=576 default).

Exact hardware arithmetic:
  1. Parallel Zero-Stall GEMM Feed Path (1-cycle deterministic latency, 0 replay BRAM):
     - x_sh = x_i >> s_tok_i  (arithmetic right shift of signed 16-bit Q6.10)
     - x_mig = sat16(x_sh << e_dyadic_i)  (arithmetic shift, right shift when e_dyadic_i < 0)
  2. Concurrent Zero-DSP RMSNorm Scalar Path (10-cycle latency from eof_i, 0 DSP, 0 EBR):
     - Stage 1: abs(x_sh) -> 16-bit unsigned u
     - Stage 2: 16-bit Tree LOD p = lod16(u); 6-bit dynamic compression with rounding:
         if u == 0: m = 0, sh = 0
         elif p <= 5: m = u, sh = 0
         else: sh = p - 5; m_raw = (u + (1 << (sh - 1))) >> sh
               if m_raw == 64: m = 32, sh = sh + 1
               else: m = m_raw
     - Stage 3: 6x6 logic-only squarer ROM (m*m) << (2*sh) -> 31-bit unsigned x_sq
     - Stage 4: 40-bit unsigned accumulator sum_sq (seamless II=1 reset on sof_i)
     - Stage 5-6: 4-term CSD shift-add division by 576:
         mean_sq = ((sum_sq << 10) - (sum_sq << 7) + (sum_sq << 4) - (sum_sq << 1) + (1 << 18)) >> 19
         eps_q20 = max(1, 10 >> (2 * s_tok))
         v_stat  = mean_sq + eps_q20  (32-bit unsigned, strictly >= 1)
     - Stage 7-8: 32-bit Tree LOD e = lod32(v_stat);
         v_norm = (v_stat << (31 - e)) & 0xFFFFFFFF
         r_idx  = (v_norm >> 25) & 0x3F
         parity = (e - 20) & 1   (== e & 1)
     - Stage 9: 128x12b distributed Even/Odd rsqrt LUT (U0.12, scale=4096):
         inv_rms_mant   = LUT[(parity << 6) | r_idx]
         inv_rms_rshift = 2 + (e >> 1)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

VEC_LEN_DEFAULT = 576
INT16_MIN = -32768
INT16_MAX = 32767
EPS_FP64 = 1e-5


def build_rsqrt_lut() -> List[int]:
    """128x12b midpoint-centered Even/Odd rsqrt LUT in U0.12 (scale = 4096)."""
    lut: List[int] = []
    for parity in (0, 1):
        for r_idx in range(64):
            val = (1.0 + (r_idx + 0.5) / 64.0) * (2.0 if parity else 1.0)
            q = int(round(4096.0 / math.sqrt(val)))
            assert 0 <= q < 4096, f"LUT entry out of 12-bit range: {q}"
            lut.append(q)
    return lut


RSQRT_LUT: Tuple[int, ...] = tuple(build_rsqrt_lut())


def sat16(val: int) -> int:
    if val > INT16_MAX:
        return INT16_MAX
    if val < INT16_MIN:
        return INT16_MIN
    return val


def dyadic_migrate(x_i: int, s_tok: int, e_dyadic: int) -> Tuple[int, int]:
    """Return (x_sh, x_mig) matching Stage 1 parallel GEMM feed path."""
    assert INT16_MIN <= x_i <= INT16_MAX
    assert 0 <= s_tok <= 7
    assert -4 <= e_dyadic <= 3
    x_sh = x_i >> s_tok
    if e_dyadic >= 0:
        shifted = x_sh << e_dyadic
    else:
        shifted = x_sh >> (-e_dyadic)
    return x_sh, sat16(shifted)


def dyn_compress_sq(u: int) -> int:
    """Exact 6-bit dynamic compression + 6x6 squarer + 2*sh shift."""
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
            sh = sh + 1
        else:
            m = m_raw
    return (m * m) << (2 * sh)


def csd_div_vec_len(sum_sq: int, vec_len: int = VEC_LEN_DEFAULT) -> int:
    """Exact 4-term CSD shift-add division by 576 (or shift by 6 for VEC_LEN=64)."""
    if vec_len == 576:
        return (
            (sum_sq << 10)
            - (sum_sq << 7)
            + (sum_sq << 4)
            - (sum_sq << 1)
            + (1 << 18)
        ) >> 19
    if vec_len == 64:
        return (sum_sq + 32) >> 6
    raise ValueError(f"Unsupported vec_len={vec_len}; expected 576 or 64")


@dataclass(frozen=True)
class DeferredRMSNormResult:
    x_sh: List[int]
    x_mig: List[int]
    sum_sq: int
    v_stat: int
    inv_rms_mant: int
    inv_rms_rshift: int


def deferred_rmsnorm_token(
    x_i_vec: Sequence[int],
    s_tok: int,
    e_dyadic_vec: Sequence[int],
    vec_len: int = VEC_LEN_DEFAULT,
) -> DeferredRMSNormResult:
    """Bit-exact token-level golden reference for sf_deferred_rmsnorm."""
    assert len(x_i_vec) == vec_len and len(e_dyadic_vec) == vec_len
    x_sh_list: List[int] = []
    x_mig_list: List[int] = []
    sum_sq = 0

    for x_i, e_d in zip(x_i_vec, e_dyadic_vec):
        x_sh, x_mig = dyadic_migrate(int(x_i), int(s_tok), int(e_d))
        x_sh_list.append(x_sh)
        x_mig_list.append(x_mig)
        sum_sq += dyn_compress_sq(abs(x_sh))

    mean_sq = csd_div_vec_len(sum_sq, vec_len=vec_len)
    eps_q20 = max(1, 10 >> (2 * s_tok))
    v_stat = mean_sq + eps_q20
    assert 1 <= v_stat < (1 << 32)

    e = v_stat.bit_length() - 1
    v_norm = (v_stat << (31 - e)) & 0xFFFFFFFF
    r_idx = (v_norm >> 25) & 0x3F
    parity = (e - 20) & 1
    inv_rms_mant = RSQRT_LUT[(parity << 6) | r_idx]
    inv_rms_rshift = 2 + (e >> 1)

    return DeferredRMSNormResult(
        x_sh=x_sh_list,
        x_mig=x_mig_list,
        sum_sq=sum_sq,
        v_stat=v_stat,
        inv_rms_mant=inv_rms_mant,
        inv_rms_rshift=inv_rms_rshift,
    )


def evaluate_fp64_accuracy(
    x_real: Sequence[float],
    res: DeferredRMSNormResult,
    e_dyadic_vec: Sequence[int],
) -> Tuple[float, float, float, float]:
    """Return (max_abs_err, mse, cosine, dyadic_cosine) against FP64 RMSNorm."""
    d = len(x_real)
    rms = math.sqrt(sum(v * v for v in x_real) / d + EPS_FP64)
    y_ref = [v / rms for v in x_real]
    scale = res.inv_rms_mant / float(1 << res.inv_rms_rshift)
    y_hw = [(xs * scale) / 1024.0 for xs in res.x_sh]

    max_err = max(abs(a - b) for a, b in zip(y_ref, y_hw))
    mse = sum((a - b) ** 2 for a, b in zip(y_ref, y_hw)) / d
    dot = sum(a * b for a, b in zip(y_ref, y_hw))
    na = math.sqrt(sum(a * a for a in y_ref))
    nb = math.sqrt(sum(b * b for b in y_hw))
    cos = dot / (na * nb) if (na > 0 and nb > 0) else 1.0

    yg_ref = [(v / rms) * (2.0 ** ed) for v, ed in zip(x_real, e_dyadic_vec)]
    yg_hw = [(xm * scale) / 1024.0 for xm in res.x_mig]
    g_dot = sum(a * b for a, b in zip(yg_ref, yg_hw))
    gna = math.sqrt(sum(a * a for a in yg_ref))
    gnb = math.sqrt(sum(b * b for b in yg_hw))
    dyadic_cos = g_dot / (gna * gnb) if (gna > 0 and gnb > 0) else 1.0

    return max_err, mse, cos, dyadic_cos


def self_test() -> None:
    rng = random.Random(202603)
    # Check CSD identity
    for _ in range(10000):
        s = rng.randint(0, 576 * (1 << 30))
        eps = rng.choice([1, 2, 10])
        a = csd_div_vec_len(s, 576) + eps
        t7 = (s << 3) - s
        b = (t7 + (t7 >> 6) + (1 << 11) + (eps << 12)) >> 12
        assert a == b

    # Check 4 regimes
    regimes = [
        ("normal", 1.0, 0.0, 0, 0),
        ("near_zero", 0.02, 0.0, 0, 0),
        ("outlier_45", 1.2, 45.0, 1, 2),
        ("massive_spike_220", 1.5, 220.0, 3, 3),
    ]
    for name, sigma, spike, s_in, s_tok in regimes:
        x_real = [rng.gauss(0.0, sigma) for _ in range(VEC_LEN_DEFAULT)]
        if spike > 0:
            x_real[0] = spike
            x_real[137] = -spike * 0.55
        e_d = [rng.randint(-3, 3) for _ in range(VEC_LEN_DEFAULT)]
        x_i = [sat16(int(round((v / (1 << s_in)) * 1024.0))) for v in x_real]
        res = deferred_rmsnorm_token(x_i, s_tok, e_d)
        max_err, mse, cos, g_cos = evaluate_fp64_accuracy(x_real, res, e_d)
        print(
            f"{name:20s}: max_err={max_err:.6f} mse={mse:.3e} "
            f"cos={cos:.8f} dyadic_cos={g_cos:.8f} "
            f"mant={res.inv_rms_mant} rsh={res.inv_rms_rshift}"
        )
        assert cos > 0.9998, f"Low cosine for {name}: {cos}"


if __name__ == "__main__":
    self_test()
    print("PASS: sf_deferred_rmsnorm reference.py self-test")
