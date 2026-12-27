#!/usr/bin/env python3
"""Bit-exact Python golden model for sf_rmsnorm_2pass_baseline
(Conventional 2-Pass BRAM-Buffered + DSP RMSNorm, VEC_LEN=576).

Hardware architecture:
  - Pass 1 (576 cycles, II=1):
      x_sh = x_i >> s_tok
      store x_sh into 1024x16b DP16KD replay BRAM
      exact 16x16 squarer in MULT18X18D DSP -> 40-bit sum_sq
  - Post-EOF rsqrt (8 cycles):
      4-term CSD /576 division + scaled eps_q20 + 32-bit Tree LOD + 128x12b rsqrt LUT
  - Pass 2 (576 cycles, II=1, AFTER full 589-cycle stall!):
      read x_buf[j] from DP16KD replay BRAM
      x_norm = sat16((x_buf[j] * inv_rms_mant) >> inv_rms_rshift)   [MULT18X18D DSP]
      y_out  = sat16((x_norm * gamma[j] + 512) >> 10)               [MULT18X18D DSP]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

VEC_LEN_DEFAULT = 576
INT16_MIN = -32768
INT16_MAX = 32767
EPS_FP64 = 1e-5


def build_rsqrt_lut() -> List[int]:
    lut: List[int] = []
    for parity in (0, 1):
        for r_idx in range(64):
            val = (1.0 + (r_idx + 0.5) / 64.0) * (2.0 if parity else 1.0)
            lut.append(int(round(4096.0 / math.sqrt(val))))
    return lut


RSQRT_LUT: Tuple[int, ...] = tuple(build_rsqrt_lut())


def sat16(val: int) -> int:
    if val > INT16_MAX:
        return INT16_MAX
    if val < INT16_MIN:
        return INT16_MIN
    return val


def csd_div_vec_len(sum_sq: int, vec_len: int = VEC_LEN_DEFAULT) -> int:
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
    raise ValueError(f"Unsupported vec_len={vec_len}")


@dataclass(frozen=True)
class TwoPassRMSNormResult:
    x_sh: List[int]
    y_out: List[int]
    inv_rms_mant: int
    inv_rms_rshift: int


def rmsnorm_2pass_token(
    x_i_vec: Sequence[int],
    s_tok: int,
    gamma_q610_vec: Sequence[int],
    vec_len: int = VEC_LEN_DEFAULT,
) -> TwoPassRMSNormResult:
    assert len(x_i_vec) == vec_len and len(gamma_q610_vec) == vec_len
    x_sh_list: List[int] = []
    sum_sq = 0
    for x_i in x_i_vec:
        x_sh = int(x_i) >> int(s_tok)
        x_sh_list.append(x_sh)
        sum_sq += x_sh * x_sh

    mean_sq = csd_div_vec_len(sum_sq, vec_len=vec_len)
    eps_q20 = max(1, 10 >> (2 * s_tok))
    v_stat = mean_sq + eps_q20
    e = v_stat.bit_length() - 1
    v_norm = (v_stat << (31 - e)) & 0xFFFFFFFF
    r_idx = (v_norm >> 25) & 0x3F
    parity = (e - 20) & 1
    inv_rms_mant = RSQRT_LUT[(parity << 6) | r_idx]
    inv_rms_rshift = 2 + (e >> 1)

    y_out: List[int] = []
    for x_sh, gamma_q in zip(x_sh_list, gamma_q610_vec):
        prod_norm = x_sh * inv_rms_mant
        x_norm = sat16(prod_norm >> inv_rms_rshift)
        prod_gamma = x_norm * int(gamma_q)
        y_q = sat16((prod_gamma + 512) >> 10)
        y_out.append(y_q)

    return TwoPassRMSNormResult(
        x_sh=x_sh_list,
        y_out=y_out,
        inv_rms_mant=inv_rms_mant,
        inv_rms_rshift=inv_rms_rshift,
    )


if __name__ == "__main__":
    import random

    rng = random.Random(202603)
    x_real = [rng.gauss(0.0, 1.5) for _ in range(VEC_LEN_DEFAULT)]
    x_real[0] = 220.0
    x_i = [sat16(int(round((v / 8.0) * 1024.0))) for v in x_real]
    gamma_q = [1024 for _ in range(VEC_LEN_DEFAULT)]
    res = rmsnorm_2pass_token(x_i, 3, gamma_q)
    rms = math.sqrt(sum(v * v for v in x_real) / VEC_LEN_DEFAULT + EPS_FP64)
    y_ref = [v / rms for v in x_real]
    y_hw = [y / 1024.0 for y in res.y_out]
    dot = sum(a * b for a, b in zip(y_ref, y_hw))
    cos = dot / (math.sqrt(sum(a * a for a in y_ref)) * math.sqrt(sum(b * b for b in y_hw)))
    print(f"2-pass massive_spike_220: cos={cos:.8f} mant={res.inv_rms_mant} rsh={res.inv_rms_rshift}")
    assert cos > 0.9999
    print("PASS: sf_rmsnorm_2pass_baseline reference.py self-test")
