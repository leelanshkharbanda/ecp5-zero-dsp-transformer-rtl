#!/usr/bin/env python3
"""Independent Python golden model for Lattice ECP5 2x (W4 x A8) packed MULT18X18D PE.

Verifies exact algebraic equivalence of 18x18 signed DSP packing and 1-bit
borrow-correction unpacking across ALL 256 x 16 x 16 = 65,536 signed combinations.
"""

from __future__ import annotations

import json
import sys


def sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    sign = 1 << (bits - 1)
    return v - (1 << bits) if (v & sign) else v


def pack_ecp5_2x_w4a8(w0: int, w1: int, a: int) -> tuple[int, int]:
    """Exact bit-accurate model of the 18x18 packed multiply + 1-bit borrow unpack."""
    assert -8 <= w0 <= 7, f"w0 out of int4 range: {w0}"
    assert -8 <= w1 <= 7, f"w1 out of int4 range: {w1}"
    assert -128 <= a <= 127, f"a out of int8 range: {a}"

    w_pack = (w1 << 12) + w0
    assert -(1 << 17) <= w_pack < (1 << 17), f"w_pack overflow 18b signed: {w_pack}"

    prod = w_pack * a
    assert -(1 << 35) <= prod < (1 << 35), f"prod overflow 36b signed: {prod}"

    p0 = sext(prod & 0xFFF, 12)
    borrow0 = (prod >> 11) & 1
    p1 = sext(((prod >> 12) & 0xFFF) + borrow0, 12)
    return p0, p1


def run_exhaustive() -> dict[str, int | bool]:
    total = 0
    mismatches = 0
    for a in range(-128, 128):
        for w1 in range(-8, 8):
            for w0 in range(-8, 8):
                p0_pack, p1_pack = pack_ecp5_2x_w4a8(w0, w1, a)
                p0_ref = w0 * a
                p1_ref = w1 * a
                if p0_pack != p0_ref or p1_pack != p1_ref:
                    mismatches += 1
                total += 1
    return {
        "module": "sf_ecp5_2x_w4a8_pe",
        "exhaustive_combos": total,
        "mismatches": mismatches,
        "bit_exact": mismatches == 0 and total == 65536,
    }


if __name__ == "__main__":
    report = run_exhaustive()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["bit_exact"] else 1)
