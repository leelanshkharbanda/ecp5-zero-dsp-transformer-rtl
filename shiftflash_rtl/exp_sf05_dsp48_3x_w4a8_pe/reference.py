#!/usr/bin/env python3
"""Independent Python golden model for DSP48E2 3x (W4 x A8) packed PE.

1. Exhaustively verifies ALL 255 x 16 x 16 x 16 = 1,044,480 symmetric INT8
   (a in [-127, 127]) signed combinations with 0 mismatches.
2. Runs an explicit NEGATIVE CONTROL proving why a = -128, w0 = -8 (+1024)
   is the exact boundary where 11-bit signed overflows to -1024 and injects
   a spurious +1 borrow into p1.
"""

from __future__ import annotations

import json
import sys


def sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    sign = 1 << (bits - 1)
    return v - (1 << bits) if (v & sign) else v


def pack_dsp48_3x_w4a8(w0: int, w1: int, w2: int, a: int) -> tuple[int, int, int]:
    """Exact bit-accurate model of 27x18 packed multiply + two 1-bit borrow-fix adders."""
    assert -8 <= w0 <= 7
    assert -8 <= w1 <= 7
    assert -8 <= w2 <= 7
    assert -128 <= a <= 127

    w_pack = (w2 << 22) + (w1 << 11) + w0
    assert -(1 << 26) <= w_pack < (1 << 26), f"w_pack overflow 27b signed: {w_pack}"

    prod = w_pack * a
    assert -(1 << 44) <= prod < (1 << 44), f"prod overflow 45b signed: {prod}"

    p0 = sext(prod & 0x7FF, 11)
    b0 = (prod >> 10) & 1
    rem1 = sext(((prod >> 11) & 0x7FFFFF) + b0, 23)
    p1 = sext(rem1 & 0x7FF, 11)
    b1 = (rem1 >> 10) & 1
    p2 = sext(((rem1 >> 11) & 0x7FF) + b1, 11)
    return p0, p1, p2


def run_exhaustive() -> dict[str, object]:
    total = 0
    mismatches = 0
    for a in range(-127, 128):
        for w2 in range(-8, 8):
            w2a = w2 * a
            for w1 in range(-8, 8):
                w1a = w1 * a
                for w0 in range(-8, 8):
                    p0, p1, p2 = pack_dsp48_3x_w4a8(w0, w1, w2, a)
                    if p0 != w0 * a or p1 != w1a or p2 != w2a:
                        mismatches += 1
                    total += 1

    # Explicit negative control: a = -128, w0 = -8, w1 = 0, w2 = 0
    nc_p0, nc_p1, nc_p2 = pack_dsp48_3x_w4a8(w0=-8, w1=0, w2=0, a=-128)
    neg_control_overflow_observed = (nc_p0 == -1024) and (nc_p1 == 1) and (nc_p2 == 0)

    return {
        "module": "sf_dsp48_3x_w4a8_pe",
        "exhaustive_combos": total,
        "mismatches": mismatches,
        "bit_exact": (mismatches == 0) and (total == 1044480),
        "negative_control": {
            "inputs": {"a": -128, "w0": -8, "w1": 0, "w2": 0},
            "true_products": {"p0": 1024, "p1": 0, "p2": 0},
            "unpacked_11b": {"p0": nc_p0, "p1": nc_p1, "p2": nc_p2},
            "overflow_confirmed": neg_control_overflow_observed,
        },
    }


if __name__ == "__main__":
    report = run_exhaustive()
    print(json.dumps(report, indent=2))
    ok = bool(report["bit_exact"]) and bool(report["negative_control"]["overflow_confirmed"])
    sys.exit(0 if ok else 1)
