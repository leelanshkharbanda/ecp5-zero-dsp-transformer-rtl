"""Deterministic integer-code RMSNorm model for pre-RTL plumbing tests."""

import math


def rmsnorm_vector(values):
    if len(values) != 64:
        raise ValueError("RMSNorm v2 vectors contain exactly 64 codes")
    scaled = [value / 256.0 for value in values]
    mean_square = math.fsum(value * value for value in scaled) / 64.0
    denominator = math.sqrt(mean_square + 1e-6)
    return [
        max(-32768, min(32767, round(256.0 * value / denominator)))
        for value in scaled
    ]
