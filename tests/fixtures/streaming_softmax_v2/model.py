"""Deterministic integer-code Softmax model for pre-RTL plumbing tests."""

import math


def softmax_row(logits, row_len):
    if len(logits) != row_len or row_len not in (64, 256):
        raise ValueError("row length must match one of the v2 profile rows")
    shifted = [value / 256.0 - max(logits) / 256.0 for value in logits]
    exponentials = [math.exp(value) for value in shifted]
    denominator = math.fsum(exponentials)
    return [
        max(0, min(256, round(256.0 * value / denominator)))
        for value in exponentials
    ]
