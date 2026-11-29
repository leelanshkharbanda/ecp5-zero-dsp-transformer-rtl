"""Bit-exact integer model for the fixed two-bit q(s) E2Softmax ablation."""

COEFFICIENTS = (256, 205, 171, 146)
LOG2_CODE_MAX = 15
SUM_FRACTION_BITS = 15
PROBABILITY_MAX_CODE = 256


def log2_exp_code(delta):
    if not isinstance(delta, int) or isinstance(delta, bool) or delta < 0:
        raise ValueError("delta must be a nonnegative signed Q8.8 integer")
    approximate = delta + (delta >> 1) - (delta >> 4)
    return min(LOG2_CODE_MAX, (approximate + 128) >> 8)


def rounded_right_shift(value, shift):
    if not isinstance(value, int) or not isinstance(shift, int) or shift < 0:
        raise ValueError("value and shift must be nonnegative integers")
    if shift == 0:
        return value
    return (value + (1 << (shift - 1))) >> shift


def softmax_row(logits, row_len):
    if row_len not in (64, 256) or len(logits) != row_len:
        raise ValueError("row length must match one of the v2 profile rows")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in logits):
        raise ValueError("logits must be integers")
    if any(not -32768 <= value <= 32767 for value in logits):
        raise ValueError("logits must be signed Q8.8")

    row_max = max(logits)
    codes = [log2_exp_code(row_max - value) for value in logits]
    reduced_sum = sum(1 << (SUM_FRACTION_BITS - code) for code in codes)
    leading_one = reduced_sum.bit_length() - 1
    sum_exponent = leading_one - SUM_FRACTION_BITS
    q_index = (reduced_sum >> (leading_one - 2)) & 3
    coefficient = COEFFICIENTS[q_index]

    outputs = []
    for code in codes:
        shifted = coefficient >> (code + sum_exponent) if code + sum_exponent <= 8 else 0
        probability = rounded_right_shift(coefficient, code + sum_exponent)
        if probability > PROBABILITY_MAX_CODE:
            probability = PROBABILITY_MAX_CODE
        if shifted > probability or shifted < max(0, probability - 1):
            raise AssertionError("right-shift cross-check failed")
        outputs.append(probability)
    return outputs
