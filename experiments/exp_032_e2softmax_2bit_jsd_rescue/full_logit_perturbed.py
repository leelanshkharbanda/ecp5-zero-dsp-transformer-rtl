"""Negative control that adds 64 to output position zero in every full-logit row."""

from full_logit_model import softmax_row as base_softmax_row


def softmax_row(logits, row_len):
    outputs = base_softmax_row(logits, row_len)
    outputs[0] = min(256, outputs[0] + 64)
    return outputs
