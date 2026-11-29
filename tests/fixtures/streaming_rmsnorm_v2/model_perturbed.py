"""Negative control that corrupts one RMSNorm code in every vector."""

from model import rmsnorm_vector as base_rmsnorm_vector


def rmsnorm_vector(values):
    outputs = base_rmsnorm_vector(values)
    outputs[0] = max(-32768, min(32767, outputs[0] + 1024))
    return outputs
