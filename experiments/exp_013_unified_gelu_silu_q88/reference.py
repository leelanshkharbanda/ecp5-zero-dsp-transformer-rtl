import math

import numpy as np


def reference(values: np.ndarray, modes: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    modes = np.asarray(modes)
    if values.shape != modes.shape:
        raise ValueError("values and modes must have identical shapes")
    if not np.all(np.isin(modes, (0, 1))):
        raise ValueError("mode must be 0 or 1")

    result = np.empty(values.shape, dtype=np.float64)
    gelu_inputs = values[modes == 0]
    erf_values = np.fromiter(
        (math.erf(float(value) / math.sqrt(2.0)) for value in gelu_inputs.flat),
        dtype=np.float64,
        count=gelu_inputs.size,
    ).reshape(gelu_inputs.shape)
    result[modes == 0] = 0.5 * gelu_inputs * (1.0 + erf_values)

    silu_inputs = values[modes == 1]
    silu_result = np.empty(silu_inputs.shape, dtype=np.float64)
    nonnegative = silu_inputs >= 0.0
    silu_result[nonnegative] = silu_inputs[nonnegative] / (
        1.0 + np.exp(-silu_inputs[nonnegative])
    )
    exponential = np.exp(silu_inputs[~nonnegative])
    silu_result[~nonnegative] = (
        silu_inputs[~nonnegative] * exponential / (1.0 + exponential)
    )
    result[modes == 1] = silu_result
    return result
