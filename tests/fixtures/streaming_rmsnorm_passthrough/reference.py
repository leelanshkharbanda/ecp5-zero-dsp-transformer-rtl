"""Hash-bound identity reference for the streaming RMSNorm plumbing fixture.

This override proves fixed-point scaling, vector boundaries, reset, II=1
evidence, metrics, and EDA plumbing. It is not an RMSNorm research reference.
"""

import numpy as np


def reference(values: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    del epsilon
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size != 64:
        raise ValueError("fixture values must be a 64-element vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("fixture values must be finite")
    return values.copy()
