"""Hash-bound uniform reference for the streaming Softmax plumbing fixture.

This override proves row handling, fixed-point scaling, reset, II=1 evidence,
and EDA plumbing. It is not a Softmax research reference.
"""

import numpy as np


def reference(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("fixture logits must be a nonempty vector")
    return np.full(logits.shape, 1.0 / logits.size, dtype=np.float64)
