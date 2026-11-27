"""Plumbing-only reference: identity for mode 0 and raw LSB XOR for mode 1.

This fixture proves mode dispatch, Q8.8 scaling, streaming, and evidence
plumbing.  It makes no GELU or SiLU accuracy claim.
"""

import numpy as np


def reference(values: np.ndarray, modes: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    modes = np.asarray(modes, dtype=np.int64)
    if values.shape != modes.shape:
        raise ValueError("reference values and modes must have identical shapes")
    if not np.all(np.isin(modes, (0, 1))):
        raise ValueError("reference mode must be 0 or 1")
    raw_codes = np.rint(values * 256.0).astype(np.int64)
    selected = np.where(modes == 0, raw_codes, np.bitwise_xor(raw_codes, 1))
    return selected.astype(np.float64) / 256.0
