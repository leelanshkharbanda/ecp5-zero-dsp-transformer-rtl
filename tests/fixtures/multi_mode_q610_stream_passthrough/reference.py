"""Hash-bound Q6.10 self-test reference for the multi-mode passthrough fixture.

Mode 0 passes the signed code unchanged. Mode 1 flips the raw LSB. This proves
mode dispatch and evidence plumbing only. It makes no GELU or SiLU claim.
"""

import numpy as np


def reference(values: np.ndarray, modes: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    modes = np.asarray(modes, dtype=np.int64)
    if values.shape != modes.shape:
        raise ValueError("reference values and modes must have identical shapes")
    if not np.all(np.isin(modes, (0, 1))):
        raise ValueError("reference mode must be 0 or 1")
    raw_codes = np.rint(values * 1024.0).astype(np.int64)
    selected = np.where(modes == 0, raw_codes, np.bitwise_xor(raw_codes, 1))
    return selected.astype(np.float64) / 1024.0
