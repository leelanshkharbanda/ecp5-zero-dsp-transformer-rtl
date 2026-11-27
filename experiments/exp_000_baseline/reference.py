import numpy as np


def reference(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, np.float64(0.0))
