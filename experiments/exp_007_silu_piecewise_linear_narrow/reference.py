import numpy as np


def reference(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    sigmoid = np.float64(1.0) / (np.float64(1.0) + np.exp(-x))
    return x * sigmoid
