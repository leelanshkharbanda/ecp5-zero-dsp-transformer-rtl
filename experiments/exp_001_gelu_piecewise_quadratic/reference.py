import numpy as np


def reference(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    inner = np.sqrt(np.float64(2.0) / np.float64(np.pi)) * (
        x + np.float64(0.044715) * x * x * x
    )
    return np.float64(0.5) * x * (np.float64(1.0) + np.tanh(inner))
