import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, max_value: float = 255.0) -> float:
    error = mse(a, b)
    if error == 0:
        return float("inf")
    return 10 * np.log10((max_value ** 2) / error)


def bit_error_rate(original: list[int], recovered: list[int]) -> float:
    n = len(original)
    errors = sum(o != r for o, r in zip(original, recovered))
    return errors / n
