import numpy as np

from src.embed import normal_svd, triangle_indices


def extract_block(stego: np.ndarray, m: int) -> list[int]:
    n = stego.shape[0]
    U, _, _ = normal_svd(stego.astype(float))
    idx = triangle_indices(n, m)
    return [1 if U[row, col] >= 0 else 0 for row, col in idx]
