import numpy as np


def split_blocks(image: np.ndarray, n: int) -> list[np.ndarray]:
    rows, cols = (image.shape[0] // n) * n, (image.shape[1] // n) * n
    cropped = image[:rows, :cols]
    return [
        cropped[i:i + n, j:j + n]
        for i in range(0, rows, n)
        for j in range(0, cols, n)
    ]


def assemble_blocks(blocks: list[np.ndarray], image_shape: tuple[int, int], n: int) -> np.ndarray:
    rows, cols = (image_shape[0] // n) * n, (image_shape[1] // n) * n
    out = np.zeros((rows, cols), dtype=blocks[0].dtype)
    n_cols_blocks = cols // n
    for idx, block in enumerate(blocks):
        bi, bj = divmod(idx, n_cols_blocks)
        out[bi * n:(bi + 1) * n, bj * n:(bj + 1) * n] = block
    return out
