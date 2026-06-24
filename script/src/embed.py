from typing import Callable

import numpy as np


class SingularSystemError(Exception):
    pass


def normal_svd(A: np.ndarray, tol: float = 1e-10):
    U, S, Vt = np.linalg.svd(A)
    n = A.shape[0]
    for i in range(n):
        col = U[:, i]
        nz_idx = next((k for k in range(n) if abs(col[k]) > tol), None)
        if nz_idx is not None and col[nz_idx] < 0:
            U[:, i] *= -1
            Vt[i, :] *= -1
    return U, S, Vt


def capacity(n: int, m: int) -> int:
    return (n - m - 1) * (n - m) // 2


def triangle_indices(n: int, m: int) -> list[tuple[int, int]]:
    """Posições (row, col), 0-indexed, dos bits embutidos, na ordem k=1..K
    usada pelo artigo (coluna c=m+1..n-1, dentro dela linha=2..n-c+1, 1-indexed).
    """
    indices = []
    for c in range(m + 1, n):
        for row in range(2, n - c + 2):
            indices.append((row - 1, c - 1))
    return indices


def _trapezoid_rows(n: int, c: int) -> list[int]:
    """Linhas (0-indexed) da coluna c (1-indexed) que são determinadas por
    ortogonalidade, não pelo payload."""
    return [r - 1 for r in range(n - c + 2, n + 1)]


def _reorthogonalize(Up: np.ndarray, n: int, m: int) -> None:
    for c in range(m + 1, n + 1):
        col0 = c - 1
        trap_rows = _trapezoid_rows(n, c)
        if not trap_rows:
            continue
        known_rows = [r for r in range(n) if r not in trap_rows]
        n_unknowns = len(trap_rows)
        coef = np.zeros((n_unknowns, n_unknowns))
        rhs = np.zeros(n_unknowns)
        for eq_i, k0 in enumerate(range(c - 1)):
            rhs[eq_i] = -sum(Up[r, k0] * Up[r, col0] for r in known_rows)
            for u_i, r in enumerate(trap_rows):
                coef[eq_i, u_i] = Up[r, k0]
        if abs(np.linalg.det(coef)) < 1e-12:
            raise SingularSystemError(f"sistema singular na coluna {c}")
        x = np.linalg.solve(coef, rhs)
        for u_i, r in enumerate(trap_rows):
            Up[r, col0] = x[u_i]


def embed_block(
    A: np.ndarray,
    bits: list[int],
    m: int,
    transform_S: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    n = A.shape[0]
    idx = triangle_indices(n, m)
    assert len(bits) == len(idx), f"esperado {len(idx)} bits, recebido {len(bits)}"

    U, S, Vt = normal_svd(A.astype(float))
    if transform_S is not None:
        S = transform_S(S)
    Up = U.copy()
    for k, (row, col) in enumerate(idx):
        sign = 1.0 if bits[k] else -1.0
        Up[row, col] = sign * abs(U[row, col])

    _reorthogonalize(Up, n, m)

    for col0 in range(m, n):
        col_norm = np.linalg.norm(Up[:, col0])
        if col_norm < 1e-12:
            raise SingularSystemError(f"coluna {col0} degenerada (norma ~0) apos reortogonalizacao")
        Up[:, col0] /= col_norm

    A_prime = Up @ np.diag(S) @ Vt
    return np.clip(np.round(A_prime), 0, 255).astype(np.uint8)


def embed_block_robust(
    A: np.ndarray,
    bits: list[int],
    m: int,
    max_attempts: int = 5,
    noise_scale: float = 0.5,
    transform_S: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    block = A
    for attempt in range(max_attempts):
        try:
            return embed_block(block, bits, m, transform_S=transform_S)
        except SingularSystemError:
            if attempt == max_attempts - 1:
                raise
            block = A.astype(float) + np.random.uniform(-noise_scale, noise_scale, A.shape)
    raise SingularSystemError("não foi possível reortogonalizar após várias tentativas")
