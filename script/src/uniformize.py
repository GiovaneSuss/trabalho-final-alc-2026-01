import numpy as np


def uniformize_singular_values(S: np.ndarray, k: int) -> np.ndarray:
    """Reespaça linearmente os k valores singulares menos significativos.

    Valores singulares muito próximos entre si tornam os vetores singulares
    correspondentes (colunas de U) instáveis a pequenas perturbações como
    arredondamento/clipping (Seção 5.1 do artigo). Afastar esses valores reduz
    essa instabilidade sem alterar os valores singulares dominantes (que
    carregam a energia/qualidade visual do bloco).
    """
    n = len(S)
    if k <= 1 or k >= n:
        return S.copy()

    S = S.copy()
    upper = S[n - k - 1]
    lower = S[-1]
    gap = (upper - lower) / k
    S[n - k:] = [upper - gap * (i + 1) for i in range(k)]
    return S
