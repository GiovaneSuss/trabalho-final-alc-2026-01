import numpy as np

from src.embed import embed_block_robust
from src.extract import extract_block
from src.uniformize import uniformize_singular_values


def embed_block_iterative(
    A: np.ndarray,
    bits: list[int],
    m: int,
    k_uniform: int = 0,
    max_iters: int = 8,
) -> tuple[np.ndarray, int]:
    """Embute reaplicando o embedding no próprio resultado, até os bits lidos
    de volta baterem com os bits desejados ou esgotar max_iters (Seção 5.2 do
    artigo). Cada nova passada parte do bloco já estego: o arredondamento que
    inverteu sinais na passada anterior tende a se corrigir nas seguintes.

    Retorna (bloco_estego, num_iteracoes_usadas).
    """
    bits = list(bits)
    transform_S = (lambda S: uniformize_singular_values(S, k_uniform)) if k_uniform > 0 else None

    block = A
    for it in range(1, max_iters + 1):
        block = embed_block_robust(block, bits, m, transform_S=transform_S)
        if extract_block(block, m) == bits:
            return block, it
    return block, max_iters
