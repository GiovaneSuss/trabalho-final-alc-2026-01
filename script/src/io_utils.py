import numpy as np
from PIL import Image


def load_grayscale(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def save_grayscale(array: np.ndarray, path: str) -> None:
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L").save(path)


def text_to_bits(text: str) -> list[int]:
    bits = []
    for byte in text.encode("utf-8"):
        bits.extend((byte >> shift) & 1 for shift in range(7, -1, -1))
    return bits


def bits_to_text(bits: list[int]) -> str:
    n_bytes = len(bits) // 8
    raw = bytearray()
    for i in range(n_bytes):
        byte_bits = bits[i * 8:(i + 1) * 8]
        value = 0
        for b in byte_bits:
            value = (value << 1) | b
        raw.append(value)
    return raw.decode("utf-8", errors="replace")
