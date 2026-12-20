from __future__ import annotations

import re
from collections import Counter
import numpy as np

TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def fit_tokenizer(texts: list[str], vocab_size: int = 20000) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(tokenize(str(t)))
    vocab: dict[str, int] = {"<PAD>": 0, "<OOV>": 1}
    limit = max(0, int(vocab_size) - 2)
    for tok, _ in counts.most_common(limit):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = 200) -> np.ndarray:
    n = len(texts)
    L = max(1, int(max_len))
    arr = np.zeros((n, L), dtype=np.int32)
    for i, t in enumerate(texts):
        toks = tokenize(str(t))[:L]
        for j, tok in enumerate(toks):
            arr[i, j] = vocab.get(tok, 1)
    return arr
