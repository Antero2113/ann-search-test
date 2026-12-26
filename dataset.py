"""Синтетический датасет и точный Top-K (ground truth)."""

import faiss
import numpy as np


def make_dataset(n_base, n_queries, dim, seed=42):
    """Сгенерировать базу и запросы: случайные векторы ~ N(0, 1)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_base, dim)).astype(np.float32)
    queries = rng.normal(size=(n_queries, dim)).astype(np.float32)
    return base, queries


def exact_topk(base, queries, k):
    """Точный Top-K brute-force по всей базе (ground truth)."""
    index = faiss.IndexFlatL2(base.shape[1])
    index.add(np.ascontiguousarray(base, dtype=np.float32))
    _, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return ids.astype(np.int64)
