"""Виртуальные узлы с HNSW-индексом и координатор (базовая схема поиска)."""

import faiss
import numpy as np


class Node:
    """Один виртуальный узел: часть базы + собственный HNSW-индекс."""

    def __init__(self, vectors, ids, ef=200, M=16, ef_construction=200):
        self.ids = np.asarray(ids, dtype=np.int64)  # локальный индекс -> глобальный id
        self.size = len(self.ids)

        index = faiss.IndexHNSWFlat(vectors.shape[1], M, faiss.METRIC_L2)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.index = index

    def search(self, query, c):
        """Вернуть до c ближайших кандидатов узла: (глобальные id, L2-расстояния)."""
        c = min(c, self.size)
        dists, local_ids = self.index.search(query.reshape(1, -1), c)
        return self.ids[local_ids[0]], dists[0]


class Coordinator:
    """Координатор: опрашивает узлы и собирает глобальный Top-K."""

    def __init__(self, nodes):
        self.nodes = nodes

    def search(self, query, k, c):
        """Базовая схема: один раунд, каждый узел возвращает ровно c кандидатов.

        Возвращает (ids, dists, candidates_sent, rounds).
        """
        all_ids, all_dists = [], []
        for node in self.nodes:
            ids, dists = node.search(query, c)
            all_ids.append(ids)
            all_dists.append(dists)

        ids = np.concatenate(all_ids)
        dists = np.concatenate(all_dists)
        order = np.argsort(dists, kind="stable")[:k]
        return ids[order], dists[order], len(ids), 1
