"""Виртуальные узлы с HNSW-индексом и координаторы (базовая и адаптивная схемы)."""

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
    """Базовая схема: один раунд, каждый узел возвращает ровно c кандидатов."""

    def __init__(self, nodes):
        self.nodes = nodes

    def search(self, query, k, c):
        """Вернуть (ids глобального Top-K, candidates_sent, rounds)."""
        all_ids, all_dists = [], []
        for node in self.nodes:
            ids, dists = node.search(query, c)
            all_ids.append(ids)
            all_dists.append(dists)

        ids = np.concatenate(all_ids)
        dists = np.concatenate(all_dists)
        order = np.argsort(dists, kind="stable")[:k]
        return ids[order], len(ids), 1


class AdaptiveCoordinator(Coordinator):
    """Адаптивная схема: бюджет узла растёт, пока узел остаётся перспективным.

    Узел i, отдавший c_i кандидатов, имеет границу frontier_i — максимальное
    расстояние среди них (c_i-й ближайший кандидат узла). Все его ещё не
    полученные кандидаты не ближе frontier_i. Если frontier_i не больше
    текущего порога (K-й лучший среди уже полученных кандидатов), узел ещё
    может улучшить глобальный Top-K и получает ещё step кандидатов. Первым
    опрашивается узел с минимальной границей.
    """

    def search(self, query, k, c0=1, step=2, max_budget=100, max_rounds=32):
        """Вернуть (ids глобального Top-K, candidates_sent, rounds)."""
        seen_ids = [[] for _ in self.nodes]
        seen_dists = [[] for _ in self.nodes]
        budget = [0] * len(self.nodes)
        frontier = [np.inf] * len(self.nodes)
        sent = 0
        rounds = 1  # первый раунд: все узлы параллельно с бюджетом c0

        def fetch(i, c):
            """Запросить у узла i бюджет c; вернуть число новых кандидатов."""
            node = self.nodes[i]
            c = min(c, node.size)
            ids, dists = node.search(query, c)
            known = set(seen_ids[i])
            new = [(int(j), float(d)) for j, d in zip(ids, dists) if int(j) not in known]
            seen_ids[i].extend(j for j, _ in new)
            seen_dists[i].extend(d for _, d in new)
            budget[i] = c
            if seen_dists[i]:
                frontier[i] = max(seen_dists[i])
            return len(new)

        for i in range(len(self.nodes)):
            sent += fetch(i, c0)

        for _ in range(max_rounds):
            dists = np.array([d for ds in seen_dists for d in ds])
            threshold = float(np.partition(dists, k - 1)[k - 1]) if len(dists) >= k else np.inf

            best = -1
            for i, node in enumerate(self.nodes):
                limit = min(max_budget, node.size)
                if budget[i] >= limit or frontier[i] > threshold:
                    continue
                if best < 0 or frontier[i] < frontier[best]:
                    best = i
            if best < 0:
                break

            limit = min(max_budget, self.nodes[best].size)
            new = fetch(best, min(budget[best] + step, limit))
            sent += new
            rounds += 1
            if new == 0:
                budget[best] = limit  # узел не отдаёт новых кандидатов

        ids = np.array([j for js in seen_ids for j in js], dtype=np.int64)
        dists = np.array([d for ds in seen_dists for d in ds])
        if len(ids) < k:
            raise RuntimeError("Недостаточно кандидатов для Top-K: увеличьте --max-budget или --c0")
        order = np.argsort(dists, kind="stable")[:k]
        return ids[order], sent, rounds
