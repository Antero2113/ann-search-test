"""Локальный k-NN граф с возобновляемым поиском и координаторы для него.

В отличие от faiss HNSW, здесь состояние обхода графа (посещённые вершины,
очередь кандидатов, текущий top-ef) сохраняется между запросами к узлу,
поэтому расширение поиска продолжается с места остановки без повторного
обхода уже посещённых вершин.
"""

import heapq

import faiss
import numpy as np


class GraphNode:
    """Узел: часть базы + k-NN граф, поддерживающий возобновляемый поиск."""

    def __init__(self, vectors, ids, M=32):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.size = len(self.ids)
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.norms = np.sum(self.vectors ** 2, axis=1)
        self.work = 0  # число раскрытых вершин (CPU-работа локального поиска)

        flat = faiss.IndexFlatL2(vectors.shape[1])
        flat.add(self.vectors)
        _, knn = flat.search(self.vectors, min(M + 1, self.size))
        self.graph = np.empty((self.size, M), dtype=np.int32)
        for i in range(self.size):
            row = knn[i][knn[i] != i]
            self.graph[i] = row[:M]
        self.entry = 0

    def dist_to(self, query, local_ids):
        """L2-расстояния (квадрат) от запроса до вершин local_ids."""
        return self.norms[local_ids] - 2.0 * (self.vectors[local_ids] @ query)

    def start(self, query):
        """Начать возобновляемый поиск по узлу."""
        return LocalSearch(self, query)


class LocalSearch:
    """Возобновляемый best-first поиск по графу узла.

    run(ef, c) продолжает обход до ширины ef и возвращает до c лучших
    кандидатов. При повторном вызове с большим ef обход продолжается, а не
    начинается заново: visited, candidates и seen сохраняются.
    """

    def __init__(self, node, query):
        self.node = node
        self.query = np.ascontiguousarray(query, dtype=np.float32)
        self.visited = np.zeros(node.size, dtype=bool)
        entry = np.array([node.entry], dtype=np.int64)
        d = float(node.dist_to(self.query, entry)[0])
        self.visited[node.entry] = True
        self.candidates = [(d, node.entry)]  # min-heap: (dist, local_id)
        self.seen = [(d, node.entry)]        # все посещённые вершины
        self.top = [(-d, node.entry)]        # max-heap (через минус): top-ef
        self.ef = 1

    def run(self, ef, c):
        """Продолжить поиск до ширины ef; вернуть до c лучших: (ids, dists)."""
        ef = max(ef, c)
        if ef > self.ef:
            self.ef = ef
            self.top = [(-d, i) for d, i in heapq.nsmallest(ef, self.seen)]
            heapq.heapify(self.top)

        node = self.node
        candidates, top, seen, visited = self.candidates, self.top, self.seen, self.visited
        while candidates and (len(seen) < ef or candidates[0][0] <= -top[0][0]):
            _, cur = heapq.heappop(candidates)
            node.work += 1
            neighbors = node.graph[cur]
            new = neighbors[~visited[neighbors]]
            if len(new) == 0:
                continue
            visited[new] = True
            dists = node.dist_to(self.query, new)
            for nb, dn in zip(new.tolist(), dists.tolist()):
                seen.append((dn, nb))
                heapq.heappush(candidates, (dn, nb))
                if len(top) < ef or dn < -top[0][0]:
                    heapq.heappush(top, (-dn, nb))
                    if len(top) > ef:
                        heapq.heappop(top)

        best = sorted((-d, i) for d, i in top)[:c]
        ids = node.ids[np.array([i for _, i in best], dtype=np.int64)]
        dists = np.array([d for d, _ in best], dtype=np.float32)
        return ids, dists


class GraphBaselineCoordinator:
    """Базовая схема на графовом индексе: один раунд, узел отдаёт c кандидатов."""

    def __init__(self, nodes):
        self.nodes = nodes

    def search(self, query, k, c, ef=64):
        """Вернуть (ids глобального Top-K, candidates_sent, rounds)."""
        merged = []
        for node in self.nodes:
            ids, dists = node.start(query).run(ef, c)
            merged.extend(zip(dists.tolist(), ids.tolist()))
        merged.sort()
        ids = np.array([j for _, j in merged[:k]], dtype=np.int64)
        return ids, len(merged), 1


class GraphAdaptiveCoordinator:
    """Адаптивная схема с тремя улучшениями.

    1. Инкрементальный локальный поиск: состояние обхода узла (LocalSearch)
       переиспользуется, повторного обхода посещённых вершин нет.
    2. Адаптивный шаг: крупный в начале и для сильно перспективных узлов
       (граница сильно ниже порога), малый — у границы порога.
    3. Адаптивный ef: ширина локального поиска растёт только у перспективных
       узлов (при каждом их расширении), неперспективные узлы не опрашиваются.
    """

    def __init__(self, nodes):
        self.nodes = nodes

    def search(self, query, k, c0=4, step_max=8, max_budget=100,
               ef0=64, ef_max=256, max_rounds=16,
               incremental=True, adaptive_step=True, adaptive_ef=True):
        """Вернуть (ids глобального Top-K, candidates_sent, rounds).

        Флаги incremental / adaptive_step / adaptive_ef нужны для абляций:
        отключают соответствующее улучшение.
        """
        n = len(self.nodes)
        states = [node.start(query) for node in self.nodes]
        results = [[] for _ in range(n)]     # [(dist, id)] по каждому узлу
        sent_ids = [set() for _ in range(n)]
        budget = [0] * n
        ef = [0] * n
        frontier = [np.inf] * n
        sent = 0
        rounds = 1  # первый раунд: все узлы параллельно с c0 и ef0

        def fetch(i, c, e):
            node = self.nodes[i]
            c = min(c, node.size)
            if incremental:
                state = states[i]
            else:
                state = node.start(query)  # абляция: поиск заново с большим ef
            ids, dists = state.run(e, c)
            pairs = sorted(zip(dists.tolist(), ids.tolist()))
            fresh = [j for _, j in pairs if j not in sent_ids[i]]
            sent_ids[i].update(fresh)
            results[i] = pairs
            budget[i] = len(pairs)
            ef[i] = e
            frontier[i] = pairs[-1][0] if pairs else np.inf
            return len(fresh)

        for i in range(n):
            sent += fetch(i, c0, ef0)

        for _ in range(max_rounds):
            merged = sorted(p for res in results for p in res)
            threshold = merged[k - 1][0] if len(merged) >= k else np.inf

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
            if not adaptive_step:
                step = 2  # абляция: фиксированный шаг
            elif np.isinf(threshold):
                step = step_max  # пока Top-K не набран, берём крупный шаг
            else:
                best_dist = merged[0][0]
                gap = (threshold - frontier[best]) / max(threshold - best_dist, 1e-12)
                step = max(1, min(step_max, int(round(step_max * min(1.0, gap)))))
            new_budget = min(budget[best] + step, limit)
            if adaptive_ef:
                new_ef = min(ef_max, max(ef[best] * 2, new_budget))
            else:
                new_ef = max(ef0, new_budget)  # абляция: ef фиксирован

            fresh = fetch(best, new_budget, new_ef)
            sent += fresh
            rounds += 1
            if fresh == 0:
                budget[best] = limit  # узел исчерпан

        merged = sorted(p for res in results for p in res)
        if len(merged) < k:
            raise RuntimeError("Недостаточно кандидатов для Top-K: увеличьте параметры graph-adaptive")
        ids = np.array([j for _, j in merged[:k]], dtype=np.int64)
        return ids, sent, rounds
