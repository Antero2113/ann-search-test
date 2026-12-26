"""Проверка сценариев, где adaptive может обгонять baseline по Recall@K."""

import sys
sys.path.insert(0, "/home/antero/study/ann-search-test")

import faiss
import numpy as np

from ann import AdaptiveCoordinator, Coordinator, Node
from dataset import exact_topk

faiss.omp_set_num_threads(1)


def recall(coordinator, queries, truth, k, **kwargs):
    hits = []
    cand = 0
    for q in queries:
        ids, sent, _ = coordinator.search(q, k, **kwargs)
        hits.append(len(set(ids) & set(truth[len(hits)])) / k)
        cand += sent
    return float(np.mean(hits)), cand / len(queries)


def build(nodes_vec):
    nodes = []
    offset = 0
    for v in nodes_vec:
        ids = np.arange(offset, offset + len(v))
        nodes.append(Node(v, ids, ef=64))
        offset += len(v)
    return nodes


# Сценарий 1: шардирование по кластерам (запрос попадает в один "горячий" узел)
rng = np.random.default_rng(7)
dim, n_per_cluster, nq, k = 128, 5000, 200, 10
centers = rng.normal(size=(4, dim)).astype(np.float32) * 3
shards = [(centers[c] + 0.3 * rng.normal(size=(n_per_cluster, dim))).astype(np.float32) for c in range(4)]
base = np.vstack(shards)
# запросы — из кластера 0
queries = (centers[0] + 0.3 * rng.normal(size=(nq, dim))).astype(np.float32)
truth = exact_topk(base, queries, k)
nodes = build(shards)
coord, adapt = Coordinator(nodes), AdaptiveCoordinator(nodes)
print("== Сценарий 1: все true top-K в одном узле (шардирование по кластерам) ==")
for c in (5, 10):
    r, cand = recall(coord, queries, truth, k, c=c)
    print(f"  baseline C={c:<3} recall={r:.4f} cand/query={cand:.1f}")
r, cand = recall(adapt, queries, truth, k, c0=2, step=2, max_budget=100, max_rounds=32)
print(f"  adaptive      recall={r:.4f} cand/query={cand:.1f}")

# Сценарий 2: случайное шардирование, но K большое (K=50)
rng = np.random.default_rng(42)
base = rng.normal(size=(20000, dim)).astype(np.float32)
queries = rng.normal(size=(100, dim)).astype(np.float32)
k = 50
truth = exact_topk(base, queries, k)
shards = np.array_split(base, 4)
nodes = build(shards)
coord, adapt = Coordinator(nodes), AdaptiveCoordinator(nodes)
print("== Сценарий 2: K=50, 4 узла, ef=64 ==")
for c in (10, 15, 20, 25):
    r, cand = recall(coord, queries, truth, k, c=c)
    print(f"  baseline C={c:<3} recall={r:.4f} cand/query={cand:.1f}")
r, cand = recall(adapt, queries, truth, k, c0=5, step=5, max_budget=200, max_rounds=64)
print(f"  adaptive      recall={r:.4f} cand/query={cand:.1f}")

# Сценарий 3: baseline C < K, случайное шардирование, K=10
rng = np.random.default_rng(42)
base = rng.normal(size=(20000, dim)).astype(np.float32)
queries = rng.normal(size=(200, dim)).astype(np.float32)
k = 10
truth = exact_topk(base, queries, k)
shards = np.array_split(base, 4)
nodes = build(shards)
coord, adapt = Coordinator(nodes), AdaptiveCoordinator(nodes)
print("== Сценарий 3: K=10, 4 узла, ef=64, малое C ==")
for c in (2, 3, 4, 5):
    r, cand = recall(coord, queries, truth, k, c=c)
    print(f"  baseline C={c:<3} recall={r:.4f} cand/query={cand:.1f}")
r, cand = recall(adapt, queries, truth, k, c0=2, step=2, max_budget=100, max_rounds=32)
print(f"  adaptive      recall={r:.4f} cand/query={cand:.1f}")
