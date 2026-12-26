"""Бенчмарк базовой схемы распределённого ANN-поиска.

Каждый узел возвращает фиксированное число кандидатов C, координатор
объединяет их и выбирает глобальный Top-K.

Запуск:
    python main.py

Результаты: таблица в консоли и файл results.csv.
"""

import argparse
import csv
import time

import faiss
import numpy as np

from ann import Coordinator, Node
from dataset import exact_topk, make_dataset


def recall_at_k(found, truth, k):
    """Средний Recall@K по всем запросам."""
    hits = [len(set(found[i, :k]) & set(truth[i])) / k for i in range(len(truth))]
    return float(np.mean(hits))


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк базовой схемы распределённого ANN-поиска")
    parser.add_argument("--n-base", type=int, default=20000, help="размер базы")
    parser.add_argument("--n-queries", type=int, default=200, help="число запросов")
    parser.add_argument("--dim", type=int, default=128, help="размерность вектора")
    parser.add_argument("--k", type=int, default=10, help="K в Recall@K")
    parser.add_argument("--nodes", type=int, default=4, help="число виртуальных узлов")
    parser.add_argument("--ef", type=int, default=64, help="efSearch локального HNSW (фиксирован)")
    parser.add_argument("--budgets", type=str, default="5,10,20,50,100", help="значения C через запятую")
    parser.add_argument("--warmup", type=int, default=10, help="запросов на прогрев")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results.csv")
    args = parser.parse_args()

    faiss.omp_set_num_threads(1)  # честное время одного узла

    base, queries = make_dataset(args.n_base, args.n_queries, args.dim, seed=args.seed)
    truth = exact_topk(base, queries, args.k)

    shards = np.array_split(base, args.nodes)
    offsets = np.cumsum([0] + [len(s) for s in shards[:-1]])
    nodes = [
        Node(shard, np.arange(offset, offset + len(shard)), ef=args.ef)
        for shard, offset in zip(shards, offsets)
    ]
    coordinator = Coordinator(nodes)

    bytes_per_candidate = args.dim * 4 + 8  # float32-вектор + int64 id
    budgets = [int(x) for x in args.budgets.split(",")]

    print(f"База: {args.n_base} x {args.dim}, запросов: {args.n_queries}, K={args.k}, "
          f"узлов: {args.nodes}, ef={args.ef}")

    rows = []
    for c in budgets:
        if c * args.nodes < args.k:
            raise SystemExit(f"Слишком малый C={c}: всего кандидатов {c * args.nodes} < K={args.k}")

        for i in range(min(args.warmup, len(queries))):
            coordinator.search(queries[i], args.k, c)

        found = np.empty((len(queries), args.k), dtype=np.int64)
        latencies = np.empty(len(queries))
        candidates = 0
        rounds = 0
        for i, query in enumerate(queries):
            start = time.perf_counter()
            ids, _, sent, r = coordinator.search(query, args.k, c)
            latencies[i] = (time.perf_counter() - start) * 1000
            found[i] = ids
            candidates += sent
            rounds += r

        row = {
            "mode": "baseline",
            "C": c,
            "recall@K": round(recall_at_k(found, truth, args.k), 4),
            "candidates_total": candidates,
            "candidates_per_query": round(candidates / len(queries), 1),
            "p50_ms": round(float(np.percentile(latencies, 50)), 3),
            "p95_ms": round(float(np.percentile(latencies, 95)), 3),
            "rounds_per_query": round(rounds / len(queries), 2),
            "bytes_total": candidates * bytes_per_candidate,
        }
        rows.append(row)

    header = "  ".join(f"{key:>18}" for key in rows[0])
    print(header)
    for row in rows:
        print("  ".join(f"{str(row[key]):>18}" for key in row))

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nСохранено: {args.output}")


if __name__ == "__main__":
    main()
