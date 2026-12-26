"""Бенчмарк распределённого ANN-поиска: базовая и адаптивная схемы.

Запуск:
    python main.py

Результаты: таблица в консоли и файл results.csv.
"""

import argparse
import csv
import time

import faiss
import numpy as np

from ann import AdaptiveCoordinator, Coordinator, Node
from dataset import exact_topk, make_dataset
from graph import GraphAdaptiveCoordinator, GraphBaselineCoordinator, GraphNode


def recall_at_k(found, truth, k):
    """Средний Recall@K по всем запросам."""
    hits = [len(set(found[i, :k]) & set(truth[i])) / k for i in range(len(truth))]
    return float(np.mean(hits))


def measure(search, queries, truth, k, warmup):
    """search(query) -> (ids, candidates_sent, rounds); вернуть словарь метрик."""
    for i in range(min(warmup, len(queries))):
        search(queries[i])

    found = np.empty((len(queries), k), dtype=np.int64)
    latencies = np.empty(len(queries))
    candidates = 0
    rounds = 0
    for i, query in enumerate(queries):
        start = time.perf_counter()
        ids, sent, r = search(query)
        latencies[i] = (time.perf_counter() - start) * 1000
        found[i] = ids
        candidates += sent
        rounds += r

    return {
        "recall@K": round(recall_at_k(found, truth, k), 4),
        "candidates_total": candidates,
        "candidates_per_query": round(candidates / len(queries), 1),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "rounds_per_query": round(rounds / len(queries), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк распределённого ANN-поиска")
    parser.add_argument("--n-base", type=int, default=20000, help="размер базы")
    parser.add_argument("--n-queries", type=int, default=200, help="число запросов")
    parser.add_argument("--dim", type=int, default=128, help="размерность вектора")
    parser.add_argument("--k", type=int, default=10, help="K в Recall@K")
    parser.add_argument("--nodes", type=int, default=4, help="число виртуальных узлов")
    parser.add_argument("--ef", type=int, default=64, help="efSearch локального HNSW (фиксирован)")
    parser.add_argument("--warmup", type=int, default=10, help="запросов на прогрев")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", default="all",
                        choices=["all", "both", "baseline", "adaptive",
                                 "graph-baseline", "graph-adaptive"],
                        help="all = faiss-схемы + графовые схемы")
    parser.add_argument("--budgets", type=str, default="5,10,20,50,100",
                        help="значения C для baseline через запятую")
    parser.add_argument("--c0", type=int, default=2, help="стартовый бюджет узла (adaptive)")
    parser.add_argument("--step", type=int, default=2, help="шаг роста бюджета узла (adaptive)")
    parser.add_argument("--max-budget", type=int, default=100,
                        help="максимальный бюджет узла (adaptive)")
    parser.add_argument("--max-rounds", type=int, default=32,
                        help="максимум раундов доопроса (adaptive)")
    parser.add_argument("--graph-ef", type=int, default=64, help="ef для graph-baseline")
    parser.add_argument("--graph-budgets", type=str, default="10,20,50",
                        help="значения C для graph-baseline через запятую")
    parser.add_argument("--g-c0", type=int, default=4, help="стартовый бюджет узла (graph-adaptive)")
    parser.add_argument("--g-step-max", type=int, default=8, help="максимальный шаг (graph-adaptive)")
    parser.add_argument("--g-ef0", type=int, default=64, help="стартовый ef (graph-adaptive)")
    parser.add_argument("--g-ef-max", type=int, default=256, help="максимальный ef (graph-adaptive)")
    parser.add_argument("--g-max-budget", type=int, default=100,
                        help="максимальный бюджет узла (graph-adaptive)")
    parser.add_argument("--g-max-rounds", type=int, default=16,
                        help="максимум раундов доопроса (graph-adaptive)")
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
    adaptive = AdaptiveCoordinator(nodes)

    bytes_per_candidate = args.dim * 4 + 8  # float32-вектор + int64 id

    print(f"База: {args.n_base} x {args.dim}, запросов: {args.n_queries}, K={args.k}, "
          f"узлов: {args.nodes}, ef={args.ef}")

    rows = []
    if args.mode in ("all", "both", "baseline"):
        for c in [int(x) for x in args.budgets.split(",")]:
            if c * args.nodes < args.k:
                raise SystemExit(f"Слишком малый C={c}: всего кандидатов {c * args.nodes} < K={args.k}")
            metrics = measure(lambda q, c=c: coordinator.search(q, args.k, c),
                              queries, truth, args.k, args.warmup)
            rows.append({"mode": "baseline", "config": f"C={c}", **metrics,
                         "bytes_total": metrics["candidates_total"] * bytes_per_candidate})

    if args.mode in ("all", "both", "adaptive"):
        config = f"c0={args.c0},step={args.step},max={args.max_budget}"
        metrics = measure(
            lambda q: adaptive.search(q, args.k, args.c0, args.step,
                                      args.max_budget, args.max_rounds),
            queries, truth, args.k, args.warmup)
        rows.append({"mode": "adaptive", "config": config, **metrics,
                     "bytes_total": metrics["candidates_total"] * bytes_per_candidate})

    if args.mode in ("all", "graph-baseline", "graph-adaptive"):
        graph_nodes = [
            GraphNode(shard, np.arange(offset, offset + len(shard)))
            for shard, offset in zip(shards, offsets)
        ]
        graph_coordinator = GraphBaselineCoordinator(graph_nodes)
        graph_adaptive = GraphAdaptiveCoordinator(graph_nodes)

        def graph_work():
            return sum(node.work for node in graph_nodes)

        if args.mode in ("all", "graph-baseline"):
            for c in [int(x) for x in args.graph_budgets.split(",")]:
                before = graph_work()
                metrics = measure(
                    lambda q, c=c: graph_coordinator.search(q, args.k, c, ef=args.graph_ef),
                    queries, truth, args.k, args.warmup)
                metrics["expansions_total"] = graph_work() - before
                rows.append({"mode": "graph-baseline", "config": f"C={c},ef={args.graph_ef}",
                             **metrics,
                             "bytes_total": metrics["candidates_total"] * bytes_per_candidate})

        if args.mode in ("all", "graph-adaptive"):
            # полный вариант + абляции: отключение шага / ef / инкрементальности
            variants = [
                ("", dict(incremental=True, adaptive_step=True, adaptive_ef=True)),
                (" -step", dict(incremental=True, adaptive_step=False, adaptive_ef=True)),
                (" -ef", dict(incremental=True, adaptive_step=True, adaptive_ef=False)),
                (" -incr", dict(incremental=False, adaptive_step=True, adaptive_ef=True)),
            ]
            for suffix, opts in variants:
                config = (f"c0={args.g_c0},step<={args.g_step_max},"
                          f"ef={args.g_ef0}..{args.g_ef_max}{suffix}")
                before = graph_work()
                metrics = measure(
                    lambda q, opts=opts: graph_adaptive.search(
                        q, args.k, args.g_c0, args.g_step_max, args.g_max_budget,
                        args.g_ef0, args.g_ef_max, args.g_max_rounds, **opts),
                    queries, truth, args.k, args.warmup)
                metrics["expansions_total"] = graph_work() - before
                rows.append({"mode": "graph-adaptive", "config": config, **metrics,
                             "bytes_total": metrics["candidates_total"] * bytes_per_candidate})

    for row in rows:
        row.setdefault("expansions_total", "")

    columns = ["mode", "config", "recall@K", "candidates_total", "candidates_per_query",
               "p50_ms", "p95_ms", "rounds_per_query", "bytes_total", "expansions_total"]
    widths = {"mode": 15, "config": 42, **{c: 18 for c in columns[2:]}}
    print("  ".join(f"{c:>{widths[c]}}" for c in columns))
    for row in rows:
        print("  ".join(f"{str(row[c]):>{widths[c]}}" for c in columns))

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nСохранено: {args.output}")


if __name__ == "__main__":
    main()
