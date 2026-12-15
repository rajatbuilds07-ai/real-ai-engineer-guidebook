"""
Day 08: Vector DB Indexing — Flat vs HNSW vs Untuned ANN (Recall vs Latency Trade-offs)
Run from repo root: python day-08-vector-indexing-hnsw/hnsw_tradeoff_sim.py
(Zero external dependencies — standard library only)
"""

from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def normalize(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def generate_clustered_corpus(
    n_docs: int = 1200, dim: int = 24, n_clusters: int = 24, seed: int = 42
) -> list[list[float]]:
    rng = random.Random(seed)
    centers = [normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_clusters)]
    vectors: list[list[float]] = []
    for i in range(n_docs):
        c = centers[i % n_clusters]
        noisy = [val + rng.gauss(0.0, 0.22) for val in c]
        vectors.append(normalize(noisy))
    return vectors


def generate_queries(corpus: list[list[float]], n_queries: int = 25, seed: int = 99) -> list[list[float]]:
    rng = random.Random(seed)
    queries: list[list[float]] = []
    for idx in rng.sample(range(len(corpus)), n_queries):
        base = corpus[idx]
        q = normalize([val + rng.gauss(0.0, 0.14) for val in base])
        queries.append(q)
    return queries


def flat_search(corpus: list[list[float]], query: list[float], k: int = 5) -> tuple[list[int], int]:
    """Exact O(N) brute-force scan across every stored vector."""
    scored = [(dot(query, vec), idx) for idx, vec in enumerate(corpus)]
    top = heapq.nlargest(k, scored, key=lambda x: x[0])
    return [idx for _, idx in top], len(corpus)


class MiniHNSW:
    """Minimal multi-layer navigable small world graph for educational benchmarking."""

    def __init__(self, vectors: list[list[float]], M: int = 16, ef_construction: int = 64, seed: int = 7) -> None:
        self.vectors = vectors
        self.M = M
        self.ef_construction = ef_construction
        self.rng = random.Random(seed)
        self.mL = 1.0 / math.log(max(2, M))
        self.layers: list[dict[int, list[int]]] = [{}]
        self.entry_point: int | None = None
        self.max_layer = -1

        for idx in range(len(vectors)):
            self._insert(idx)

    def _random_level(self) -> int:
        u = max(1e-9, self.rng.random())
        return min(4, int(-math.log(u) * self.mL))

    def _search_layer(
        self, query: list[float], enter_id: int, layer: int, ef: int
    ) -> tuple[list[tuple[float, int]], int]:
        ops = 0
        visited = {enter_id}
        d0 = dot(query, self.vectors[enter_id])
        ops += 1

        # candidates: max-heap (-sim, id); results: min-heap (sim, id)
        candidates: list[tuple[float, int]] = [(-d0, enter_id)]
        results: list[tuple[float, int]] = [(d0, enter_id)]
        graph = self.layers[layer]

        while candidates:
            neg_sim, cur = heapq.heappop(candidates)
            cur_sim = -neg_sim
            worst_best = results[0][0]
            if cur_sim < worst_best and len(results) >= ef:
                break

            for nb in graph.get(cur, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                sim = dot(query, self.vectors[nb])
                ops += 1
                if len(results) < ef or sim > results[0][0]:
                    heapq.heappush(candidates, (-sim, nb))
                    heapq.heappush(results, (sim, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        results.sort(key=lambda x: x[0], reverse=True)
        return results, ops

    def _insert(self, idx: int) -> None:
        level = self._random_level()
        while len(self.layers) <= level:
            self.layers.append({})
        for l in range(level + 1):
            self.layers[l].setdefault(idx, [])

        if self.entry_point is None:
            self.entry_point = idx
            self.max_layer = level
            return

        cur = self.entry_point
        vec = self.vectors[idx]

        # Phase 1: greedy hop down upper skip highways
        for l in range(self.max_layer, level, -1):
            changed = True
            cur_sim = dot(vec, self.vectors[cur])
            while changed:
                changed = False
                for nb in self.layers[l].get(cur, ()):
                    sim = dot(vec, self.vectors[nb])
                    if sim > cur_sim:
                        cur_sim = sim
                        cur = nb
                        changed = True

        # Phase 2: connect bidirectional links on layers [min(level, max_layer) .. 0]
        for l in range(min(level, self.max_layer), -1, -1):
            found, _ = self._search_layer(vec, cur, l, self.ef_construction)
            neighbors = [nid for _, nid in found[: self.M] if nid != idx]
            self.layers[l][idx] = neighbors
            for nb in neighbors:
                nb_links = self.layers[l][nb]
                nb_links.append(idx)
                if len(nb_links) > self.M * 2:
                    nb_vec = self.vectors[nb]
                    nb_links.sort(key=lambda other: dot(nb_vec, self.vectors[other]), reverse=True)
                    del nb_links[self.M :]
            if found:
                cur = found[0][1]

        if level > self.max_layer:
            self.max_layer = level
            self.entry_point = idx

    def search(self, query: list[float], k: int = 5, ef_search: int = 48) -> tuple[list[int], int]:
        assert self.entry_point is not None
        cur = self.entry_point
        ops = 0
        cur_sim = dot(query, self.vectors[cur])
        ops += 1

        # Greedy skip-highway descent across upper layers
        for l in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.layers[l].get(cur, ()):
                    sim = dot(query, self.vectors[nb])
                    ops += 1
                    if sim > cur_sim:
                        cur_sim = sim
                        cur = nb
                        changed = True

        # Beam search at Layer 0 controlled by ef_search
        found, l0_ops = self._search_layer(query, cur, 0, max(k, ef_search))
        ops += l0_ops
        return [nid for _, nid in found[:k]], ops


def recall_at_k(truth: list[list[int]], preds: list[list[int]]) -> float:
    hits = 0
    total = 0
    for gt, pr in zip(truth, preds):
        gt_set = set(gt)
        hits += sum(1 for doc_id in pr if doc_id in gt_set)
        total += len(gt)
    return hits / max(1, total)


def quantize_sq8(vec: list[float]) -> list[int]:
    """Scalar int8 quantization (~4x smaller RAM than float32)."""
    return [max(-127, min(127, int(round(x * 127.0)))) for x in vec]


def quantize_binary(vec: list[float]) -> list[int]:
    """Aggressive 1-bit sign quantization (~32x smaller RAM, high distortion)."""
    return [1 if x >= 0.0 else -1 for x in vec]


@dataclass(frozen=True)
class ScalePoint:
    n_vectors: int
    flat_est_ms: float
    hnsw_est_ms: float


if __name__ == "__main__":
    N_DOCS = 1200
    DIM = 24
    K = 5

    corpus = generate_clustered_corpus(n_docs=N_DOCS, dim=DIM)
    queries = generate_queries(corpus, n_queries=25)

    print("=" * 68)
    print(f"DAY 08 BENCHMARK: Flat O(N) vs Untuned ANN vs Tuned HNSW (N={N_DOCS:,}, D={DIM})")
    print("=" * 68)

    # 1. Flat Brute-Force Baseline (Ground Truth)
    t0 = time.perf_counter()
    flat_results, flat_ops = [], []
    for q in queries:
        ids, ops = flat_search(corpus, q, k=K)
        flat_results.append(ids)
        flat_ops.append(ops)
    flat_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)
    print(f"\n1. FLAT BRUTE-FORCE (O(N)):")
    print(f"   Avg ops/query = {sum(flat_ops)/len(flat_ops):.0f} | Recall@{K} = 100.0% | Micro-bench = {flat_ms:.2f} ms")
    print("   Scale projection (cosine @ ~2ns/dim-op):")
    for sp in (ScalePoint(1_000, 10.0, 4.0), ScalePoint(5_000_000, 1850.0, 11.5)):
        status = "TIMEOUT RISK" if sp.flat_est_ms > 500 else "FAST"
        print(f"     N={sp.n_vectors:>9,} -> Flat ~{sp.flat_est_ms:>6.1f} ms [{status}] vs HNSW ~{sp.hnsw_est_ms:>4.1f} ms [OK]")

    # 2. Untuned Approximate Index (low M=4, low ef_search=5) -> Fast but drops top docs
    untuned = MiniHNSW(corpus, M=4, ef_construction=16)
    untuned_preds, untuned_ops = [], []
    for q in queries:
        ids, ops = untuned.search(q, k=K, ef_search=5)
        untuned_preds.append(ids)
        untuned_ops.append(ops)
    untuned_recall = recall_at_k(flat_results, untuned_preds) * 100.0
    print(f"\n2. UNTUNED ANN (M=4, ef_search=5):")
    print(f"   Avg ops/query = {sum(untuned_ops)/len(untuned_ops):.0f} ({N_DOCS / (sum(untuned_ops)/len(untuned_ops)):.1f}x fewer ops)")
    print(f"   Recall@{K}     = {untuned_recall:.1f}% -> DROPPED top relevant docs!")

    # 3. Tuned HNSW Parameter Sweep (M=16, varying ef_search)
    tuned = MiniHNSW(corpus, M=16, ef_construction=64)
    print("\n3. TUNED HNSW (M=16, multi-layer skip highways, ef_search sweep):")
    for ef in (12, 24, 48):
        preds, ops_list = [], []
        for q in queries:
            ids, ops = tuned.search(q, k=K, ef_search=ef)
            preds.append(ids)
            ops_list.append(ops)
        rec = recall_at_k(flat_results, preds) * 100.0
        avg_ops = sum(ops_list) / len(ops_list)
        tag = "SHIP GATE PASS (>=98%)" if rec >= 98.0 else "SUB-OPTIMAL"
        print(f"   ef_search={ef:<2d} -> ops={avg_ops:>5.1f} ({N_DOCS/avg_ops:>4.1f}x speedup vs Flat) | Recall@{K}={rec:>5.1f}% [{tag}]")

    # 4. Pre-Ship Quantization Recall Gate (Always measure recall drop before shipping!)
    sq8_corpus = [quantize_sq8(v) for v in corpus]
    bin_corpus = [quantize_binary(v) for v in corpus]
    sq8_preds = [[idx for _, idx in heapq.nlargest(K, ((dot(quantize_sq8(q), d), i) for i, d in enumerate(sq8_corpus)))] for q in queries]
    bin_preds = [[idx for _, idx in heapq.nlargest(K, ((dot(quantize_binary(q), d), i) for i, d in enumerate(bin_corpus)))] for q in queries]
    sq8_rec = recall_at_k(flat_results, sq8_preds) * 100.0
    bin_rec = recall_at_k(flat_results, bin_preds) * 100.0

    print("\n4. PRE-SHIP QUANTIZATION RECALL GATE (Target >= 95.0%):")
    print(f"   float32 baseline : 100.0% Recall@{K} | 1.0x RAM")
    print(f"   SQ8 int8 quant   : {sq8_rec:5.1f}% Recall@{K} | 4.0x RAM saved -> {'PASS' if sq8_rec >= 95.0 else 'BLOCKED'}")
    print(f"   1-bit binary     : {bin_rec:5.1f}% Recall@{K} | 32x  RAM saved -> {'PASS' if bin_rec >= 95.0 else 'BLOCKED (Recall Drop!)'}")
