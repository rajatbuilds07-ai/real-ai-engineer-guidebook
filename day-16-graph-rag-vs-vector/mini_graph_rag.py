# Run from repo root: python day-16-graph-rag-vs-vector/mini_graph_rag.py
"""Day 16 — GraphRAG vs Vector RAG: Solving Multi-Hop Relationship Queries.

Zero external dependencies (Python standard library only).
Demonstrates why flat Top-K vector retrieval breaks on multi-hop entity joins
and how lightweight (Entity -> Relation -> Entity) adjacency traversal +
chunk_id provenance solves multi-hop queries cleanly in a hybrid RAG pipeline.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
import re
import time


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_doc: str
    text: str


@dataclass(frozen=True)
class Edge:
    src: str
    relation: str
    dst: str
    chunk_id: str


CORPUS: list[Chunk] = [
    Chunk(
        "C_01",
        "supplier_ledger_2026.md",
        "Apex Cloud Logistics is registered as a Tier-1 infrastructure supplier with SLA tier gold.",
    ),
    Chunk(
        "C_02",
        "corporate_filings_q4.md",
        "Annual filing confirms Apex Cloud Logistics is a wholly owned subsidiary of Horizon Holdings Group.",
    ),
    Chunk(
        "C_03",
        "vendor_ownership_registry.md",
        "Nimbus Security Systems shares parent ownership under Horizon Holdings Group in the EMEA division.",
    ),
    Chunk(
        "C_04",
        "procurement_faq.md",
        "Which parent company policy applies when vendors bid for Tier-1 supplier onboarding?",
    ),
    Chunk(
        "C_05",
        "vendor_review_notes.md",
        "Tier-1 suppliers and partner vendors must submit quarterly parent company compliance attestations.",
    ),
    Chunk(
        "C_06",
        "audit_checklist.md",
        "Vendor audits check supplier uptime, billing terms, and parent company tax registration.",
    ),
]

# Pre-extracted knowledge triples (e.g., extracted once at ingest time) with chunk provenance
TRIPLES: list[Edge] = [
    Edge("Tier-1 Suppliers", "INCLUDES", "Apex Cloud Logistics", "C_01"),
    Edge("Apex Cloud Logistics", "OWNED_BY", "Horizon Holdings Group", "C_02"),
    Edge("Horizon Holdings Group", "PARENT_OF", "Nimbus Security Systems", "C_03"),
]

ENTITY_ALIASES: dict[str, str] = {
    "tier-1": "Tier-1 Suppliers",
    "supplier": "Tier-1 Suppliers",
    "apex": "Apex Cloud Logistics",
    "horizon": "Horizon Holdings Group",
    "nimbus": "Nimbus Security Systems",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarity(q_tokens: list[str], d_tokens: list[str]) -> float:
    q_counts: dict[str, int] = defaultdict(int)
    d_counts: dict[str, int] = defaultdict(int)
    for tok in q_tokens:
        q_counts[tok] += 1
    for tok in d_tokens:
        d_counts[tok] += 1
    dot = sum(q_counts[t] * d_counts[t] for t in q_counts)
    norm_q = math.sqrt(sum(v * v for v in q_counts.values()))
    norm_d = math.sqrt(sum(v * v for v in d_counts.values()))
    if norm_q == 0.0 or norm_d == 0.0:
        return 0.0
    return dot / (norm_q * norm_d)


def flat_vector_topk(query: str, corpus: list[Chunk], top_k: int = 3) -> list[tuple[float, Chunk]]:
    q_toks = tokenize(query)
    scored = [(cosine_similarity(q_toks, tokenize(c.text)), c) for c in corpus]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def build_adjacency_graph(edges: list[Edge]) -> dict[str, list[Edge]]:
    adj: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        adj[edge.src].append(edge)
        # Allow reverse lookup so queries starting from either side find parent links
        adj[edge.dst].append(Edge(edge.dst, f"REV_{edge.relation}", edge.src, edge.chunk_id))
    return adj


def extract_seed_entities(query: str) -> list[str]:
    lowered = query.lower()
    seeds: list[str] = []
    for keyword, canonical in ENTITY_ALIASES.items():
        if keyword in lowered and canonical not in seeds:
            seeds.append(canonical)
    return seeds


def bfs_traverse(
    adj: dict[str, list[Edge]],
    seeds: list[str],
    max_hops: int = 3,
) -> tuple[list[Edge], list[str]]:
    visited_nodes: set[str] = set(seeds)
    queue: deque[tuple[str, int]] = deque((seed, 0) for seed in seeds)
    traversed_edges: list[Edge] = []
    seen_edge_keys: set[tuple[str, str, str, str]] = set()
    provenance_chunks: list[str] = []

    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for edge in adj.get(node, []):
            if edge.dst in visited_nodes:
                continue
            key = (edge.src, edge.dst, edge.chunk_id, edge.relation)
            if key not in seen_edge_keys:
                seen_edge_keys.add(key)
                traversed_edges.append(edge)
                if edge.chunk_id not in provenance_chunks:
                    provenance_chunks.append(edge.chunk_id)
            visited_nodes.add(edge.dst)
            queue.append((edge.dst, depth + 1))

    return traversed_edges, provenance_chunks


def hybrid_merge(
    vector_hits: list[tuple[float, Chunk]],
    graph_chunk_ids: list[str],
    corpus_by_id: dict[str, Chunk],
) -> list[Chunk]:
    merged: list[Chunk] = []
    seen: set[str] = set()
    # Prioritize graph-verified bridge chunks first, then top vector evidence
    for cid in graph_chunk_ids:
        if cid in corpus_by_id and cid not in seen:
            merged.append(corpus_by_id[cid])
            seen.add(cid)
    for _, chunk in vector_hits:
        if chunk.chunk_id not in seen:
            merged.append(chunk)
            seen.add(chunk.chunk_id)
    return merged


def run_comparison() -> None:
    query = "Which vendors share a parent company with our Tier-1 suppliers?"
    corpus_by_id = {c.chunk_id: c for c in CORPUS}
    required_bridge = {"C_01", "C_02", "C_03"}

    print("=" * 72)
    print(f"QUERY: {query}")
    print("=" * 72)

    # 1. Naive Flat Vector RAG (Top-3)
    t0 = time.perf_counter()
    vec_hits = flat_vector_topk(query, CORPUS, top_k=3)
    vec_ms = (time.perf_counter() - t0) * 1000
    vec_ids = {c.chunk_id for _, c in vec_hits}

    print("\n[1] FLAT VECTOR TOP-3 RETRIEVAL (Breaks on Multi-Hop Joins)")
    for score, chunk in vec_hits:
        print(f"  - [{chunk.chunk_id}] score={score:.3f} ({chunk.source_doc}): {chunk.text}")
    missing = sorted(required_bridge - vec_ids)
    print(f"  -> Bridge chunks retrieved: {sorted(vec_ids & required_bridge)} | MISSING: {missing}")
    print("  -> Result: FAIL (Top-K pulled surface keyword matches C_04/C_05, missed multi-hop links)")

    # 2. Hybrid GraphRAG (Vector Seed + BFS Adjacency Traversal)
    t1 = time.perf_counter()
    adj = build_adjacency_graph(TRIPLES)
    seeds = extract_seed_entities(query)
    edges, graph_chunk_ids = bfs_traverse(adj, seeds=seeds, max_hops=3)
    merged_ctx = hybrid_merge(vec_hits, graph_chunk_ids, corpus_by_id)
    graph_ms = (time.perf_counter() - t1) * 1000

    print("\n[2] HYBRID GRAPHRAG (Entity Seeds + 3-Hop Subgraph Traversal)")
    print(f"  -> Seed entity: {seeds}")
    print("  -> Traversed Relationship Path:")
    for edge in edges:
        print(f"     {edge.src} --[{edge.relation}]--> {edge.dst}  [chunk: {edge.chunk_id}]")
    print(f"  -> Graph provenance chunks: {graph_chunk_ids}")
    print("  -> Hybrid Context Passed to LLM (first 4 chunks):")
    for chunk in merged_ctx[:4]:
        print(f"     [{chunk.chunk_id}] ({chunk.source_doc}): {chunk.text}")

    assert required_bridge.issubset(set(graph_chunk_ids)), "Missing required multi-hop chunks!"
    print(
        f"\n  -> VERDICT: 200 OK — Solved 3-hop link (Apex -> Horizon -> Nimbus) "
        f"[vec={vec_ms:.2f}ms, graph_bfs={graph_ms:.2f}ms, full hybrid budget ~700ms]"
    )


if __name__ == "__main__":
    run_comparison()
