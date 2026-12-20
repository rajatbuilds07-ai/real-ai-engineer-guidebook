# Run from repo root: python day-14-incremental-rag-sync/incremental_sync_demo.py
"""
Day 14 — Freshness & Incremental Indexing (Doc Hashing & Stale Tombstones)
100-Day AI Engineer Series (@rajatbuilds.ai)

Demonstrates using pure Python stdlib:
1. Why nightly full 50,000-doc re-indexing wastes ~98.8% of embed compute & API spend.
2. Why append-only updates leave ghost chunks from edited/deleted docs in Top-K retrieval.
3. Production Fix 1: SHA-256 content hashing on normalized docs & chunks to embed delta-only.
4. Production Fix 2: doc_version tombstones (delete or is_active=False) for zero stale retrieval.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def normalize_text(text: str) -> str:
    """Collapse whitespace so formatting-only diffs don't trigger false re-embeds."""
    return re.sub(r"\s+", " ", text.strip())


def sha256_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class SourceDoc:
    doc_id: str
    version: int
    sections: tuple[str, ...]

    @property
    def content_hash(self) -> str:
        return sha256_hash("\n".join(self.sections))


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    doc_version: int
    section_hash: str
    text: str
    is_active: bool = True


@dataclass
class VectorIndex:
    chunks: dict[str, IndexedChunk] = field(default_factory=dict)
    doc_hashes: dict[str, str] = field(default_factory=dict)
    doc_versions: dict[str, int] = field(default_factory=dict)
    embed_calls: int = 0

    def embed_and_upsert(self, chunk_id: str, doc_id: str, version: int, text: str) -> None:
        self.embed_calls += 1
        self.chunks[chunk_id] = IndexedChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            doc_version=version,
            section_hash=sha256_hash(text),
            text=text,
            is_active=True,
        )

    def retrieve(self, query: str, active_only: bool = False, top_k: int = 3) -> list[IndexedChunk]:
        q_tokens = set(re.findall(r"[a-z0-9$]+", query.lower()))
        scored: list[tuple[int, int, IndexedChunk]] = []
        for ch in self.chunks.values():
            if active_only and not ch.is_active:
                continue
            c_tokens = set(re.findall(r"[a-z0-9$]+", ch.text.lower()))
            overlap = len(q_tokens & c_tokens)
            if overlap > 0:
                # Stale legacy chunks often tie or win on historical keyword density
                tie_bias = 1 if "2024" in ch.text else 0
                scored.append((overlap, tie_bias, ch))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:top_k]]


def naive_append_only_sync(index: VectorIndex, current_docs: list[SourceDoc]) -> None:
    """Anti-pattern: appends new versions without hashing unchanged docs or purging old versions."""
    for doc in current_docs:
        for i, sec in enumerate(doc.sections, start=1):
            cid = f"{doc.doc_id}#v{doc.version}_c{i}"
            index.embed_and_upsert(cid, doc.doc_id, doc.version, sec)


def production_incremental_sync(
    index: VectorIndex,
    current_docs: list[SourceDoc],
    hard_delete: bool = False,
) -> dict[str, int]:
    """SHA-256 content-hash diffing + version tombstones / pruning."""
    stats = {"scanned": 0, "skipped": 0, "embedded_chunks": 0, "purged_chunks": 0}
    live_ids = {d.doc_id for d in current_docs}

    # 1. Purge chunks for documents deleted from source
    for existing_doc_id in list(index.doc_hashes.keys()):
        if existing_doc_id not in live_ids:
            stats["purged_chunks"] += _deactivate_or_delete_doc(index, existing_doc_id, hard_delete)
            index.doc_hashes.pop(existing_doc_id, None)
            index.doc_versions.pop(existing_doc_id, None)

    # 2. Hash-diff remaining & new docs
    for doc in current_docs:
        stats["scanned"] += 1
        new_hash = doc.content_hash
        if index.doc_hashes.get(doc.doc_id) == new_hash:
            stats["skipped"] += 1
            continue

        # Document changed or new: tombstone/delete superseded version chunks first
        if doc.doc_id in index.doc_versions:
            stats["purged_chunks"] += _deactivate_or_delete_doc(index, doc.doc_id, hard_delete)

        for i, sec in enumerate(doc.sections, start=1):
            cid = f"{doc.doc_id}#v{doc.version}_c{i}"
            index.embed_and_upsert(cid, doc.doc_id, doc.version, sec)
            stats["embedded_chunks"] += 1

        index.doc_hashes[doc.doc_id] = new_hash
        index.doc_versions[doc.doc_id] = doc.version

    return stats


def _deactivate_or_delete_doc(index: VectorIndex, doc_id: str, hard_delete: bool) -> int:
    count = 0
    for cid in list(index.chunks.keys()):
        ch = index.chunks[cid]
        if ch.doc_id == doc_id and ch.is_active:
            if hard_delete:
                del index.chunks[cid]
            else:
                ch.is_active = False
            count += 1
    return count


def main() -> None:
    night_1_docs = [
        SourceDoc("pricing.html", 1, ("Pro plan pricing is $49 / mo (2024 rate).", "Enterprise pricing includes 99.9% SLA.")),
        SourceDoc("faq.md", 1, ("Reset password via Account -> Security settings.",)),
        SourceDoc("legacy_promo.md", 1, ("2024 Pro plan promo code SAVE20 gives $49 / mo rate.",)),
    ]
    night_2_docs = [
        SourceDoc("pricing.html", 2, ("Pro plan pricing is $79 / mo (live rate).", "Enterprise pricing includes 99.9% SLA.")),
        SourceDoc("faq.md", 1, ("Reset password via Account -> Security settings.",)),  # unchanged
        SourceDoc("sla_2026.pdf", 1, ("Standard response SLA is 4 hours for P1 incidents.",)),  # new
        # legacy_promo.md was deleted from CMS!
    ]

    print("=== 1. Naive Append-Only Sync (Ghost Chunk Bug) ===")
    naive_idx = VectorIndex()
    naive_append_only_sync(naive_idx, night_1_docs)
    naive_append_only_sync(naive_idx, night_2_docs)
    naive_hits = naive_idx.retrieve("What is the 2024 Pro plan pricing?", active_only=False, top_k=3)
    for h in naive_hits:
        print(f"  [GHOST LEAK] {h.chunk_id:<22} | active={h.is_active} | {h.text}")

    print("\n=== 2. Production Incremental Sync (SHA-256 + Tombstones) ===")
    prod_idx = VectorIndex()
    init_stats = production_incremental_sync(prod_idx, night_1_docs, hard_delete=False)
    print(f"  Night 1 initial sync : {init_stats}")

    delta_stats = production_incremental_sync(prod_idx, night_2_docs, hard_delete=False)
    print(f"  Night 2 delta sync   : {delta_stats}")

    prod_hits = prod_idx.retrieve("What is the Pro plan pricing?", active_only=True, top_k=3)
    stale_hits = [h for h in prod_hits if "$49" in h.text or "legacy_promo" in h.doc_id]
    for h in prod_hits:
        print(f"  [CLEAN HIT ] {h.chunk_id:<22} | active={h.is_active} | {h.text}")

    # Scale projection for 50,000-doc corpus (1.2% daily churn = 600 docs)
    total_corpus = 50_000
    changed_docs = 600
    skipped_docs = total_corpus - changed_docs
    saved_pct = (skipped_docs / total_corpus) * 100.0
    print("\n=== 3. Corpus Scale Impact (50,000 Docs, 1.2% Daily Churn) ===")
    print(f"  Nightly Full Rebuild : {total_corpus:,} docs (~400,000 chunks) re-embedded every night")
    print(f"  SHA-256 Delta Sync   : scanned={total_corpus:,} | skipped={skipped_docs:,} ({saved_pct:.1f}% saved) | embedded={changed_docs:,} | stale={len(stale_hits)}")


if __name__ == "__main__":
    main()
