"""
Day 04: Production RAG — Why Naive Chunking Breaks Retrieval
Run: python day4_chunking.py (Zero external dependencies)
"""

import re
from dataclasses import dataclass

# Sample production document (Policy + Pricing Table)
SAMPLE_DOC = """# Refund & Cancellation Policy

Customers on the Pro Plan are eligible for a full refund if they cancel within 14 days of their initial purchase. After 14 days, cancellations stop future billing but do not trigger partial refunds.

## Enterprise SLA Tiers

| Tier | Response Time | Uptime SLA | Monthly Cost |
| :--- | :--- | :--- | :--- |
| Starter | 24 hours | 99.5% | $49 |
| Growth | 4 hours | 99.9% | $199 |
| Enterprise | 15 minutes | 99.99% | $999 |

## Escalation Rules

If a P0 production outage lasts longer than 30 minutes, Enterprise customers automatically receive a 10% service credit on their next invoice without needing to file a support ticket.
"""


# ---------------------------------------------------------
# 1. THE PROBLEM: Naive Fixed-Size Chunking
# ---------------------------------------------------------
def naive_fixed_chunking(text: str, chunk_size: int = 160) -> list[str]:
    """Blindly slices text every N characters — breaks sentences & tables."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


# ---------------------------------------------------------
# 2. FIX 1 & 2: Structure-Aware Recursive Splitting + Overlap
# ---------------------------------------------------------
def recursive_chunking(
    text: str, max_chars: int = 260, overlap_ratio: float = 0.15
) -> list[str]:
    """Splits by sections/paragraphs first, then lines, preserving overlap."""
    sections = [s.strip() for s in text.strip().split("\n\n") if s.strip()]
    chunks: list[str] = []
    overlap_chars = int(max_chars * overlap_ratio)

    for section in sections:
        if len(section) <= max_chars:
            chunks.append(section)
        else:
            # Fallback: split by sentences/lines if a single section is too large
            sentences = re.split(r"(?<=[.!?])\s+|\n", section)
            current = ""
            for s in sentences:
                if len(current) + len(s) + 1 <= max_chars:
                    current = f"{current} {s}".strip()
                else:
                    if current:
                        chunks.append(current)
                    # Carry over tail overlap so boundary context isn't lost
                    tail = current[-overlap_chars:] if overlap_chars > 0 else ""
                    current = f"{tail} {s}".strip()
            if current:
                chunks.append(current)

    return chunks


# ---------------------------------------------------------
# 3. FIX 3: Parent-Child (Small-to-Big) Retrieval
# ---------------------------------------------------------
@dataclass
class ChildChunk:
    child_text: str
    parent_section: str


def build_parent_child_index(text: str) -> list[ChildChunk]:
    """Indexes small child lines for sharp search, linked to full parent sections."""
    parents = [p.strip() for p in re.split(r"\n(?=#+ )", text.strip()) if p.strip()]
    index: list[ChildChunk] = []

    for parent in parents:
        # Split parent into small child lines for precise matching
        children = [line.strip() for line in parent.splitlines() if line.strip()]
        for child in children:
            index.append(ChildChunk(child_text=child, parent_section=parent))

    return index


def search_parent_child(index: list[ChildChunk], query: str) -> str:
    """Matches on the sharp child chunk, returns the full parent context to the LLM."""
    query_terms = set(query.lower().split())
    best_match = max(
        index,
        key=lambda item: len(query_terms & set(item.child_text.lower().split())),
    )
    return best_match.parent_section


if __name__ == "__main__":
    print("=" * 60)
    print("1. NAIVE FIXED-SIZE CHUNKING (BROKEN)")
    print("=" * 60)
    bad_chunks = naive_fixed_chunking(SAMPLE_DOC, chunk_size=160)
    for i, c in enumerate(bad_chunks[:3], 1):
        print(f"\n--- Chunk {i} (Notice mid-sentence / table header breaks) ---")
        print(c)

    print("\n" + "=" * 60)
    print("2. STRUCTURE-AWARE RECURSIVE CHUNKING + OVERLAP (CLEAN)")
    print("=" * 60)
    good_chunks = recursive_chunking(SAMPLE_DOC, max_chars=260, overlap_ratio=0.15)
    for i, c in enumerate(good_chunks, 1):
        print(f"\n--- Chunk {i} ---")
        print(c)

    print("\n" + "=" * 60)
    print("3. PARENT-CHILD RETRIEVAL (SMALL EMBED -> FULL CONTEXT)")
    print("=" * 60)
    query = "Enterprise uptime SLA response time"
    pc_index = build_parent_child_index(SAMPLE_DOC)
    retrieved_context = search_parent_child(pc_index, query)
    print(f"Query: {query}\n")
    print("Full Parent Context Sent to LLM:\n")
    print(retrieved_context)
