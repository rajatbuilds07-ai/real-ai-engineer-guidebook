"""
Day 09: Multi-Tenant RAG Security — Pre-Filtering vs Post-Filtering & JWT Auth Guard
Run from repo root: python day-09-metadata-filtering-security/tenant_filter_demo.py
(Zero external dependencies — standard library only)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    tenant_id: str
    role: str
    title: str
    vec: tuple[float, float, float, float]


CORPUS: list[Chunk] = [
    # Tenant B docs happen to score highest globally on "Q4 unpaid invoices"
    Chunk("B-1", "CUST_B", "finance", "CUST_B_INV_$48K.pdf — Q4 unpaid invoice #4801", (0.99, 0.12, 0.05, 0.02)),
    Chunk("B-2", "CUST_B", "finance", "CUST_B_PO_902.pdf — Q4 vendor balance", (0.97, 0.18, 0.08, 0.04)),
    Chunk("B-3", "CUST_B", "finance", "CUST_B_TAX_77.pdf — Q4 unpaid ledger", (0.96, 0.21, 0.09, 0.05)),
    Chunk("B-4", "CUST_B", "legal", "CUST_B_NDA_Q4.pdf — restricted counsel memo", (0.95, 0.24, 0.10, 0.04)),
    Chunk("B-5", "CUST_B", "finance", "CUST_B_LEDGER_Q4.pdf — audit summary", (0.94, 0.26, 0.11, 0.06)),
    # Tenant A valid docs sit slightly lower globally (#6, #7, #8)
    Chunk("A-1", "CUST_A", "finance", "CUST_A_INV_104.pdf — Q4 unpaid invoice $12.4K", (0.89, 0.35, 0.22, 0.12)),
    Chunk("A-2", "CUST_A", "finance", "CUST_A_INV_109.pdf — Q4 pending billing", (0.86, 0.40, 0.25, 0.14)),
    Chunk("A-3", "CUST_A", "hr", "CUST_A_PAYROLL_Q4.pdf — restricted HR salaries", (0.85, 0.41, 0.26, 0.15)),
]


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


# --- ANTI-PATTERN 1 & 2: POST-FILTERING IN PYTHON ---
def naive_post_filter_search(
    corpus: list[Chunk], query_vec: tuple[float, ...], user_tenant: str, top_k: int = 5, apply_python_if: bool = True
) -> list[tuple[Chunk, float]]:
    """Fetch global top-k FIRST across all tenants, then filter in Python."""
    scored = sorted(((c, cosine(query_vec, c.vec)) for c in corpus), key=lambda x: x[1], reverse=True)
    global_top_k = scored[:top_k]
    if not apply_python_if:
        return global_top_k  # Bug B: missed filter check -> cross-tenant leak!
    return [(c, s) for c, s in global_top_k if c.tenant_id == user_tenant]


# --- PRODUCTION FIX 1 & 2: SERVER-VERIFIED JWT + ISOLATED PRE-FILTERING ---
SERVER_JWT_SECRET = b"prod-signing-secret-do-not-expose"


def issue_demo_jwt(tenant_id: str, role: str) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"tenant_id": tenant_id, "role": role}).encode()).decode().rstrip("=")
    sig = hmac.new(SERVER_JWT_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_jwt_server_side(token: str) -> dict[str, str]:
    payload_b64, sig = token.split(".", 1)
    expected = hmac.new(SERVER_JWT_SECRET, payload_b64.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise PermissionError("Invalid JWT signature")
    pad = "=" * (-len(payload_b64) % 4)
    return json.loads(base64.urlsafe_b64decode(payload_b64 + pad).decode())


class PartitionedVectorStore:
    """Stores each sensitive tenant in an isolated namespace/collection and pre-filters before scan."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.collections: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self.collections.setdefault(f"ns_{chunk.tenant_id.lower()}", []).append(chunk)

    def prefiltered_search(
        self, query_vec: tuple[float, ...], tenant_id: str, role: str, top_k: int = 5
    ) -> tuple[list[tuple[Chunk, float]], int]:
        ns = f"ns_{tenant_id.lower()}"
        partition = self.collections.get(ns, [])
        # Pre-filter BEFORE vector similarity scoring (metadata + RBAC predicate)
        eligible = [c for c in partition if c.tenant_id == tenant_id and c.role == role]
        scored = sorted(((c, cosine(query_vec, c.vec)) for c in eligible), key=lambda x: x[1], reverse=True)
        return scored[:top_k], len(eligible)


if __name__ == "__main__":
    query_vec = (1.0, 0.0, 0.0, 0.0)  # "Q4 unpaid invoices?"

    print("=" * 68)
    print("DAY 09 DEMO: Multi-Tenant RAG Pre-Filtering vs Post-Filtering")
    print("=" * 68)

    # 1. Naive Post-Filtering -> Empty Result Bug
    post_hits = naive_post_filter_search(CORPUS, query_vec, user_tenant="CUST_A", top_k=5, apply_python_if=True)
    print(f"\n1. NAIVE POST-FILTER (top_k=5 first -> Python if tenant_id == 'CUST_A'):")
    print(f"   Returned to CUST_A: {len(post_hits)} docs -> EMPTY RESULT BUG! (All 5 global hits belonged to CUST_B)")

    # 2. Naive Post-Filtering with Missed Filter Check -> Direct Data Leak
    leaked_hits = naive_post_filter_search(CORPUS, query_vec, user_tenant="CUST_A", top_k=5, apply_python_if=False)
    print(f"\n2. MISSED FILTER CHECK (direct data leak to CUST_A):")
    print(f"   LEAKED #1: [{leaked_hits[0][0].tenant_id}] {leaked_hits[0][0].title} -> CRITICAL BREACH!")

    # 3. Production Fix: Server-Side JWT Claim + Isolated Namespace + DB Pre-Filtering
    auth_token = issue_demo_jwt(tenant_id="CUST_A", role="finance")
    spoofed_client_body = {"query": "Q4 unpaid invoices?", "tenant_id": "CUST_B"}

    claims = verify_jwt_server_side(auth_token)
    trusted_tenant = claims["tenant_id"]
    trusted_role = claims["role"]

    store = PartitionedVectorStore(CORPUS)
    safe_hits, scanned = store.prefiltered_search(query_vec, tenant_id=trusted_tenant, role=trusted_role, top_k=5)

    print(f"\n3. PRODUCTION PRE-FILTER + NAMESPACE ISOLATION + JWT GUARD:")
    print(f"   Spoofed client payload tenant_id={spoofed_client_body['tenant_id']!r} -> IGNORED!")
    print(f"   Verified server JWT claim -> tenant={trusted_tenant!r}, role={trusted_role!r}")
    print(f"   Namespace 'ns_cust_a' pre-filtered scan count = {scanned} (0 CUST_B vectors touched)")
    for rank, (chunk, score) in enumerate(safe_hits, 1):
        print(f"   #{rank} [{chunk.tenant_id} | {chunk.role}] {chunk.title} (cos={score:.3f})")
    assert all(c.tenant_id == "CUST_A" and c.role == "finance" for c, _ in safe_hits)
    print("   STATUS: 200 OK -> Strict tenant + RBAC isolation verified!")
