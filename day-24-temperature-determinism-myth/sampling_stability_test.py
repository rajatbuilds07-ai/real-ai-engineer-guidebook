# Run from repo root: python day-24-temperature-determinism-myth/sampling_stability_test.py
"""Day 24 — Temperature, Top-P, Seed & The Determinism Myth in Production.

Zero external dependencies (Python standard library only).
Shows why temperature=0 reduces sampling randomness but still drifts across runs,
and how pinned snapshots + strict schema validation + canonicalization make outputs stable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re


ALLOWED_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


@dataclass(frozen=True)
class TicketResult:
    severity: str
    category: str
    requires_human: bool


def simulated_cloud_llm_temp0(run_id: int) -> str:
    # Simulates subtle formatting/MoE/floating-point batching drift even at temperature=0
    variants = [
        '{"severity": "high ", "category": "Billing / Refund", "requires_human": "true"}',
        '```json\n{"severity": "High", "category": "billing-refund", "requires_human": true}\n```',
        '{"severity": "HIGH", "category": "Billing_Refund", "requires_human": true}',
    ]
    return variants[run_id % len(variants)]


def canonicalize_response(raw_text: str, model_snapshot: str = "gpt-4o-2024-08-06") -> TicketResult:
    assert not model_snapshot.endswith("-latest"), "Never rely on floating -latest tags in prod!"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    data = json.loads(cleaned)

    severity = str(data["severity"]).strip().upper()
    if severity not in ALLOWED_SEVERITIES:
        raise ValueError(f"Invalid severity: {severity}")

    category = re.sub(r"[^a-z0-9]+", "_", str(data["category"]).strip().lower()).strip("_")
    req_raw = data["requires_human"]
    requires_human = req_raw if isinstance(req_raw, bool) else str(req_raw).strip().lower() == "true"

    return TicketResult(severity=severity, category=category, requires_human=requires_human)


def main() -> None:
    raw_outputs = [simulated_cloud_llm_temp0(i) for i in range(3)]
    canonical_outputs = [canonicalize_response(raw) for raw in raw_outputs]

    print("=" * 72)
    print("DAY 24 — TEMPERATURE=0 DRIFT VS CANONICAL PRODUCTION CONTRACT")
    print("=" * 72)
    print(f"Raw string unique variants at temp=0 : {len(set(raw_outputs))} / 3 (EXACT STRING MATCH FAILS)")
    print(f"Canonical contract unique outputs  : {len(set(canonical_outputs))} / 3 -> {canonical_outputs[0]}")

    assert len(set(raw_outputs)) == 3 and len(set(canonical_outputs)) == 1
    print("\nVERDICT: 200 OK — Temperature=0 lowers randomness but never guarantees bit-exact strings; pin + validate + canonicalize.")


if __name__ == "__main__":
    main()
