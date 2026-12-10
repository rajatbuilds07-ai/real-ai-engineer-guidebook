import json
from typing import Literal
from pydantic import BaseModel, Field, ValidationError


class ReviewResult(BaseModel):
    status: Literal["approved", "rejected"]
    score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=3, max_length=160)


def extract_json_payload(raw_text: str) -> dict:
    """Strips optional markdown code fences before parsing JSON."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def run_with_retry(llm_responses: list[str], max_retries: int = 2) -> ReviewResult:
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 2):
        raw_output = llm_responses[min(attempt - 1, len(llm_responses) - 1)]
        try:
            payload = extract_json_payload(raw_output)
            return ReviewResult.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            print(f"[Attempt {attempt}] Validation failed: {exc}")

    raise RuntimeError(f"Failed after {max_retries + 1} attempts: {last_error}")


if __name__ == "__main__":
    # Simulated model outputs:
    # 1) Bad schema/type ("score": "high" instead of float, invalid status)
    # 2) Clean structured JSON matching ReviewResult
    simulated_outputs = [
        '```json\n{"status": "maybe", "score": "high", "reason": "ok"}\n```',
        '{"status": "approved", "score": 0.94, "reason": "Meets all acceptance criteria"}',
    ]

    result = run_with_retry(simulated_outputs, max_retries=2)
    print("\nValidated Output:")
    print(result.model_dump_json(indent=2))
