# Run from repo root: python day-21-prefill-vs-decode/latency_profiler_sim.py
"""Day 21 — How LLMs Generate Text: Prefill vs Decode & Memory Bandwidth.

Zero external dependencies (Python standard library only).
Models why 10,000 input tokens prefill in ~400ms (compute-bound parallel pass)
while generating 500 output tokens takes ~8s (memory-bandwidth-bound decode loop).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUProfile:
    name: str
    tflops_fp16: float
    mem_bw_gb_s: float
    model_weights_gb: float
    layers: int
    kv_bytes_per_token: int


H100_NODE = GPUProfile(
    name="H100 Tensor-Core FP8 Serving Node (70B)",
    tflops_fp16=1979.0,
    mem_bw_gb_s=3900.0,
    model_weights_gb=70.0,
    layers=80,
    kv_bytes_per_token=327_680,  # ~320 KB/token across layers
)


def estimate_phases(
    gpu: GPUProfile,
    prompt_tokens: int,
    output_tokens: int,
    active_params_b: float = 70.0,
) -> dict[str, float]:
    # Prefill: ~2 * params * prompt_tokens FLOPs processed in parallel (compute-bound)
    prefill_flops = 2.0 * (active_params_b * 1e9) * prompt_tokens
    prefill_sec = prefill_flops / (gpu.tflops_fp16 * 1e12 * 0.65)  # ~65% compute utilization

    # Decode: sequential; each generated token reads weights + active KV from HBM (bandwidth-bound)
    avg_ctx = prompt_tokens + (output_tokens / 2.0)
    kv_gb = (avg_ctx * gpu.kv_bytes_per_token) / 1e9
    bytes_per_token_gb = gpu.model_weights_gb + kv_gb
    sec_per_token = bytes_per_token_gb / (gpu.mem_bw_gb_s * 0.85)
    decode_sec = sec_per_token * output_tokens
    tok_per_sec = output_tokens / decode_sec

    return {
        "ttft_ms": prefill_sec * 1000.0,
        "decode_ms": decode_sec * 1000.0,
        "total_ms": (prefill_sec + decode_sec) * 1000.0,
        "tok_per_s": tok_per_sec,
    }


def main() -> None:
    verbose = estimate_phases(H100_NODE, prompt_tokens=10_000, output_tokens=500)
    tight = estimate_phases(H100_NODE, prompt_tokens=10_000, output_tokens=120)

    print("=" * 72)
    print("DAY 21 — PREFILL VS DECODE LATENCY PROFILER")
    print("=" * 72)
    print(
        f"10K Input / 500 Output : TTFT={verbose['ttft_ms']:.0f}ms | "
        f"Decode={verbose['decode_ms']:.0f}ms | Throughput={verbose['tok_per_s']:.1f} tok/s"
    )
    print(
        f"10K Input / 120 Output : TTFT={tight['ttft_ms']:.0f}ms | "
        f"Decode={tight['decode_ms']:.0f}ms | Speedup={verbose['total_ms'] / tight['total_ms']:.2f}x faster"
    )

    assert verbose["decode_ms"] > verbose["ttft_ms"] * 10
    assert tight["total_ms"] < verbose["total_ms"]
    print("\nVERDICT: 200 OK — Prefill scales with parallel compute; decode is memory-bandwidth bound per output token.")


if __name__ == "__main__":
    main()
