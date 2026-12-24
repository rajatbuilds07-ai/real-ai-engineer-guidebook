# Run from repo root: python day-22-kv-cache-explained/kv_cache_memory_calc.py
"""Day 22 — Attention & KV-Cache Explained: Why Long Context Explodes VRAM & Cost.

Zero external dependencies (Python standard library only).
Computes exact KV-Cache VRAM usage using:
  kv_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_value
and compares O(N^2) uncached attention work vs O(1)-step cached decode.
"""

from __future__ import annotations


def kv_cache_gb(
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    bytes_per_value: int = 2,
) -> float:
    total_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch_size * bytes_per_value
    return total_bytes / (1024**3)


def main() -> None:
    # Representative 70B GQA-8 model: 80 layers, 8 KV heads, head_dim=128, FP16 (2 bytes)
    params = dict(layers=80, kv_heads=8, head_dim=128, bytes_per_value=2)

    short_ctx_1 = kv_cache_gb(**params, seq_len=4_096, batch_size=1)
    long_ctx_1 = kv_cache_gb(**params, seq_len=100_000, batch_size=1)
    long_ctx_16 = kv_cache_gb(**params, seq_len=100_000, batch_size=16)

    # Attention comparisons for generating 500 tokens after a 4K prompt:
    uncached_ops = sum(4096 + i for i in range(500))
    cached_ops = 500  # Each step computes 1 Q and attends over cached K/V

    print("=" * 72)
    print("DAY 22 — KV-CACHE VRAM & COMPUTE CALCULATOR (70B GQA-8 FP16)")
    print("=" * 72)
    print(f"Batch=1,   4K ctx   -> {short_ctx_1:.2f} GB KV-Cache")
    print(f"Batch=1,  100K ctx  -> {long_ctx_1:.2f} GB KV-Cache (excluding weights & activations)")
    print(f"Batch=16, 100K ctx  -> {long_ctx_16:.2f} GB KV-Cache (exceeds multi-GPU HBM quickly!)")
    print(f"Key/Val projection steps (500 tokens): uncached={uncached_ops:,} vs cached={cached_ops:,}")

    assert long_ctx_16 > 400.0
    print("\nVERDICT: 200 OK — KV-Cache saves O(N^2) recomputation, but seq_len * batch explodes GPU VRAM linearly.")


if __name__ == "__main__":
    main()
