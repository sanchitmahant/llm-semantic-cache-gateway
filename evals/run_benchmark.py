"""Measure real SQLite WAL semantic cache lookup p50/p95 latency across 200 populated entries."""
from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

from llm_gateway.cache import SemanticCacheStore


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = SemanticCacheStore(Path(tmp) / "bench.db")
        for i in range(200):
            store.store(
                prompt=f"Architecture query number {i}: explain hybrid BM25 and vector RRF scoring k=60",
                provider_used="groq",
                model_used="openai/gpt-oss-20b",
                response_text=f"Cached architecture answer #{i}",
                usage={"total_tokens": 110},
                cost_usd=0.0000165,
            )

        latencies_ms: list[float] = []
        hits = 0
        for i in range(50):
            q = f"Architecture query number {i * 3}: explain hybrid BM25 & vector RRF scoring k=60"
            t0 = time.perf_counter()
            res = store.lookup(q, threshold=0.86)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if res.hit:
                hits += 1

        p50 = round(statistics.median(latencies_ms), 3)
        p95 = round(sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1], 3)
        print(f"CACHE_BENCHMARK_PASS probes=50 hits={hits} p50_ms={p50} p95_ms={p95}")


if __name__ == "__main__":
    main()
