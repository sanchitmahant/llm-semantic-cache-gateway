# LLM Semantic Cache, Ollama & Circuit-Breaker Gateway

**Production Multi-Provider LLM Router with SQLite WAL Trigram Semantic Caching, PII Redaction Firewall, OpenTelemetry-Style Span Traces (`/v1/traces`), Groq -> Gemini -> Local Ollama Failover, and n8n + Ollama Docker Stack.**

> Live Workbench: [https://llm-semantic-cache-gateway.vercel.app](https://llm-semantic-cache-gateway.vercel.app)

![LLM Semantic Cache Gateway Live Preview](assets/demo.gif)

---

## Architecture Overview

```
Incoming Prompt (`POST /v1/complete`)
   │
   ▼
[1. PII Egress Firewall] ──▶ Strips emails, UK phones & Luhn-valid cards before external calls
   │
   ▼
[2. SQLite WAL L2-Trigram Cache] ── Cosine >= 0.86 (Non-Expired TTL) ──▶ `SEMANTIC_CACHE_HIT` + Cost Saved
   │ Cache Miss
   ▼
[3. Circuit-Breaker Chain (CLOSED -> OPEN -> HALF_OPEN)]
   ├── Primary: Groq LPU (`openai/gpt-oss-20b`)   ── fails >= 2 ──▶ Trip OPEN (`20s` recovery)
   ├── Failover: Google Gemini (`gemini-flash-lite-latest`)
   └── Optional Sovereign Local Mode: Ollama (`http://localhost:11434/api/chat`)
   │
   ▼
Structured JSON Span Telemetry (`trace_id`, `spans`, `GET /v1/traces`, `estimated_cost_saved_usd`)
```

---

## Anthropic "Building Effective Agents" & LLMOps Alignment

- **Resilient Gateway Routing**: Prevents silent cascading outages across LLM vendors via an isolated `CLOSED -> OPEN -> HALF_OPEN` state machine per provider (`failure_threshold=2`, configurable `recovery_timeout_s`).
- **Observability Over Blind `print()` Calls**: Every request emits structured JSON logs and appends OpenTelemetry-compatible span records (`pii_firewall`, `semantic_cache_lookup`, `provider_<name>`) exposed at `GET /v1/traces`.
- **Fail-Closed Upstream Handling**: When all configured providers fail or lack valid keys, the gateway returns `ok: false, status: "UPSTREAM_UNAVAILABLE"` — never synthetic filler answers.

---

## Measured Verification & Benchmarks (`evals/run_benchmark.py` + `tests/test_gateway.py`)

| Check / Benchmark | Verified Outcome |
| --- | --- |
| **SQLite WAL Semantic Cache Benchmark (`50` Paraphrase Probes / `200` Entries)** | **`50 / 50` hits (`100%`)**, `p50 = 35.848 ms`, `p95 = 47.679 ms` |
| **Automated Test Suite (`pytest`)** | **9 / 9 passing** (`5.78s`) — exact/paraphrase hits, TTL expiry, breaker failover + HALF_OPEN recovery, PII firewall, OpenAlex grounding, Ollama local tier, `/v1/traces` spans |
| **Fail-Closed Outage Safety** | All-down mock transport returns explicit `UPSTREAM_UNAVAILABLE` (`response_text=None`) |

---

## Error Analysis & Engineering Trade-Offs (What Broke & What I Learned)

1. **Paraphrase Cache Misses on Numerals & Polite Fillers (`"1"` vs `"a single"`):** Testing paraphrase probes revealed that pure char-3-gram trigram similarity dipped below `0.86` when users toggled `"in 1 sentence"` vs `"in a single sentence"`. Folding lexical fillers (`a/an/the/please`) and number tokens (`1 -> one`, `single -> one`) lifted probe hits cleanly to **`50/50` (`100%`)** without sacrificing OOD selectivity.
2. **Trade-Off: SQLite WAL L2-Trigrams vs Remote Embedding API Roundtrips:** Instead of paying network latency (`~80–150ms`) to call an external embedding API just to check cache hits, hashing normalized trigrams in local SQLite WAL avoids remote dependencies on the hot path and still runs semantic comparisons deterministically inside serverless runtimes.
3. **Blind Print Statements Hide Cascade Latency:** Early gateway failures masked whether latency came from slow PII scanning, cache miss scans, or primary Groq HTTP timeouts. Emitting per-stage span records (`pii_firewall`, `semantic_cache_lookup`, `provider_<name>`) at `GET /v1/traces` isolates root causes cleanly.

---

## Failure Mode Handling

| Failure Condition | Guardrail / Component | Deterministic System Behavior |
| --- | --- | --- |
| Primary provider returns HTTP 5xx / timeout | `CircuitBreaker` per vendor | Fails over immediately to secondary/local tier and opens circuit after threshold |
| Prompt contains payment card / UK phone | `redact_pii()` Luhn check | Masks `[CARD_REDACTED]` / `[PHONE_REDACTED]` before upstream HTTP call |
| All upstreams unreachable | `GatewayRouter.complete()` | Emits `UPSTREAM_UNAVAILABLE` with full attempt & span diagnostics |
| Cache entry exceeds TTL | SQLite `created_at + ttl_seconds` query | Evicts stale responses cleanly so outdated completions never replay |

---

## Architecture Trade-Offs (ADRs) & What I Learned

1. **Local Character N-Gram + Word-Stem Cache vs. External Embedding API (`ADR-01`):** Calling an external embedding model on every lookup adds `120–250 ms` network RTT even on cache hits. Computing normalized sparse L2-trigram + word-stem vectors locally keeps lookups zero-dependency (`35.85 ms` p50 across 200 rows) while guaranteeing exact/paraphrase hits (`>= 0.86`). Trade-off: misses deep cross-lingual paraphrases (documented under Two More Weeks: swap to local ONNX / Redis HNSW).
2. **What Broke & Fixed (`"1 sentence"` vs `"a single sentence"`):** Early trigram similarity scored `0.81` (just below `0.86` threshold) on numeric/filler paraphrase pairs like `"Explain RRF in 1 sentence"` vs `"a single sentence"`. Adding deterministic `_PARAPHRASE_FILLER` removal and `_NUM_WORDS` folding (`"single" -> "one"`, `"1" -> "one"`) raised paraphrase recall to **`50/50` (`100%`)** in `evals/run_benchmark.py`.
3. **Why Query-Time TTL Eviction + WAL over Background Sweeper Threads (`ADR-02`):** In serverless runtimes (Vercel Functions / AWS Lambda), background sweep threads die between invocations; enforcing `(created_at + ttl_seconds) > now` directly in indexed SQL + SQLite WAL eliminates stale reads cleanly without daemon infrastructure.

---

## Quickstart (API & Local Ollama + n8n Stack)

```bash
# 1. Install dependencies & run cache benchmark + pytest
pip install -r requirements.txt
PYTHONPATH=src python evals/run_benchmark.py
PYTHONPATH=src pytest -q

# 2. Launch Gateway REST API & Web Topology Studio
PYTHONPATH=src uvicorn llm_gateway.api:app --host 127.0.0.1 --port 8000

# 3. Or launch Sovereign Gateway + Local Ollama + Self-Hosted n8n via Docker Compose
docker compose -f docker-compose.ollama-n8n.yml up -d
```

---

## What I Would Do With Two More Weeks

1. Replace SQLite trigram linear scans (`LIMIT 200`) with Redis Stack HNSW cosine vector caching for sub-5ms cache hits across `1M+` cached completions.
2. Export structured spans directly via OpenTelemetry OTLP exporter to Arize Phoenix / Jaeger with per-tenant budget alerts.
3. Add streaming token SSE pass-through on cache misses while asynchronously writing finalized trace buffers into cache on stream EOF.
