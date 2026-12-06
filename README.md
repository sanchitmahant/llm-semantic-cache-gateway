# LLM Semantic Cache & Circuit-Breaker Gateway

<p align="center"><a href="https://llm-semantic-cache-gateway.vercel.app/"><img src="https://img.shields.io/badge/RUN_LIVE_DEMO-llm--semantic--cache--gateway.vercel.app-06b6d4?style=for-the-badge" alt="Live Demo"/></a></p>

> Secondary Unified Workbench Studio: [sanchitkaushal.com/apps/llm-gateway-studio/](https://sanchitkaushal.com/apps/llm-gateway-studio/)

<p align="center"><img src="./assets/demo.gif" alt="llm-semantic-cache-gateway interactive walkthrough" width="100%"/></p>


Production FastAPI + FastMCP gateway providing **L2-normalized char-trigram SQLite WAL semantic caching**, **PII firewall redaction**, **multi-provider circuit-breaker failover (`CLOSED` &rarr; `OPEN` &rarr; `HALF_OPEN`)** across Groq and Gemini, and live unauthenticated **OpenAlex** academic grounding.

## Architecture

```mermaid
flowchart LR
    Q[Prompt Input] --> P[PII Firewall<br/>Email / UK Mobile / Luhn Card]
    P --> C{SQLite WAL<br/>Semantic Cache<br/>cos >= 0.86}
    C -- Hit --> HIT[SEMANTIC_CACHE_HIT<br/>Zero Upstream Call]
    C -- Miss / Expired --> B1{Groq Circuit<br/>Breaker}
    B1 -- CLOSED / HALF_OPEN --> G[Groq LPU<br/>openai/gpt-oss-20b]
    G -- HTTP 200 --> S[Store Vector + Cost<br/>& Usage in SQLite]
    B1 -- OPEN / Failed --> B2{Gemini Circuit<br/>Breaker}
    B2 -- HTTP 200 --> S
    B2 -- Failed / No Keys --> FC[UPSTREAM_UNAVAILABLE<br/>Fail-Closed Error]
```

## Measured Results

| Check / Benchmark | Result | Notes |
| :--- | :--- | :--- |
| Offline Suite (`pytest -v`) | **`8/8` passed (`1.42s`)** | Semantic cache reuse, TTL expiry, `CLOSED`/`OPEN`/`HALF_OPEN` transitions, local **Ollama** routing & clean cloud fallback, Luhn PII, OpenAlex parser, FastAPI |
| Self-Hosted Stack (`docker-compose.ollama-n8n.yml`) | **Ollama + n8n + Gateway** | Spin up local Llama/Qwen weights paired with n8n automation workflows behind this gateway |
| Paraphrase Cache Benchmark (`50` probes across `200` cached rows) | **`50/50` hits (`16.373 ms` p50, `20.56 ms` p95)** | SQLite WAL vector lookup (`evals/run_benchmark.py`) |

## How This System Handles Failures

| Failure Condition | Guardrail Response |
| :--- | :--- |
| Primary provider HTTP 429/5xx streak (`>= threshold`) | Circuit breaker flips to `OPEN`, skips failing primary (`SKIPPED_CIRCUIT_OPEN`), and fails over to secondary provider (`LIVE_FAILOVER_200`). |
| Both providers offline / keys unset | Fails closed returning `ok=false`, `status="UPSTREAM_UNAVAILABLE"`, `response_text=null` instead of fabricating prose. |
| Prompt contains payment card or email | Luhn check + email/UK-mobile regex redacts sensitive substrings (`[CARD_REDACTED]`, `[EMAIL_REDACTED]`) before upstream logging/caching. |
| Stale cache entry past TTL | Filtered out at SQLite query time (`created_at + ttl_seconds > now`), triggering fresh upstream inference. |

## Quick Start

```bash
pip install -e ".[dev]"
export GROQ_API_KEY="your_free_groq_key"       # optional: free tier from console.groq.com
export GEMINI_API_KEY="your_free_gemini_key"   # optional: free tier from aistudio.google.com
pytest -v
python evals/run_benchmark.py
uvicorn llm_gateway.api:app --reload --port 8000
```

FastMCP stdio server:
```bash
python -m llm_gateway.mcp_server
```
