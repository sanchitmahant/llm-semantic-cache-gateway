"""Offline test suite for SQLite semantic caching, circuit-breaker failover, and OpenAlex parsing."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from llm_gateway import api as api_mod
from llm_gateway.cache import SemanticCacheStore
from llm_gateway.providers import (
    CircuitBreaker,
    GatewayRouter,
    decode_openalex_inverted_abstract,
    fetch_openalex_works,
    redact_pii,
)


def _mock_transport(groq_status: int = 200, gemini_status: int = 200, groq_text: str = "Groq primary answer", gemini_text: str = "Gemini failover answer") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if "api.groq.com" in request.url.host:
            if groq_status != 200:
                return httpx.Response(groq_status, json={"error": "upstream_down"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": groq_text}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
        if "generativelanguage.googleapis.com" in request.url.host:
            if gemini_status != 200:
                return httpx.Response(gemini_status, json={"error": "gemini_down"})
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": gemini_text}]}}],
                    "usageMetadata": {"promptTokenCount": 18, "candidatesTokenCount": 9, "totalTokenCount": 27},
                },
            )
        if "api.openalex.org" in request.url.host:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W123",
                            "doi": "https://doi.org/10.1145/1571941.1572114",
                            "title": "Reciprocal rank fusion outperforms condorcet and individual rank learning methods",
                            "publication_year": 2009,
                            "cited_by_count": 900,
                            "abstract_inverted_index": {"Reciprocal": [0], "rank": [1], "fusion": [2], "works": [3]},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_semantic_cache_hit_and_paraphrase_reuse(tmp_path: Path) -> None:
    cache = SemanticCacheStore(tmp_path / "cache.db")
    router = GatewayRouter(cache=cache, transport=_mock_transport(), groq_api_key="dummy-groq-key", gemini_api_key="dummy-gem-key")

    first = router.complete("Explain how Reciprocal Rank Fusion merges sparse and dense retrieval.")
    assert first.ok is True
    assert first.status == "LIVE_PRIMARY_200"
    assert first.provider_used == "groq"

    second = router.complete("Explain how Reciprocal Rank Fusion merges sparse & dense retrieval")
    assert second.ok is True
    assert second.status == "SEMANTIC_CACHE_HIT"
    assert second.similarity_score >= 0.86
    assert cache.stats().hits == 1

    router.complete("Explain Reciprocal Rank Fusion in 1 sentence.")
    paraphrase = router.complete("Explain Reciprocal Rank Fusion in a single sentence")
    assert paraphrase.status == "SEMANTIC_CACHE_HIT"
    assert paraphrase.similarity_score >= 0.86

    unrelated = router.complete("What is Cross-Encoder Reranking?")
    assert unrelated.status == "LIVE_PRIMARY_200"


def test_ttl_expiry_causes_cache_miss(tmp_path: Path) -> None:
    cache = SemanticCacheStore(tmp_path / "cache_ttl.db", default_ttl_s=10.0)
    router = GatewayRouter(cache=cache, transport=_mock_transport(), groq_api_key="dummy-groq-key", gemini_api_key="dummy-gem-key")
    t0 = 1_700_000_000.0
    first = router.complete("What is Okapi BM25?", now_wall=t0)
    assert first.status == "LIVE_PRIMARY_200"

    expired = router.complete("What is Okapi BM25?", now_wall=t0 + 25.0)
    assert expired.status == "LIVE_PRIMARY_200"
    assert cache.stats(now=t0 + 25.0).misses == 2


def test_circuit_breaker_failover_and_half_open_recovery(tmp_path: Path) -> None:
    cache = SemanticCacheStore(tmp_path / "failover.db")
    router = GatewayRouter(
        cache=cache,
        transport=_mock_transport(groq_status=503, gemini_status=200),
        groq_api_key="dummy-groq-key",
        gemini_api_key="dummy-gem-key",
        failure_threshold=2,
        recovery_timeout_s=30.0,
    )
    res1 = router.complete("Prompt 1 failing primary", now_monotonic=10.0)
    res2 = router.complete("Prompt 2 failing primary", now_monotonic=11.0)
    assert res1.status == "LIVE_FAILOVER_200"
    assert res2.provider_used == "gemini"
    assert router.breakers["groq"].state(now=12.0) == "OPEN"

    # Third call must skip OPEN primary immediately without invoking Groq
    res3 = router.complete("Prompt 3 skipped open primary", now_monotonic=13.0)
    assert res3.attempts[0].outcome == "SKIPPED_CIRCUIT_OPEN"
    assert router.breakers["groq"].state(now=45.0) == "HALF_OPEN"


def test_fail_closed_when_all_providers_unavailable(tmp_path: Path) -> None:
    cache = SemanticCacheStore(tmp_path / "down.db")
    router = GatewayRouter(cache=cache, transport=_mock_transport(groq_status=500, gemini_status=503), groq_api_key="dummy-groq-key", gemini_api_key="dummy-gem-key")
    res = router.complete("No fake prose please")
    assert res.ok is False
    assert res.status == "UPSTREAM_UNAVAILABLE"
    assert res.response_text is None


def test_pii_redaction_strips_email_and_luhn_card(tmp_path: Path) -> None:
    clean, types = redact_pii("Reach candidate@example.com or bill 4111-1111-1111-1111 (ref 1234-5678-9012-3456)")
    assert "[EMAIL_REDACTED]" in clean
    assert "[CARD_REDACTED]" in clean
    assert "1234-5678-9012-3456" in clean
    assert set(types) == {"email", "payment_card"}


def test_openalex_inverted_abstract_and_live_parser() -> None:
    assert decode_openalex_inverted_abstract({"Hello": [0], "AI": [1]}) == "Hello AI"
    works = fetch_openalex_works("Reciprocal Rank Fusion", limit=1, transport=_mock_transport())
    assert len(works) == 1
    assert works[0]["doi"] == "https://doi.org/10.1145/1571941.1572114"
    assert works[0]["abstract_snippet"] == "Reciprocal rank fusion works"


def test_fastapi_routes_roundtrip(tmp_path: Path, monkeypatch) -> None:
    test_router = GatewayRouter(
        cache=SemanticCacheStore(tmp_path / "api.db"),
        transport=_mock_transport(),
        groq_api_key="dummy-groq-key",
        gemini_api_key="dummy-gem-key",
    )
    monkeypatch.setattr(api_mod, "router", test_router)
    client = TestClient(api_mod.app)

    assert client.get("/").status_code == 200
    health_prov = client.get("/health").json()["providers_configured"]
    assert health_prov["groq"] is True and health_prov["gemini"] is True

    c1 = client.post("/v1/complete", json={"prompt": "Summarize circuit breaker states."}).json()
    assert c1["status"] == "LIVE_PRIMARY_200"
    c2 = client.post("/v1/complete", json={"prompt": "Summarize circuit breaker states."}).json()
    assert c2["status"] == "SEMANTIC_CACHE_HIT"
    assert client.post("/v1/cache/reset").json()["stats"]["entries"] == 0


def test_local_ollama_routing_and_clean_cloud_fallback(tmp_path: Path) -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if "localhost:11434" in str(request.url):
            return httpx.Response(
                200,
                json={"message": {"content": "Local Ollama answer"}, "prompt_eval_count": 12, "eval_count": 8},
            )
        return httpx.Response(500)

    cache = SemanticCacheStore(tmp_path / "ollama.db")
    router = GatewayRouter(cache=cache, transport=httpx.MockTransport(ollama_handler), groq_api_key="", gemini_api_key="")
    res = router.complete("Explain local Ollama inference", prefer_local_ollama=True)
    assert res.ok is True
    assert res.provider_used == "ollama"
    assert res.response_text == "Local Ollama answer"


def test_structured_trace_spans_and_traces_endpoint(tmp_path: Path, monkeypatch) -> None:
    test_router = GatewayRouter(
        cache=SemanticCacheStore(tmp_path / "trace_api.db"),
        transport=_mock_transport(),
        groq_api_key="dummy-groq-key",
        gemini_api_key="dummy-gem-key",
    )
    monkeypatch.setattr(api_mod, "router", test_router)
    client = TestClient(api_mod.app)

    c1 = client.post("/v1/complete", json={"prompt": "Explain semantic cache trace spans for production observability"}).json()
    assert c1["trace_id"].startswith("gw_")
    assert any(s["span"] == "provider_groq" for s in c1["spans"])

    c2 = client.post("/v1/complete", json={"prompt": "Explain semantic cache trace spans for production observability"}).json()
    assert c2["status"] == "SEMANTIC_CACHE_HIT"
    assert c2["estimated_cost_saved_usd"] > 0

    trace_resp = client.get("/v1/traces")
    assert trace_resp.status_code == 200
    body = trace_resp.json()
    assert body["ok"] is True
    assert body["count"] >= 2
    assert body["traces"][0]["trace_id"] == c2["trace_id"]
