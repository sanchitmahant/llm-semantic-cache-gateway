"""Multi-provider circuit breaker, PII redaction firewall, OpenAlex grounding, and router."""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections import deque
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from .cache import SemanticCacheStore

logger = logging.getLogger("llm_gateway")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_UK_PHONE_RE = re.compile(r"\b(?:\+44\s?7\d{3}|\(?07\d{3}\)?)\s?\d{3}\s?\d{3}\b")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact emails, UK mobile numbers, and Luhn-valid card numbers before upstream calls."""
    redacted: list[str] = []

    def _card_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if _luhn_valid(digits):
            if "payment_card" not in redacted:
                redacted.append("payment_card")
            return "[CARD_REDACTED]"
        return match.group(0)

    out = _CARD_RE.sub(_card_sub, text)
    if _EMAIL_RE.search(out):
        redacted.append("email")
        out = _EMAIL_RE.sub("[EMAIL_REDACTED]", out)
    if _UK_PHONE_RE.search(out):
        redacted.append("uk_phone")
        out = _UK_PHONE_RE.sub("[PHONE_REDACTED]", out)
    return out, redacted


class ProviderAttempt(BaseModel):
    provider: str
    model: str
    outcome: str
    http_status: int | None = None
    latency_ms: float = 0.0
    error: str | None = None


class GatewayResponse(BaseModel):
    ok: bool
    status: Literal[
        "SEMANTIC_CACHE_HIT",
        "LIVE_PRIMARY_200",
        "LIVE_FAILOVER_200",
        "UPSTREAM_UNAVAILABLE",
    ]
    trace_id: str = ""
    provider_used: str | None = None
    model_used: str | None = None
    similarity_score: float = 0.0
    estimated_cost_saved_usd: float = 0.0
    pii_redacted: list[str] = Field(default_factory=list)
    response_text: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    attempts: list[ProviderAttempt] = Field(default_factory=list)
    spans: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0


class CircuitBreaker:
    """Thread-safe/process-local CLOSED -> OPEN -> HALF_OPEN state machine."""

    def __init__(self, failure_threshold: int = 2, recovery_timeout_s: float = 20.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_s = float(recovery_timeout_s)
        self.failures: int = 0
        self.opened_at: float | None = None

    def state(self, now: float | None = None) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        ts = float(now if now is not None else time.monotonic())
        if self.opened_at is None:
            return "CLOSED"
        if (ts - self.opened_at) >= self.recovery_timeout_s:
            return "HALF_OPEN"
        return "OPEN"

    def allow_request(self, now: float | None = None) -> bool:
        return self.state(now) != "OPEN"

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self, now: float | None = None) -> None:
        ts = float(now if now is not None else time.monotonic())
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = ts


def decode_openalex_inverted_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct readable abstract text from OpenAlex inverted-index JSON."""
    if not inverted_index:
        return ""
    max_pos = max((max(positions) for positions in inverted_index.values() if positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = token
    return " ".join(w for w in words if w).strip()


def fetch_openalex_works(
    topic: str,
    limit: int = 3,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query free api.openalex.org works endpoint for live peer-reviewed abstracts + DOIs."""
    url = "https://api.openalex.org/works"
    params = {"search": topic, "per-page": str(max(1, min(5, limit))), "mailto": "sanchitmahant@gmail.com"}
    with httpx.Client(timeout=8.0, transport=transport) as client:
        resp = client.get(url, params=params, headers={"User-Agent": "LlmSemanticCacheGateway/1.0"})
        resp.raise_for_status()
        payload = resp.json()
    results = []
    for work in payload.get("results", []):
        abstract = decode_openalex_inverted_abstract(work.get("abstract_inverted_index"))
        results.append(
            {
                "id": work.get("id"),
                "doi": work.get("doi"),
                "title": work.get("title"),
                "publication_year": work.get("publication_year"),
                "cited_by_count": work.get("cited_by_count", 0),
                "abstract_snippet": abstract[:420] if abstract else "",
            }
        )
    return results


class GatewayRouter:
    """Coordinates PII redaction, SQLite semantic cache, and multi-provider failover."""

    def __init__(
        self,
        cache: SemanticCacheStore | None = None,
        transport: httpx.BaseTransport | None = None,
        groq_api_key: str | None = None,
        gemini_api_key: str | None = None,
        failure_threshold: int = 2,
        recovery_timeout_s: float = 20.0,
    ) -> None:
        self.cache = cache or SemanticCacheStore()
        self.transport = transport
        self.groq_api_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        self.breakers = {
            "groq": CircuitBreaker(failure_threshold=failure_threshold, recovery_timeout_s=recovery_timeout_s),
            "gemini": CircuitBreaker(failure_threshold=failure_threshold, recovery_timeout_s=recovery_timeout_s),
            "ollama": CircuitBreaker(failure_threshold=failure_threshold, recovery_timeout_s=recovery_timeout_s),
        }
        self.recent_traces: deque[dict[str, Any]] = deque(maxlen=25)

    def _record_trace(self, res: GatewayResponse) -> GatewayResponse:
        entry = {
            "trace_id": res.trace_id,
            "ok": res.ok,
            "status": res.status,
            "provider_used": res.provider_used,
            "model_used": res.model_used,
            "latency_ms": res.latency_ms,
            "similarity_score": res.similarity_score,
            "estimated_cost_saved_usd": res.estimated_cost_saved_usd,
            "pii_redacted": res.pii_redacted,
            "spans": res.spans,
        }
        self.recent_traces.appendleft(entry)
        logger.info(json.dumps(entry))
        return res

    def circuit_snapshot(self, now: float | None = None) -> dict[str, Any]:
        return {
            name: {"state": br.state(now), "consecutive_failures": br.failures}
            for name, br in self.breakers.items()
        }

    def _call_groq(self, system_prompt: str, user_prompt: str, model: str = "openai/gpt-oss-20b") -> tuple[str, dict[str, Any], int]:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY_NOT_CONFIGURED")
        with httpx.Client(timeout=8.0, transport=self.transport) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.groq_api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": 220,
                    "reasoning_effort": "low",
                    "temperature": 0.1,
                },
            )
            status = resp.status_code
            if status != 200:
                raise RuntimeError(f"HTTP_{status}")
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise RuntimeError("EMPTY_COMPLETION")
            usage = data.get("usage", {})
            return text, usage, status

    def _call_gemini(self, system_prompt: str, user_prompt: str, model: str = "gemini-flash-lite-latest") -> tuple[str, dict[str, Any], int]:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY_NOT_CONFIGURED")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_api_key}"
        with httpx.Client(timeout=8.0, transport=self.transport) as client:
            resp = client.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"maxOutputTokens": 220, "temperature": 0.1},
                },
            )
            status = resp.status_code
            if status != 200:
                raise RuntimeError(f"HTTP_{status}")
            data = resp.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            if not text:
                raise RuntimeError("EMPTY_COMPLETION")
            um = data.get("usageMetadata", {})
            usage = {
                "prompt_tokens": um.get("promptTokenCount", 0),
                "completion_tokens": um.get("candidatesTokenCount", 0),
                "total_tokens": um.get("totalTokenCount", 0),
            }
            return text, usage, status

    def _call_ollama(self, system_prompt: str, user_prompt: str, model: str | None = None) -> tuple[str, dict[str, Any], int]:
        if not self.ollama_base_url:
            raise RuntimeError("OLLAMA_BASE_URL_NOT_CONFIGURED")
        target_model = model or self.ollama_model or "llama3.2"
        with httpx.Client(timeout=4.0, transport=self.transport) as client:
            resp = client.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": target_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                },
            )
            status = resp.status_code
            if status != 200:
                raise RuntimeError(f"HTTP_{status}")
            data = resp.json()
            text = str((data.get("message") or {}).get("content") or "").strip()
            if not text:
                raise RuntimeError("EMPTY_COMPLETION")
            usage = {
                "prompt_tokens": int(data.get("prompt_eval_count", 0)),
                "completion_tokens": int(data.get("eval_count", 0)),
                "total_tokens": int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0)),
            }
            return text, usage, status

    def complete(
        self,
        prompt: str,
        system_prompt: str = "Answer concisely with verifiable technical facts only.",
        similarity_threshold: float = 0.86,
        bypass_cache: bool = False,
        simulate_primary_down: bool = False,
        prefer_local_ollama: bool = False,
        now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> GatewayResponse:
        """Run PII firewall -> Semantic Cache -> Groq primary / Gemini / optional Ollama failover."""
        t0 = time.perf_counter()
        trace_id = f"gw_{uuid.uuid4().hex[:12]}"
        spans: list[dict[str, Any]] = []

        t_pii = time.perf_counter()
        sanitized, redacted = redact_pii(prompt)
        spans.append({"span": "pii_firewall", "redacted": redacted, "ms": round((time.perf_counter() - t_pii) * 1000, 3)})

        if not bypass_cache:
            t_cache = time.perf_counter()
            cached = self.cache.lookup(sanitized, threshold=similarity_threshold, now=now_wall)
            spans.append({"span": "semantic_cache_lookup", "hit": cached.hit, "similarity": cached.similarity, "ms": round((time.perf_counter() - t_cache) * 1000, 3)})
            if cached.hit:
                total_toks = int(cached.usage.get("total_tokens", 120))
                saved_usd = round(total_toks * 0.00000015, 7)
                return self._record_trace(
                    GatewayResponse(
                        ok=True,
                        status="SEMANTIC_CACHE_HIT",
                        trace_id=trace_id,
                        provider_used=cached.provider_used,
                        model_used=cached.model_used,
                        similarity_score=cached.similarity,
                        estimated_cost_saved_usd=saved_usd,
                        pii_redacted=redacted,
                        response_text=cached.response_text,
                        usage=cached.usage,
                        attempts=[],
                        spans=spans,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    )
                )

        attempts: list[ProviderAttempt] = []
        chain = [
            ("groq", "openai/gpt-oss-20b", self._call_groq, "LIVE_PRIMARY_200"),
            ("gemini", "gemini-flash-lite-latest", self._call_gemini, "LIVE_FAILOVER_200"),
        ]
        if prefer_local_ollama:
            chain.insert(0, ("ollama", self.ollama_model or "llama3.2", self._call_ollama, "LIVE_PRIMARY_200"))

        for idx, (pname, mname, fn, ok_status) in enumerate(chain):
            breaker = self.breakers[pname]
            if pname == "groq" and simulate_primary_down:
                breaker.record_failure(now_monotonic)
                attempts.append(ProviderAttempt(provider=pname, model=mname, outcome="SIMULATED_CIRCUIT_TRIP", error="Simulated primary outage"))
                continue
            if not breaker.allow_request(now_monotonic):
                attempts.append(ProviderAttempt(provider=pname, model=mname, outcome="SKIPPED_CIRCUIT_OPEN", error="Circuit breaker OPEN"))
                continue

            pt0 = time.perf_counter()
            try:
                text, usage, code = fn(system_prompt, sanitized, mname)
                breaker.record_success()
                p_ms = round((time.perf_counter() - pt0) * 1000, 3)
                attempts.append(ProviderAttempt(provider=pname, model=mname, outcome="OK", http_status=code, latency_ms=p_ms))
                spans.append({"span": f"provider_{pname}", "model": mname, "status": code, "ms": p_ms})
                total_toks = int(usage.get("total_tokens", 120))
                est_cost = round(total_toks * 0.00000015, 7)
                self.cache.store(
                    prompt=sanitized,
                    provider_used=pname,
                    model_used=mname,
                    response_text=text,
                    usage=usage,
                    cost_usd=est_cost,
                    now=now_wall,
                )
                return self._record_trace(
                    GatewayResponse(
                        ok=True,
                        status=ok_status,  # type: ignore[arg-type]
                        trace_id=trace_id,
                        provider_used=pname,
                        model_used=mname,
                        similarity_score=0.0,
                        pii_redacted=redacted,
                        response_text=text,
                        usage=usage,
                        attempts=attempts,
                        spans=spans,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    )
                )
            except Exception as exc:
                breaker.record_failure(now_monotonic)
                p_ms = round((time.perf_counter() - pt0) * 1000, 3)
                attempts.append(ProviderAttempt(provider=pname, model=mname, outcome="FAILED", latency_ms=p_ms, error=str(exc)))
                spans.append({"span": f"provider_{pname}", "model": mname, "error": str(exc), "ms": p_ms})

        return self._record_trace(
            GatewayResponse(
                ok=False,
                status="UPSTREAM_UNAVAILABLE",
                trace_id=trace_id,
                pii_redacted=redacted,
                attempts=attempts,
                spans=spans,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
        )
