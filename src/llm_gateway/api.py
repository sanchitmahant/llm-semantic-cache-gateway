"""FastAPI REST & interactive Web Studio server for llm-semantic-cache-gateway."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .providers import GatewayRouter, fetch_openalex_works

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="LLM Semantic Cache & Circuit-Breaker Gateway", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

router = GatewayRouter()


class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000)
    system_prompt: str = Field(default="Answer concisely in plain prose with verifiable technical details only.", max_length=600)
    similarity_threshold: float = Field(default=0.86, ge=0.5, le=0.99)
    bypass_cache: bool = False
    simulate_primary_down: bool = False
    prefer_local_ollama: bool = False


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    limit: int = Field(default=3, ge=1, le=5)


@app.get("/")
def studio_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "status": "ONLINE",
        "providers_configured": {
            "groq": bool(router.groq_api_key),
            "gemini": bool(router.gemini_api_key),
            "ollama_endpoint": router.ollama_base_url,
        },
        "circuits": router.circuit_snapshot(),
        "cache": router.cache.stats().model_dump(),
    }


@app.post("/v1/complete")
def complete(req: CompletionRequest) -> dict:
    res = router.complete(
        prompt=req.prompt,
        system_prompt=req.system_prompt,
        similarity_threshold=req.similarity_threshold,
        bypass_cache=req.bypass_cache,
        simulate_primary_down=req.simulate_primary_down,
        prefer_local_ollama=req.prefer_local_ollama,
    )
    return {"cache_stats": router.cache.stats().model_dump(), **res.model_dump()}


@app.post("/v1/research")
def research(req: ResearchRequest) -> dict:
    works = fetch_openalex_works(topic=req.topic, limit=req.limit)
    return {"ok": True, "topic": req.topic, "count": len(works), "works": works}


@app.get("/v1/cache/stats")
def cache_stats() -> dict:
    return {"ok": True, "stats": router.cache.stats().model_dump(), "circuits": router.circuit_snapshot()}


@app.get("/v1/traces")
def traces() -> dict:
    items = list(router.recent_traces)
    return {"ok": True, "count": len(items), "traces": items}


@app.post("/v1/cache/reset")
def cache_reset() -> dict:
    router.cache.reset()
    return {"ok": True, "stats": router.cache.stats().model_dump()}
