"""FastAPI REST & interactive Web Studio server for llm-semantic-cache-gateway."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .cloud_ecosystems import list_supported_ecosystems, translate_agent_request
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
    system_prompt: str = Field(
        default="You are a helpful SaaS product assistant. Reply in 2-3 clear plain-English sentences without raw LaTeX symbols.",
        max_length=600,
    )
    similarity_threshold: float = Field(default=0.72, ge=0.5, le=0.99)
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


class EcosystemTranslateRequest(BaseModel):
    target_ecosystem: str = Field(default="aws_bedrock_agentcore", min_length=3, max_length=64)
    user_prompt: str = Field(default="Check 30-day Pro plan refund eligibility for INV-880.", min_length=3, max_length=1000)
    mcp_tool_name: str = Field(default="verify_invoice_vat", min_length=2, max_length=64)


@app.get("/v1/ecosystems")
def get_ecosystems() -> dict:
    items = list_supported_ecosystems()
    return {"ok": True, "count": len(items), "ecosystems": items}


@app.post("/v1/ecosystems/translate")
def translate_ecosystem(req: EcosystemTranslateRequest) -> dict:
    try:
        return {"ok": True, **translate_agent_request(req.target_ecosystem, req.user_prompt, mcp_tool_name=req.mcp_tool_name)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/cache/reset")
def cache_reset() -> dict:
    router.cache.reset()
    return {"ok": True, "stats": router.cache.stats().model_dump()}
