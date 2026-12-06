"""FastMCP stdio server exposing semantic-cached completion, telemetry, and OpenAlex lookup tools."""
from __future__ import annotations

import json

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from .providers import GatewayRouter, fetch_openalex_works

mcp = FastMCP("llm-semantic-cache-gateway")
_ROUTER = GatewayRouter()


@mcp.tool()
def gateway_complete(
    prompt: str,
    similarity_threshold: float = 0.86,
    bypass_cache: bool = False,
) -> str:
    """Run PII firewall -> SQLite semantic cache -> Groq/Gemini failover completion."""
    return _ROUTER.complete(
        prompt=prompt,
        similarity_threshold=similarity_threshold,
        bypass_cache=bypass_cache,
    ).model_dump_json(indent=2)


@mcp.tool()
def gateway_cache_stats() -> str:
    """Inspect semantic cache entries, hit rate, and estimated API cost saved."""
    return _ROUTER.cache.stats().model_dump_json(indent=2)


@mcp.tool()
def gateway_circuit_state() -> str:
    """Inspect CLOSED / OPEN / HALF_OPEN circuit-breaker states across upstream providers."""
    return json.dumps(_ROUTER.circuit_snapshot(), indent=2)


@mcp.tool()
def openalex_search_works(topic: str, limit: int = 3) -> str:
    """Query free api.openalex.org for live peer-reviewed DOIs, citation counts, and abstracts."""
    return json.dumps(fetch_openalex_works(topic=topic, limit=limit), indent=2)


if __name__ == "__main__":
    mcp.run()
