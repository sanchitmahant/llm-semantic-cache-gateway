"""Multi-Cloud Enterprise Agentic Runtime Registry & Payload Translators.

Translates canonical gateway prompts and MCP tool schemas into the three major
enterprise cloud agentic ecosystems (>60% worldwide cloud infrastructure share)
plus fast edge/local runtimes:
1. Google Cloud Vertex AI / Agent Development Kit (ADK) & Gemini Platform
2. AWS Bedrock Converse API / Bedrock AgentCore
3. Microsoft Agent Framework / Azure AI Foundry (OpenAI-compatible)
4. Groq LPU Realtime & Local Ollama Self-Hosted Runtime
"""
from __future__ import annotations

from typing import Any, Dict, List

ECOSYSTEM_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "google_adk_gemini",
        "cloud": "Google Cloud",
        "framework": "Google Agent Development Kit (ADK) & Vertex AI Gemini",
        "default_model": "gemini-2.5-flash",
        "protocol": "generateContent (systemInstruction + tools.functionDeclarations)",
        "enterprise_strength": "Native multimodal PDF/audio reasoning & Vertex AI Agent Engine source deployments.",
    },
    {
        "id": "aws_bedrock_agentcore",
        "cloud": "Amazon Web Services (AWS)",
        "framework": "AWS Bedrock Converse API & Bedrock AgentCore Gateway",
        "default_model": "anthropic.claude-3-5-haiku-20241022-v1:0",
        "protocol": "Converse (messages + system + toolConfig.tools[].toolSpec)",
        "enterprise_strength": "In-region IAM least-privilege roles, PrivateLink isolation, and unified AgentCore tool policies.",
    },
    {
        "id": "microsoft_agent_foundry",
        "cloud": "Microsoft Azure",
        "framework": "Microsoft Agent Framework & Azure AI Foundry",
        "default_model": "gpt-4o-mini",
        "protocol": "ChatCompletions v1 (messages + tools[].function)",
        "enterprise_strength": "Enterprise Entra ID governance, Azure AI Foundry evaluations, and multi-agent thread handoffs.",
    },
    {
        "id": "groq_lpu_edge",
        "cloud": "Groq Cloud LPU",
        "framework": "OpenAI-Compatible Low-Latency Inference",
        "default_model": "openai/gpt-oss-20b",
        "protocol": "OpenAI ChatCompletions",
        "enterprise_strength": "Sub-400ms primary inference tier paired with SQLite WAL semantic caching.",
    },
    {
        "id": "ollama_local_private",
        "cloud": "Self-Hosted / Air-Gapped",
        "framework": "Ollama + Docker Compose Private Stack",
        "default_model": "llama3.2:3b",
        "protocol": "POST /api/chat",
        "enterprise_strength": "Zero external data egress for strict on-premise GDPR/regulated workloads.",
    },
]


def list_supported_ecosystems() -> List[Dict[str, Any]]:
    return list(ECOSYSTEM_CATALOG)


def translate_agent_request(
    target_ecosystem: str,
    user_prompt: str,
    system_prompt: str = "You are a helpful SaaS assistant. Reply clearly in plain English.",
    mcp_tool_name: str = "verify_invoice_vat",
) -> Dict[str, Any]:
    """Builds a provider-valid request envelope from a single canonical agent call."""
    tool_description = "Checks supplier invoice line items and 20% UK VAT totals before ledger export."
    json_schema = {
        "type": "object",
        "properties": {
            "invoice_id": {"type": "string"},
            "subtotal_gbp": {"type": "number"},
            "vat_gbp": {"type": "number"},
        },
        "required": ["invoice_id", "subtotal_gbp", "vat_gbp"],
    }

    if target_ecosystem == "google_adk_gemini":
        return {
            "ecosystem": "google_adk_gemini",
            "endpoint_pattern": "https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/publishers/google/models/gemini-2.5-flash:generateContent",
            "payload": {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": mcp_tool_name,
                                "description": tool_description,
                                "parameters": json_schema,
                            }
                        ]
                    }
                ],
            },
        }

    if target_ecosystem == "aws_bedrock_agentcore":
        return {
            "ecosystem": "aws_bedrock_agentcore",
            "endpoint_pattern": "https://bedrock-runtime.{region}.amazonaws.com/model/{modelId}/converse",
            "payload": {
                "modelId": "anthropic.claude-3-5-haiku-20241022-v1:0",
                "system": [{"text": system_prompt}],
                "messages": [{"role": "user", "content": [{"text": user_prompt}]}],
                "toolConfig": {
                    "tools": [
                        {
                            "toolSpec": {
                                "name": mcp_tool_name,
                                "description": tool_description,
                                "inputSchema": {"json": json_schema},
                            }
                        }
                    ]
                },
            },
        }

    if target_ecosystem in ("microsoft_agent_foundry", "groq_lpu_edge"):
        endpoint = (
            "https://{resource}.services.ai.azure.com/models/chat/completions?api-version=2025-04-01-preview"
            if target_ecosystem == "microsoft_agent_foundry"
            else "https://api.groq.com/openai/v1/chat/completions"
        )
        return {
            "ecosystem": target_ecosystem,
            "endpoint_pattern": endpoint,
            "payload": {
                "model": "gpt-4o-mini" if target_ecosystem == "microsoft_agent_foundry" else "openai/gpt-oss-20b",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": mcp_tool_name,
                            "description": tool_description,
                            "parameters": json_schema,
                        },
                    }
                ],
            },
        }

    if target_ecosystem == "ollama_local_private":
        return {
            "ecosystem": "ollama_local_private",
            "endpoint_pattern": "http://127.0.0.1:11434/api/chat",
            "payload": {
                "model": "llama3.2:3b",
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        }

    raise ValueError(f"Unsupported target_ecosystem '{target_ecosystem}'")
