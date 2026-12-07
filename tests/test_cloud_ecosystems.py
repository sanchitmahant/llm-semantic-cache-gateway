from fastapi.testclient import TestClient

from llm_gateway.api import app
from llm_gateway.cloud_ecosystems import list_supported_ecosystems, translate_agent_request


def test_list_supported_enterprise_ecosystems_covers_big_three_clouds() -> None:
    items = list_supported_ecosystems()
    ids = {x["id"] for x in items}
    assert {"google_adk_gemini", "aws_bedrock_agentcore", "microsoft_agent_foundry"}.issubset(ids)


def test_translate_agent_request_across_google_adk_aws_bedrock_and_azure() -> None:
    g = translate_agent_request("google_adk_gemini", "Audit invoice INV-2026-880")
    assert "functionDeclarations" in g["payload"]["tools"][0]

    aws = translate_agent_request("aws_bedrock_agentcore", "Audit invoice INV-2026-880")
    assert "toolSpec" in aws["payload"]["toolConfig"]["tools"][0]

    az = translate_agent_request("microsoft_agent_foundry", "Audit invoice INV-2026-880")
    assert az["payload"]["tools"][0]["type"] == "function"


def test_fastapi_ecosystems_endpoints() -> None:
    client = TestClient(app)
    r_list = client.get("/v1/ecosystems")
    assert r_list.status_code == 200
    assert r_list.json()["count"] >= 5

    r_tr = client.post(
        "/v1/ecosystems/translate",
        json={"target_ecosystem": "aws_bedrock_agentcore", "user_prompt": "Check Pro plan refund policy"},
    )
    assert r_tr.status_code == 200
    assert r_tr.json()["ecosystem"] == "aws_bedrock_agentcore"
