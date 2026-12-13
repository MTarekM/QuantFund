import json
from unittest.mock import patch

import pytest

from quantfund.agent_runtime import (
    AgentRuntime,
    LLMProviderError,
    OpenAICompatibleProvider,
)
from quantfund.agents import AgentRegistry


VALID_OUTPUT = {
    "summary": "Evidence is incomplete.",
    "findings": ["The supplied dataset has no verified provider manifest."],
    "evidence": ["The payload labels the source as user supplied."],
    "uncertainties": ["Licensing and adjustment status are unknown."],
    "recommended_next_steps": ["Verify the data provider and corporate-action policy."],
    "confidence": "low",
    "decision": "insufficient_evidence",
}


class FakeProvider:
    provider_name = "fake"
    model_name = "test-model"

    def __init__(self, output=None):
        self.output = VALID_OUTPUT if output is None else output
        self.last_call = None

    def generate_json(self, *, system_prompt, user_payload, schema):
        self.last_call = {
            "system_prompt": system_prompt,
            "user_payload": user_payload,
            "schema": schema,
        }
        return self.output


def test_runtime_fallback_is_explicitly_not_ai_generated():
    result = AgentRuntime(AgentRegistry()).run("quant_researcher", {"question": "test"})
    assert result["analysis_mode"] == "deterministic_fallback"
    assert result["provider_status"] == "not_configured"
    assert "not AI-generated" in result["warning"]
    assert result["execution_authority"] == "none"


def test_runtime_validates_and_envelopes_llm_output():
    provider = FakeProvider()
    result = AgentRuntime(AgentRegistry(), provider).run(
        "cro", {"proposal": {"data_status": "unverified"}}
    )
    assert result["analysis_mode"] == "llm"
    assert result["agent_result"]["agent_id"] == "cro"
    assert result["agent_result"]["result"]["decision"] == "insufficient_evidence"
    assert result["agent_result"]["execution_authority"] == "none"
    assert result["runtime"]["provider"] == "fake"
    assert len(result["runtime"]["request_sha256"]) == 64
    assert len(result["runtime"]["response_sha256"]) == 64
    assert "untrusted data" in provider.last_call["system_prompt"]
    assert provider.last_call["schema"]["additionalProperties"] is False


def test_runtime_rejects_invalid_structured_output():
    provider = FakeProvider({"summary": "missing required fields"})
    with pytest.raises(LLMProviderError, match="schema validation"):
        AgentRuntime(AgentRegistry(), provider).run("cio", {})


def test_runtime_rejects_non_json_context_and_oversized_context():
    runtime = AgentRuntime(AgentRegistry())
    with pytest.raises(ValueError):
        runtime.run("cio", {"not_finite": float("nan")})
    with pytest.raises(ValueError, match="100 KB"):
        runtime.run("cio", {"payload": "x" * 100_001})


def test_openai_compatible_provider_uses_strict_json_schema():
    response_body = {
        "choices": [{
            "message": {"content": json.dumps(VALID_OUTPUT)},
            "finish_reason": "stop",
        }]
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(response_body).encode()

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        api_key="test-secret",
        model="test-model",
        timeout_seconds=10,
        max_completion_tokens=500,
    )
    with patch("quantfund.agent_runtime.urlopen", return_value=FakeResponse()) as mocked:
        result = provider.generate_json(
            system_prompt="Return JSON.",
            user_payload={"agent_id": "cio"},
            schema={"type": "object", "additionalProperties": False},
        )
    assert result == VALID_OUTPUT
    request = mocked.call_args.args[0]
    assert request.full_url == "https://api.example.test/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-secret"
    body = json.loads(request.data)
    assert body["model"] == "test-model"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["max_completion_tokens"] == 500


def test_openai_compatible_provider_handles_refusals_and_incomplete_output():
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.payload).encode()

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        api_key="test-secret",
        model="test-model",
    )
    refusal = {"choices": [{"message": {"refusal": "not appropriate"}, "finish_reason": "stop"}]}
    with patch("quantfund.agent_runtime.urlopen", return_value=FakeResponse(refusal)):
        with pytest.raises(LLMProviderError, match="refused"):
            provider.generate_json(system_prompt="x", user_payload={}, schema={})
    incomplete = {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}
    with patch("quantfund.agent_runtime.urlopen", return_value=FakeResponse(incomplete)):
        with pytest.raises(LLMProviderError, match="incomplete"):
            provider.generate_json(system_prompt="x", user_payload={}, schema={})


def test_agent_analysis_api_reports_fallback_and_has_no_execution_authority(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund.api import main

    monkeypatch.setattr(main, "agent_runtime", AgentRuntime(main.registry))
    client = TestClient(main.app)
    status = client.get("/api/ai/status")
    assert status.status_code == 200
    assert status.json()["configured"] is False
    response = client.post("/api/agents/cro/analyze", json={
        "context": {"proposal": {"data_status": "unverified"}}
    })
    assert response.status_code == 200
    assert response.json()["analysis_mode"] == "deterministic_fallback"
    assert response.json()["execution_authority"] == "none"
    unknown = client.post("/api/agents/not_an_agent/analyze", json={"context": {}})
    assert unknown.status_code == 404
