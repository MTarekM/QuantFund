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
        self.calls = []

    def generate_json(self, *, system_prompt, user_payload, schema):
        self.last_call = {
            "system_prompt": system_prompt,
            "user_payload": user_payload,
            "schema": schema,
        }
        self.calls.append(self.last_call)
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
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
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
    run_id = response.json()["run_id"]
    stored = client.get(f"/api/agent-runs/{run_id}")
    assert stored.status_code == 200
    assert stored.json()["status"] == "completed"
    assert stored.json()["analysis_mode"] == "deterministic_fallback"
    assert len(stored.json()["request_sha256"]) == 64
    assert len(stored.json()["response_sha256"]) == 64
    assert client.get("/api/agent-runs").json()[0]["id"] == run_id
    unknown = client.post("/api/agents/not_an_agent/analyze", json={"context": {}})
    assert unknown.status_code == 404


def test_agent_analysis_api_persists_llm_run(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    provider = FakeProvider()
    monkeypatch.setattr(main, "agent_runtime", AgentRuntime(main.registry, provider))
    client = TestClient(main.app)
    response = client.post("/api/agents/cro/analyze", json={"context": {"risk": "review"}})
    assert response.status_code == 200
    run_id = response.json()["run_id"]
    record = client.get(f"/api/agent-runs/{run_id}").json()
    assert record["analysis_mode"] == "llm"
    assert record["request_sha256"] == response.json()["runtime"]["request_sha256"]
    assert record["response_sha256"] == response.json()["runtime"]["response_sha256"]


def test_failed_llm_provider_call_is_audited(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    class FailingProvider(FakeProvider):
        def generate_json(self, **kwargs):
            raise LLMProviderError("provider timeout")

    monkeypatch.setattr(main, "agent_runtime", AgentRuntime(main.registry, FailingProvider()))
    client = TestClient(main.app)
    response = client.post("/api/agents/cro/analyze", json={"context": {"risk": "review"}})
    assert response.status_code == 503
    records = client.get("/api/agent-runs").json()
    assert records[0]["status"] == "failed"
    assert records[0]["agent_id"] == "cro"
    assert records[0]["execution_authority"] == "none"


def test_agent_panel_runs_cro_review_and_cio_synthesis_last():
    provider = FakeProvider()
    panel = AgentRuntime(AgentRegistry(), provider).run_panel(
        "Review this strategy evidence.", {"dataset": "unverified"},
    )
    assert len(panel["reviews"]) == 6
    assert panel["participants"][-2:] == ["cro", "cio"]
    assert panel["cro_review"]["agent_result"]["agent_id"] == "cro"
    assert panel["cio_synthesis"]["agent_result"]["agent_id"] == "cio"
    assert panel["governance"]["cro_review_included"] is True
    assert panel["execution_authority"] == "none"
    assert len(provider.calls) == 6
    assert "prior_reviews" in provider.calls[-1]["user_payload"]["context"]


def test_agent_panel_requires_cro_and_final_cio_and_rejects_bad_participants():
    runtime = AgentRuntime(AgentRegistry(), FakeProvider())
    with pytest.raises(ValueError, match="CRO"):
        runtime.run_panel("Review", {}, participants=["quant_researcher", "technical_analyst", "cio"])
    with pytest.raises(ValueError, match="agent ID string"):
        runtime.run_panel("Review", {}, participants=["cro", "cio", {}])


def test_agent_panel_failure_preserves_completed_reviews():
    class FailingProvider(FakeProvider):
        def generate_json(self, **kwargs):
            if len(self.calls) == 1:
                raise LLMProviderError("provider timeout")
            return super().generate_json(**kwargs)

    from quantfund.agent_runtime import AgentPanelError

    runtime = AgentRuntime(AgentRegistry(), FailingProvider())
    with pytest.raises(AgentPanelError) as error:
        runtime.run_panel("Review", {})
    assert len(error.value.partial_results) == 1
    assert error.value.failed_agent_id == "quant_researcher"


def test_agent_panel_api_persists_all_reviews(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    monkeypatch.setattr(main, "agent_runtime", AgentRuntime(main.registry, FakeProvider()))
    client = TestClient(main.app)
    response = client.post("/api/agent-panels", json={
        "question": "Challenge the proposed swing strategy.",
        "context": {"data_status": "unverified"},
    })
    assert response.status_code == 200, response.text
    panel = response.json()
    assert len(panel["reviews"]) == 6
    retrieved = client.get(f"/api/agent-panels/{panel['panel_id']}")
    assert retrieved.status_code == 200
    assert retrieved.json()["run_count"] == 6
    assert {run["agent_id"] for run in retrieved.json()["runs"]} == set(panel["participants"])


def test_agent_panel_api_records_partial_failure(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    class FailingProvider(FakeProvider):
        def generate_json(self, **kwargs):
            if len(self.calls) == 0:
                raise LLMProviderError("provider unavailable")
            return super().generate_json(**kwargs)

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    monkeypatch.setattr(main, "agent_runtime", AgentRuntime(main.registry, FailingProvider()))
    client = TestClient(main.app)
    response = client.post("/api/agent-panels", json={
        "question": "Review this evidence.",
        "context": {},
    })
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["completed_reviews"] == 0
    records = client.get(f"/api/agent-panels/{detail['panel_id']}").json()["runs"]
    assert len(records) == 1
    assert records[0]["status"] == "failed"
