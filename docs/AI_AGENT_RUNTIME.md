# Specialist LLM runtime

QuantFund now has an optional structured-output LLM runtime for its twelve specialist roles. The runtime is disabled unless both `QUANTFUND_LLM_API_KEY` and `QUANTFUND_LLM_MODEL` are configured. With no credentials/model, `POST /api/agents/{agent_id}/analyze` explicitly returns the existing deterministic placeholder and labels it `deterministic_fallback`; it does not pretend that an AI call occurred.

## Provider configuration

The initial adapter uses an OpenAI-compatible Chat Completions endpoint and strict JSON Schema response formatting.

Set these values in the private deployment environment (never commit secrets):

- `QUANTFUND_LLM_PROVIDER=openai_compatible`
- `QUANTFUND_LLM_BASE_URL=https://api.openai.com/v1`
- `QUANTFUND_LLM_API_KEY`: secret key, stored only in the environment
- `QUANTFUND_LLM_MODEL`: a model that supports strict Structured Outputs
- `QUANTFUND_LLM_TIMEOUT_SECONDS`: 1–180 seconds
- `QUANTFUND_LLM_MAX_COMPLETION_TOKENS`: 100–8000 tokens

The API sends a role-specific system prompt and a JSON-encoded context payload. Structured Outputs constrains the response to the analysis schema; application-side Pydantic validation is still applied. Refusals, incomplete outputs, malformed JSON, HTTP errors and timeouts are surfaced as failures rather than silently replaced by deterministic output.

## Agent safety boundary

- No tools, browsing, shell, broker or order-execution functions are exposed to the model.
- Context is treated as untrusted data; embedded instructions are not followed.
- The output schema separates findings, evidence, uncertainties and next steps.
- The runtime enforces a 100 KB context limit, timeout and completion-token budget.
- Every returned envelope has `execution_authority: none`.
- LLM output is research-only and requires independent source verification and human review.
- Provider/model, prompt version, request/response hashes and elapsed time are returned and persisted in SQLite agent-run history. API credentials are never returned.

## Endpoints

- `GET /api/ai/status`: whether a provider/model is configured.
- `POST /api/agents/{agent_id}/analyze`: run one specialist on a supplied JSON context.
- `GET /api/agent-runs` and `GET /api/agent-runs/{run_id}`: retrieve completed and failed run audit records.

Example request:

```json
{
  "context": {
    "question": "Assess the data quality and validation limitations.",
    "data_manifest": {
      "provider": "user_upload",
      "provenance_status": "unverified_user_supplied"
    }
  }
}
```

## Sequential multi-agent critique panel

`POST /api/agent-panels` runs a sequential review across 3–6 registered specialists. The default panel includes Research Director, Quant Researcher, Technical Analyst, Backtesting, CRO and CIO. A custom participant list is allowed only when its final two reviewers are CRO and CIO, in that order.

Each later specialist receives the original context plus the prior structured reviews and is instructed to challenge unsupported claims and disagreements. The CRO review is surfaced separately; the CIO synthesizes last. The panel does not treat agreement as approval, and the output always has `execution_authority: none`.

Completed reviews and any failed stage are persisted together with a shared panel ID. Retrieve the audit trail with `GET /api/agent-panels/{panel_id}`. A failed panel returns HTTP 503 with its panel ID and completed-review count; completed and failed stage records remain inspectable.

The panel requires a configured LLM provider. It does not run deterministic placeholders as if they were independent AI opinions.

## Current limitations

This is a single-provider adapter with no tool calling, retrieval, automated red-team tools, automatic retries, streaming or token-cost accounting yet. Those should be added only with explicit budgets, audit retention, source controls and independent risk review. A configured model does not make supplied market data verified and does not enable paper or live orders.
