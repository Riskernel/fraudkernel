# Autonomous agent risk bridge (`guardkernel` <-> `fraudkernel`)

Autonomous financial agents execute high-impact tool calls such as refunds, payouts, wire transfers, beneficiary changes, and credit-limit escalations. **[guardkernel](https://github.com/Riskernel/guardkernel)** enforces deterministic pre-execution policy and telemetry guardrails, while **fraudkernel** supplies point-in-time behavioral features, entity-ring context, calibrated ML scores, and explainable reason codes.

Both repositories connect cleanly over a shared, zero-hard-dependency typed contract.

## Architecture

```mermaid
flowchart LR
    A[AI Financial Agent] --> B[guardkernel Kernel]
    B -->|in-process: FraudKernelRiskBridge| C[fraudkernel DetectorScorer]
    B -->|HTTP: POST /v1/agent-risk/score| D[fraudkernel serve]
    C --> E[IncrementalFeatureEngine + PolicyBundle + Conformal]
    D --> E
    B -->|audit_trace.jsonl| F[fraudkernel audit]
```

## Layer-0 wire schemas (`fraudkernel.schema`)

Three frozen Pydantic v2 contracts define the cross-package boundary without importing any third-party guardrail library:

- `AgentToolProposal`: structured tool call (`proposal_id`, `tool_name`, `amount`, `currency`, `account_id`, `agent_id`, `session_id`, `payee_id`, `destination_corridor`, etc.).
- `AgentTelemetryContext`: point-in-time account/order/payee telemetry (`account_balance`, `order_amount`, `payee_age_seconds`, `account_ato_risk`, `payee_sanctioned`, etc.).
- `AgentRiskResponse`: typed scoring payload (`event_id`, `score`, exact 4-decimal `risk_score`, `signals`, `reason_codes`, `reasons`, `recommended_action`, `model_version`, `policy_version`, `latency_us`, `provider`, `metadata`).

`deterministic_int_id(namespace, raw_id)` hashes string identifiers with SHA-256 into stable 52-bit positive integers matching `guardkernel`'s bridge convention bit for bit, and `proposal_to_event(proposal, telemetry)` projects any wire dict or model onto a canonical `fraudkernel.schema.Event`.

Inspect the JSON Schemas from the CLI:

```bash
fraudkernel schema AgentToolProposal --json
fraudkernel schema AgentRiskResponse --json
```

## In-process bridge (`FraudKernelRiskBridge`)

`FraudKernelRiskBridge` wraps any `fraudkernel.serve.Scorer` with an optional `PolicyBundle` and `ConformalRiskController`:

```python
from fraudkernel.policy import load_demo_policy
from fraudkernel.serve import FraudKernelRiskBridge, fit_demo_scorer

scorer = fit_demo_scorer("cnp_card_testing", seed=0, n_events=20_000, policy=load_demo_policy())
bridge = FraudKernelRiskBridge(scorer, policy=load_demo_policy())

# Typed wire response (also called directly by guardkernel's FraudKernelLocalProvider)
resp = bridge.score_proposal(proposal_dict, telemetry_dict)

# Duck-typed RiskSignalProvider interface (exact Decimal score + signals)
assessment = bridge.score(proposal_dict, telemetry_dict)
```

## HTTP endpoint (`POST /v1/agent-risk/score`)

When running `fraudkernel serve`, `POST /v1/agent-risk/score` accepts either `{"proposal": ..., "telemetry": ...}` (sent by `FraudKernelHTTPProvider`) or `{"proposal": ..., "snapshot": ...}` (sent by `RiskernelEnterpriseClient`), enforces API-key authentication, body size limits, rate limits, and idempotency (`409` on conflicting `proposal_id`), records alerts and decision logs through the same `DecisionService`, and returns `AgentRiskResponse`.

```bash
curl -s -H "X-API-Key: $FRAUDKERNEL_API_KEY" -H 'content-type: application/json' \
  -d '{"proposal": {"proposal_id": "prop_001", "tool_name": "create_payout", "amount": 2500.0, "account_id": "acct_7", "payee_id": "payee_9"}, "telemetry": {"account_ato_risk": 0.85}}' \
  http://127.0.0.1:8000/v1/agent-risk/score
```

## Auditing `guardkernel` traces

`fraudkernel audit` natively ingests `.jsonl` / `.ndjson` files, automatically flattening nested `guardkernel` `audit_trace.jsonl` records:

```bash
fraudkernel audit audit_trace.jsonl --slice tool_name -o agent_audit.html
```

## MCP tool (`score_agent_proposal`)

The `fraudkernel mcp` server exposes `score_agent_proposal(proposal, telemetry=None, detector=None)` so AI assistants and risk workflows can evaluate agent tool proposals directly over MCP.
