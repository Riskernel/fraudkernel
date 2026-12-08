# Adversarial evasion stress-testing and entity rings

Static holdouts measure how a model scores yesterday's fraud distribution. Adversaries adapt: they split transfers below alert caps, rotate devices and IPs, mimic normal basket sizes, pace bursts across windows, and exploit delayed chargebacks.

## Synthetic evasion stress suite (`fraudkernel.bench.stress`)

`evasion_stress_test` evaluates any registered detector or custom `BaseDetector` against five deterministic synthetic evasion transforms on a time-honest split:

| Transform | What it simulates on synthetic fraud rows |
|---|---|
| `smurfing_split` | Splits large fraudulent transfers into smaller sub-threshold amounts below common review caps. |
| `entity_rotation` | Assigns fresh device and IP identifiers to test-time fraud events to break historical device/IP velocity. |
| `amount_mimicry` | Pulls fraudulent transaction amounts toward the legitimate median to defeat simple amount-ratio rules. |
| `velocity_pacing` | Spreads bursty fraud events apart in time to reduce short-window (`1h`) velocity spikes. |
| `label_delay_shock` | Multiplies training-period label arrival lags to measure resilience when chargeback reporting slows down. |

### Command line

```bash
fraudkernel stress gradient_boosting --scenario cnp_card_testing --n-events 20000 --budget 0.01
fraudkernel stress graph_ring_gbm --attacks smurfing_split entity_rotation --json
```

### Python API

```python
from fraudkernel.bench import ATTACK_NAMES, evasion_stress_test

report = evasion_stress_test("gradient_boosting", "cnp_card_testing", seed=0, n_events=20_000)
print(report.worst_drop)
print(report.to_frame())
```

### MCP tool

The MCP server exposes `stress_test_detector(detector, scenario="cnp_card_testing", seed=0, n_events=10000, budget=0.01, attacks=None)` (capped at 50,000 events, read-only).

## Point-in-time entity rings and streaming parity (`fraudkernel.graph`)

Coordinated mule rings and device farms connect accounts across shared devices, IPs, counterparties, and hashed identity attributes. Computing connected components over an entire dataset leaks future links into training rows.

`fraudkernel.graph` resolves rings strictly **point-in-time** (using edges strictly earlier than each event timestamp $t$) and enforces a `max_entity_degree` super-node cap so shared office NAT IPs or retail kiosks do not merge unrelated legitimate accounts:

- `RingResolver.as_of(events, t, attributes=...)`: deterministic Union-Find components as of timestamp `t`.
- `ring_features(events, ...)`: vectorized point-in-time ring features (`is_new_device_for_account`, `is_new_counterparty_for_account`, `device_ring_accounts`, `ip_ring_accounts`, `counterparty_ring_accounts`, `ring_2hop_known_fraud`, `account_burst_ratio`, `counterparty_fan_in_burst_ratio`, `ring_shared_attr_degree`).
- `IncrementalRingTracker` and `check_ring_parity`: stateful single-event ring tracking verified to match batch `ring_features` within floating-point tolerance (`<= 1e-12`).
- `graph_ring_gbm`: built-in registered detector combining point-in-time tabular features with `ring_features` (saves purely as LightGBM text + JSON, zero pickle).

## Universal explainability and compliance dossiers (`fraudkernel.explain`)

Beyond LightGBM tree contributions, `fraudkernel.explain` supports model-agnostic attribution and structured compliance alert summaries:

- `explain_rules(X, ...)`: exact per-rule attribution for `HandRules`.
- `explain_permutation_local(score_fn, X, baseline=...)`: deterministic leave-one-out feature attribution for any tabular detector (zero extra dependencies), also accessible via `explain_detector(..., allow_agnostic=True)`.
- `format_sar_dossier(event, score, decision=..., ring_context=...)`: deterministic, zero-PII JSON + Markdown alert dossier formatted for SR 11-7 and SAR case workflows.

## Autonomous agent abuse scenario (`ai_agent_abuse`)

The `ai_agent_abuse` episode scenario (listed via `list_scenarios(episodes=True)`) simulates autonomous financial agent abuse including refund smurfing (`agent_refund_smurf`) and payout-sink hijacking (`agent_payout_hijack`), keeping the six frozen benchmark worlds untouched.
