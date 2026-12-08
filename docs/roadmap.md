# Roadmap

What we plan to build next in the open lab. Items are intentions, not promises, and the order can change. Most can be picked
up by a contributor; see [Contributing](contributing.md).

## Shipped in v0.3.0

- **Conformal risk control and maturity-aware calibration:** `MaturityCalibrator`, `ConformalRiskController` (Split + Mondrian), and exact $O(n \log n)$ 4-action threshold optimization (`optimize_policy_thresholds`).
- **Audit v3:** JSONL/NDJSON support (including `guardkernel` traces), PSI/KS drift, conformal triage + copyable YAML policy, segment slices (`--slice`), and paired challenger comparison (`--compare-score`).
- **Point-in-time entity rings and streaming parity:** `RingResolver`, `ring_features`, `IncrementalRingTracker`, `check_ring_parity`, and the `graph_ring_gbm` detector.
- **Universal explainability and SAR dossiers:** `explain_rules`, `explain_permutation_local`, and deterministic zero-PII `format_sar_dossier`.
- **Ecosystem adapters and evasion stress-testing:** zero-hard-dep wrappers for scikit-learn, PyOD, River, XGBoost, and CatBoost; five synthetic evasion transforms (`fraudkernel stress`, MCP `stress_test_detector`); and local BYOF loaders for BAF and IEEE-CIS.
- **Autonomous agent bridge and live feedback:** `ai_agent_abuse` episode scenario, Layer-0 `AgentToolProposal` / `AgentRiskResponse` schemas, `FraudKernelRiskBridge`, `POST /v1/agent-risk/score`, `--policy` serving, and live alert verdict feedback into `IncrementalFeatureProvider.observe_label`.

## Now

- More scenarios: expand beyond the six benchmark worlds and episode scenarios (candidates: check deposit fraud, synthetic identity onboarding, and gift card draining).
- More cases: each new case follows [the case notebook shape](cases.md#add-a-case).
- More paper re-implementations on `fk-bench-v2` under `research/papers/`.

## Next

- Expanding-window calibration monitoring and automated recalibration triggers in `fraudkernel.serve`.
- Additional streaming graph algorithms (temporal motifs and weighted bipartite embeddings) with strict batch-vs-stream parity tests.
- Docs translations, starting with the glossary.

## Later

- A Colab-first path for every notebook.

## Not planned

- A hosted service. fraudkernel stays a library and a set of notebooks you run yourself.
- Real customer data in the repository.
- Guidance on committing fraud.

Ideas go in a GitHub issue. The [good first issues](good_first_issues.md) list shows small, scoped tasks.
