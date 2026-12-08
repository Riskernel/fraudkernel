# Architecture

This file describes how fraudkernel is put together: the packages, the interfaces between them, the benchmark spec, how a paper is added, the agent interface, the security checks and the technology stack.

## Design rules

1. **One detector contract.** Every detector implements `BaseDetector`. The harness hands a detector only what was knowable at the cutoff, so a plugin cannot leak the future: it never receives it.
2. **One feature definition, two engines.** A batch engine builds features for training and an incremental engine builds them for live scoring. A test checks that both give equal numbers. Mismatch between training features and serving features is one of the most common production failures.
3. **Settings live outside the code.** Thresholds, rule numbers, weights and the reason-code table sit in a policy bundle. The repo ships only a demo bundle. An attacker who reads the whole repo still does not know the settings of a live deployment. Models are saved in non-executable formats and never as pickle, because a pickle file can run code when it is loaded.
4. **Each paper declares its own dependency extra.** A weekly job re-runs every paper on the newest dependencies, so a broken pin shows up within a week.
5. **Experiments are flat YAML files** checked by typed models. There is no heavier config framework. People and agents read the same files.
6. **The operations screen is server-rendered.** Its pages are served by the API process and reuse the audit report's charts and style. There is no JavaScript build chain.

## Repo layout

```
fraudkernel/
  src/fraudkernel/
    schema/      typed Event, Score, ReasonCode, config, and agent_bridge (AgentToolProposal, AgentTelemetryContext, AgentRiskResponse) models; frame checks
    sim/         transaction simulator: six benchmark fraud scenarios (`SCENARIOS`) plus episode scenarios in a separate `EPISODE_SCENARIOS` registry that `generate()` and `list_scenarios(episodes=True)` accept (including `ai_agent_abuse` alongside `wire_bursts`, `declined_refund_cashout`, `unauthorized_claims`, `ramp_scam_wires`, `wallet_layering`, `customer_list_padding`, `ppp_fintech_lenders`, `partner_settlement_gap`, and `funnel_accounts`); late labels, a drift setting (regime change at a date)
    data/        loaders: ulb, paysim, sparkov, tabformer, amlworld, gen_fraud_graph (download and checksum; never redistributed); local BYOF research loaders (`baf.py`: BAF, IEEE-CIS); `fraudkernel data list|info|fetch`
    features/    FeatureSpec; batch engine (point-in-time); incremental engine; parity test. `batch_features` and the incremental engine share one `FeatureSpec`, and `check_parity` replays a frame through the incremental engine and compares it with the batch engine; registry.py (`signup_burst`, a point-in-time sign-up pace feature); reconcile.py (`reconcile_features`, booked volume vs settled cash, point in time, with a grace period)
    graph/       entity graph as of a time (EntityGraph), per-event neighbourhood queries (GraphIndex), GraphView, plus point-in-time entity rings (`rings.py`: RingResolver, ring_features) and exact batch/stream parity (`streaming.py`: IncrementalRingTracker, check_ring_parity)
    seq/         per-entity event history before each event (SequenceView, SequenceBatch)
    detectors/   base.py (BaseDetector, TrainView, ScoreView, LeakageError), registry.py, adapter.py, views.py (leakage check and view building), baselines.py, ecosystem.py (zero-hard-dep wrappers for sklearn, PyOD, River, XGBoost, CatBoost, plus `graph_ring_gbm`); `fraudkernel.baselines` re-exports the baseline objects
    eval/        metrics (recall at fixed FPR, PR-AUC, dollars, p99, drift, reason codes), conformal calibration (`conformal.py`: MaturityCalibrator, ConformalRiskController), drift/slicing/paired comparison (`slices.py`), and audit_sample.py (`existence_sample`)
    bench/       __init__.py (the frozen fk-bench-v1 task), v2.py (the fk-bench-v2 spec and its extra metrics), runner.py (config in, result record out), stress.py (synthetic adversarial evasion suite), papers.py, papers_check.py, leaderboard.py; `fraudkernel bench run CONFIG`, `fraudkernel stress DETECTOR`, `fraudkernel papers ...`, `fraudkernel leaderboard build`
    explain/     reason codes from LightGBM tree contributions (`contributions.py`, `ReasonTable`), model-agnostic attribution (`agnostic.py`: explain_rules, explain_permutation_local), and zero-PII SAR dossiers (`format_sar_dossier`)
    policy/      `load_policy` reads a data-only YAML bundle with `yaml.safe_load` and a strict typed model; `optimizer.py` solves exact O(n log n) 4-action thresholds under daily review capacity and conformal decline caps; ships a demo bundle
    serve/       scoring API (`POST /v1/score` and `POST /v1/agent-risk/score` for `guardkernel`), in-process `FraudKernelRiskBridge` (`bridge.py`), `IncrementalFeatureProvider` with live alert verdict feedback (`observe_label`), policy-aware `DetectorScorer`, SQLite store, operations screen, and replay.py
    mcp/         MCP server (`mcp` extra): ten tools (`score_event`, `score_agent_proposal`, `list_alerts`, `get_alert`, `label_alert`, `run_benchmark`, `stress_test_detector`, `get_leaderboard`, `list_detectors`, `describe_schema`); `fraudkernel mcp serve`
    audit/       audit of a team's own scores (Parquet, CSV, JSONL/NDJSON including `guardkernel` traces, drift, conformal triage, slices, paired comparison)
    cli.py       one command per task; --json on every command; `fraudkernel serve`, `fraudkernel replay`, and `fraudkernel stress` are registered from _cli_serve.py and _cli_stress.py
  research/papers/        one folder per paper, plus _template/; pyproject.toml makes them the distribution fraudkernel-papers
  experiments/            YAML configs for `fraudkernel bench run` (smoke.yaml, gb_pit.yaml)
  leaderboard/            LEADERBOARD.md (built from the result files) and the default output folder of `bench run` (leaderboard/results/<name>.json)
  deploy/                 Dockerfile, docker-compose.yml
  llms.txt, AGENTS.md, ARCHITECTURE.md
```

The wheel ships the core. The paper hub ships as a second package, `fraudkernel-papers`, so the core install stays light. `research/papers/pyproject.toml` puts each paper folder under `fraudkernel_papers.<id>` and registers its detector in the entry-point group `fraudkernel.detectors` as `<id> = "fraudkernel_papers.<id>.detector:Detector"`; the extras `papers-torch` and `papers-graph` carry the heavy libraries a few papers need.

## Core interfaces and data contracts

```python
class BaseDetector(ABC):
    name: str
    paradigm: str  # tabular | graph | sequence | rules | anomaly
    requires: Requirements  # which views it needs: features, graph, sequences, labels

    def fit(self, train: TrainView) -> Self: ...
    def score(self, batch: ScoreView) -> np.ndarray: ...  # higher is riskier
    # optional, with defaults in the base class:
    def score_one(self, event: Event, state: DataFrame | None = None) -> Score: ...  # slow default: a one-row view
    def explain(
        self, batch: ScoreView, top_k: int = 3
    ) -> list[list[ReasonCode]]: ...  # base class raises; use fraudkernel.explain.explain_detector
    def update(self, new: TrainView) -> Self: ...  # default: refit on `new`
    def save(self, path) -> Path: ...  # a directory: detector.json plus LightGBM text; never pickle

    # BaseDetector.load(path) rebuilds the detector through the registry
```

- `TrainView` and `ScoreView` are built by the harness. They hold events before the cutoff, the labels that had arrived by the cutoff, point-in-time features, and, when a detector asks for them, a `GraphView` and a `SequenceView` that answer for each of the view's rows from the events strictly before that row. Test labels and truth columns never leave the runner. The views generalise `BenchTask`.
- Baselines written as `fit(X, y)` and `score(X)` run through `FitScoreAdapter`. `detectors.build_views(task, requirements)` builds both views for a benchmark task and runs the leakage check first: a detector whose `Requirements.columns` names a truth, label-process or unknown column is refused with `LeakageError` before any data is built. Detectors are registered by name (`register`, `get`, `list_detectors`, and the `fraudkernel.detectors` entry-point group for third-party ones).
- Reason codes live in `fraudkernel.explain`, not in the detector classes. `explain_detector(detector, batch, top_k, table)` reads LightGBM tree contributions for the same matrix `score` uses (contributions plus bias equal the raw score), keeps positive contributions, and breaks ties by feature name. A single-class model gets empty lists; the scikit-learn fallback raises `NotImplementedError`. No shipped detector overrides `explain`, because the benchmark runner turns on explanation metrics for a detector that does.
- A policy bundle (`fraudkernel.policy.load_policy`) is a YAML file or a directory holding `policy.yaml`, at most 64 KiB, read with `yaml.safe_load` and checked by a strict typed model: `version` (a declared string), `decisions` (strictly descending `min_score` with one of approve, review, step_up, decline), `default_action`, `rule_params` (numbers named as the `HandRules` constructor arguments) and `reason_codes` (feature-name patterns to codes, which feed `ReasonTable`). It has no condition strings or expressions. `PolicyBundle.decide(score)` returns the action and the threshold that fired. The demo bundle ships at `policy/demo/policy.yaml` and its numbers are illustrative.
- Training and serving features differ in one case. `detectors.build_views` builds training features with `build_features` as it always has: a row whose entity id is missing or negative is filed under the first entity of that column, so that entity's counts include it. `features.batch_features` and the incremental engine leave such rows out of every group (`exclude_missing=True`). Some benchmark scenarios have rows with no referrer or no counterparty, so `build_views` keeps the legacy behaviour to leave the fk-bench numbers unchanged. A deployment that trains with `batch_features` and serves with the incremental engine has no such gap, and `check_parity` shows it.
- `Event`: event_id, event_time, account_id, device_id, ip_id, counterparty_id, counterparty_type, event_type, rail, amount, extra, and five optional context fields: related_event_id (the payment a refund, dispute, return or reversal refers to), status (approved, declined, reversed, pending or returned), available_time (when deposited funds become usable), currency and channel. All five default to none, so a table without them still validates. `event_type` is an open string; `EVENT_TYPES` lists the canonical names (purchase, auth, deposit, deposit_return, transfer, payout, refund, dispute, chargeback, reversal, account_open, beneficiary_add, payout_method_change, credential_change, credit_limit_change, onramp, offramp, wallet_transfer, ledger_entry, bank_balance_snapshot, status_change, verification, promo_claim, loan_application, screening_hit, and the simulator's own; a status_change or verification carries its detail in `extra`, for example previous_status and new_status, or method and outcome) and `COUNTERPARTY_TYPES` adds wallet, exchange and bank_account. It is the typed form of the simulator's column list and exports a JSON Schema for the API and for agents.
- Entity records that sit beside events: `EntityAttribute` (an identity attribute of an account, device or other entity, such as a phone, address, device, document number, registration id, employer id or payee, kept as a hash and never as raw personal data; equal hashes on two entities are a link, found by `shared_attribute_groups`), `AccountOpening` (an account, its signup time, product and attributes), `LedgerEntry` (a reconciliation entry from the books or from the bank, matched by reference) and `CreditLine` (limit and balance at a time). All four export a JSON Schema.
- `Score`: event_id, score, reasons, model_version, policy_version, latency.
- `EntityGraph` (`EntityGraph.as_of(events, t)`): node types are account, device, ip and counterparty (merchant, payee or payout method, taken from `counterparty_type`). An edge holds source account, target entity, type, first_seen, last_seen, n_events and amount_sum. It is built only from events strictly before `t`. Exports: plain arrays, `to_scipy()` (a CSR matrix), and `to_pyg()`, a PyTorch Geometric object when that package is installed.
- `GraphIndex` answers the same questions for every event of a stream at once, each from the events strictly before that event: `edge_stats` (earlier events, summed amount, first and last time on the event's own account-to-entity edge), `entity_accounts` and `account_entities` (neighbour lists, `Neighbourhood`, oldest link first), `entity_degree`, `account_degree`, `accounts_at` and `entities_at` (the second hop, at any node and time) and `snapshot(t)` (an `EntityGraph`). Link kinds are `device`, `ip`, `counterparty` or one counterparty node type. Queries are vectorised arrays, with no per-row Python objects. `GraphView` is a `GraphIndex` bound to a view's rows (`TrainView.graph`, `ScoreView.graph`); it carries no labels, and a train view's `cutoff` is the default time of its `snapshot`.
- The strictly-before rule holds for the graph and the histories alike: an event at the same time as the row asked about (a tie) is excluded, as is anything later. The training view's universe is the training frame, so it never sees a test-window event. The scoring view's universe is `task.stream`, the observable events of the whole world (`task.frame`, then the test frame, when a task has no stream), so a scored event sees the earlier events a feature store would see and nothing at or after its own time. `task.frame` is not used first because it carries `observed_label`.
- `SequenceView`: for each scored event, the last N events of the same entity (default: account, N = 64) that happened strictly before it, oldest first. `batch(positions, n)` returns a `SequenceBatch`: padded arrays of numeric fields, coded category fields, time gaps, age, a mask and the history event ids, padded on the left so the newest event is last. Padded arrays are built per call, so a large stream never holds a full rows-by-window array. It reads observable columns only and never holds a label.
- `ExperimentConfig` (YAML): dataset, split, detector and parameters, metrics, seeds.
- `ResultRecord` (JSON): metrics with confidence intervals, seeds, dataset checksum, code version, hardware. `fraudkernel bench run` writes one record per run; its deterministic part (everything except the `timing` block) is identical for the same config, code and libraries.

## Benchmark and leaderboard spec (fk-bench-v2)

- **Tracks.**
  - Simulator: four scenarios, ten seeds, late labels.
  - Open data: TabFormer, AMLworld, Sparkov, PaySim. All four are generated data, and every row is marked so.
  - ULB is the only real open card dataset. It covers 48 hours, so it appears only as the "48-hour trap" demonstration and is not ranked.
  - Own data: the same runner takes a team's own file through the column mapping the audit command uses. Those results stay local and never enter the public board.
- **Split.** Train before a cutoff, using only labels that had arrived by then. Leave a gap. Test on later events. Put whole fraud cases on one side of the split. Open datasets with no label-arrival time use a stated fixed delay, which the result records.
- **Metrics, each with a 95% interval.**
  - Recall at 0.1% and at 1% false-positive rate.
  - PR-AUC.
  - Dollar catch rate, and net dollars after review cost.
  - Drift degradation: the metric in the last test window divided by the metric in the first, with no retraining.
  - Reason codes: the share of alerts that carry them, and whether they stay the same under small input noise.
  - Median and p99 time to score one event, on a named reference machine.
  - Training time and memory.
- **No single combined score.** `fraudkernel leaderboard build` writes `leaderboard/LEADERBOARD.md` from the result files under `leaderboard/results/` and `research/papers/<id>/results/`, byte for byte the same for the same files (`--check` exits 1 when the committed file differs). Each benchmark version has its own section and each scenario its own table; rows sort by dollar recall, highest first, a missing value last, ties by detector, config and file path. A missing metric shows as a dash, never as zero. Every row shows its events, seeds, whether it ran the frozen spec, and `verified` (`yes` or `no` from the paper's `paper.yaml`, `reference` for a maintainer's run under `leaderboard/results/`). Timing sits in a separate table and is never ranked.
- **Submission.** A pull request with the paper folder and its result file. Automated checks run a small version. A row is marked verified only after a maintainer re-runs the full config. The board is rebuilt on every merge.

## Adding a paper in under ten minutes

1. `fraudkernel papers new <id> --paradigm tabular` copies `research/papers/_template/`.
2. Fill `paper.yaml` (title, authors, year, DOI, paradigm, data the paper used, production tradeoffs) and `CITATION.bib`.
3. Write `fit` and `score` in `detector.py`. The class is named `Detector`, registered with `@register("<id>")`, and `Detector.name` equals the folder name.
4. `fraudkernel papers check <id>` runs ten steps, each reported as pass, fail or skip: `files`, `meta` (paper.yaml validates and its id equals the folder name), `citation`, `text_scan` (no held word or banned dataset name), `source_scan` (no executable serialisation format such as pickle), `import`, `contract` (fit and score on a 20,000 event simulator world return one finite score per row), `determinism` (a second fresh detector scores identically), `save_load` (only json, txt, npz or safetensors files, and a loaded detector scores identically) and `speed` (the whole run takes under 60 seconds; `--time-limit` changes the budget). Exit 0 passes, 3 fails, 2 is a usage error; `--json` prints the report.
5. `fraudkernel bench run <config.yaml>` writes a result file (`experiments/smoke.yaml` is a small example). Run `fraudkernel leaderboard build`, add the paper's entry point to `research/papers/pyproject.toml`, and open the pull request.

Ten minutes holds when you wrap an existing model. A paper written from scratch takes longer.

Contribution rules:

- Write the detector from the paper. Never copy code that is GPL-licensed or has no licence.
- Use only datasets whose licence allows commercial use.
- Sign off every change with a `Signed-off-by` line (the Developer Certificate of Origin).

## Agent interface

- `llms.txt`: a short index of the repo for AI assistants.
- `AGENTS.md`: commands, gates and contracts.
- `--json` output and fixed exit codes on every command.
- `fraudkernel serve` starts the scoring API and operations screen; `fraudkernel replay --url URL` sends simulated events to a running API.
- JSON Schema export of every contract.
- An MCP server (MCP is the standard way AI assistants call tools) with ten tools: `score_event`, `score_agent_proposal`, `list_alerts`, `get_alert` (evidence rows and reason codes, structured data only), `label_alert`, `run_benchmark`, `stress_test_detector`, `get_leaderboard`, `list_detectors`, `describe_schema`.
  `fraudkernel mcp serve` binds loopback (127.0.0.1, localhost or ::1) by default, and any other `--host` is refused unless `FRAUDKERNEL_MCP_TOKEN` (16 characters or more) is set; with it every HTTP request must send `Authorization: Bearer <token>` (stdio needs no token). `run_benchmark` names a config inside `--experiments-dir` only (never a path), reads at most 64 KiB, and does not echo file contents in errors. Overrides are capped at 200000 events, 3 seeds and 4 scenarios, and an overridden run writes its own `<name>.override-<hash>.json` rather than replacing the full-spec result.
- One-command start: `docker compose up` brings up the API and the screen, and a replay job feeds simulator events so the screen shows live data at once.

## Security

- Secret scan on every push.
- Least-privilege workflows.
- `SECURITY.md` and `CODEOWNERS`.
- Dependency update bot.
- Code scanning.
- Supply-chain scorecard.
- Software bill of materials on every release.
- Workflows pinned to exact revisions.
- Vulnerability audit of dependencies.
- A test that fails on any pickle use.
- API key auth with rate caps and request-size caps.
- A pull-request checklist: leak-free, dataset licence, copied-code licence.
- `scripts/gate.sh` runs the gates locally.

## Tech stack

| Part | Choice | Note |
|---|---|---|
| Language | Python 3.10 to 3.13 | |
| Core libraries | numpy, pandas, pyarrow, scikit-learn, pydantic 2 | pydantic gives the typed schemas and the JSON Schema export |
| Models | `ml` extra: LightGBM. The paper hub (`fraudkernel-papers`) carries two extras: `papers-torch` (PyTorch, CPU build) and `papers-graph` (SciPy). `EntityGraph.to_pyg` works when PyTorch Geometric is installed, and is never required | Heavy libraries never enter the core install |
| Saved models | LightGBM text files, safetensors for network weights, JSON for settings | Never pickle |
| Reason codes | LightGBM's built-in per-feature contributions | No extra dependency; the `shap` library is an optional fallback |
| API | FastAPI with uvicorn (`serve` extra) | Typed requests come straight from the schemas |
| Storage | SQLite from the standard library | One file |
| Operations screen | Jinja templates and vendored htmx (one small script) | No build chain |
| Agent interface | The official `mcp` Python SDK (`mcp` extra, 2.x), over stdio and streamable HTTP | The HTTP adapter to the scoring API uses the standard library only |
| Config | YAML read by PyYAML, checked by pydantic | |
| Command line | argparse | |
| Container | `python:3.12-slim` base, non-root user, two compose services (api, replay) | |
| Build, docs, checks | hatchling, mkdocs-material, ruff, pyright, pytest, gitleaks, pip-audit | |
| Left out of the core on purpose | Kafka, Redis, Postgres, Hydra, pandera, any JavaScript toolchain | The core runs on one node with no other services |
