"""The MCP server: ten tools over the scoring API and the local benchmark folders (needs the `mcp` extra)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ValidationError

try:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp_types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - exercised by the CLI, which prints the install hint
    raise ImportError('the MCP server needs the optional extra: pip install "fraudkernel[mcp]"') from exc

from ..schema import AgentTelemetryContext, AgentToolProposal, proposal_to_event
from .client import ServeClient, ServeError
from .local import LocalOps, OpsError

__all__ = ["build_server"]

INSTRUCTIONS = (
    "fraudkernel tools for fraud scoring, autonomous agent risk scoring, evasion stress-testing, and benchmarking on "
    "synthetic data. score_event and score_agent_proposal score one event or agent tool call and may queue an alert; "
    "list_alerts and get_alert show the review queue with reason codes and evidence rows; label_alert records a verdict. "
    "list_detectors, describe_schema, run_benchmark, stress_test_detector and get_leaderboard work without the scoring API. "
    "All results are structured JSON."
)

_READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
# A benchmark run writes (and can replace) a result file, so a client should treat it as destructive.
_RUN = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


def build_server(client: ServeClient, ops: LocalOps | None = None, *, name: str = "fraudkernel") -> MCPServer:
    """Build the server. `client` reaches the scoring API; `ops` runs the local tools (default folders if omitted)."""
    ops = ops or LocalOps()
    server = MCPServer(name, instructions=INSTRUCTIONS)

    def guard(fn: Any, *a: Any, **kw: Any) -> dict[str, Any]:
        try:
            return fn(*a, **kw)
        except ServeError as exc:
            raise ToolError(f"the scoring API answered {exc.status}: {exc.message}" if exc.status else exc.message) from exc
        except OpsError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=_WRITE)
    def score_event(event: dict[str, Any], detector: str | None = None) -> dict[str, Any]:
        """Score one event. `event` follows the Event schema (see describe_schema "Event"): event_id, event_time, account_id,
        event_type, rail and amount are required. Returns the score (higher is riskier), reason codes and the model version;
        a backend that queues alerts also returns an alert_id (the demo backend does; the HTTP scoring API does not, so find
        its alerts with list_alerts). `detector` names a registered detector (see list_detectors); the HTTP scoring API
        accepts none."""
        return guard(client.score_event, event, detector=detector)

    @server.tool(annotations=_WRITE)
    def score_agent_proposal(
        proposal: dict[str, Any],
        telemetry: dict[str, Any] | None = None,
        detector: str | None = None,
    ) -> dict[str, Any]:
        """Score a structured autonomous financial agent tool proposal (compatible with `guardkernel` ToolProposal).

        Projects `proposal` and optional `telemetry` deterministically onto a fraudkernel `Event` and scores it through
        the active backend, returning `score`, exact 4-decimal `risk_score`, `signals`, `reason_codes`, and `reasons`.
        """

        def _run() -> dict[str, Any]:
            try:
                prop = AgentToolProposal.from_wire(proposal)
                tel = None if telemetry is None else AgentTelemetryContext.from_wire(telemetry)
                ev = proposal_to_event(prop, tel)
            except (ValidationError, TypeError, ValueError) as exc:
                raise OpsError(f"invalid agent proposal: {exc}") from exc
            raw = client.score_event(ev.model_dump(mode="json"), detector=detector)
            score_val = float(min(1.0, max(0.0, float(raw["score"]))))
            reasons = list(raw.get("reasons") or [])
            reason_codes = [str(r["code"]) for r in reasons if isinstance(r, dict) and r.get("code")]
            signals: list[str] = []
            for code in reason_codes:
                if code not in signals:
                    signals.append(code)
            if tel is not None:
                if tel.account_ato_risk >= 0.70 and "HIGH_ACCOUNT_ATO_RISK" not in signals:
                    signals.append("HIGH_ACCOUNT_ATO_RISK")
                if tel.payee_sanctioned and "SANCTIONED_PAYEE_SIGNAL" not in signals:
                    signals.append("SANCTIONED_PAYEE_SIGNAL")
            out: dict[str, Any] = {
                "event_id": raw["event_id"],
                "score": score_val,
                "risk_score": f"{score_val:.4f}",
                "signals": signals,
                "reason_codes": reason_codes,
                "reasons": reasons,
                "model_version": raw.get("model_version", ""),
                "policy_version": raw.get("policy_version"),
                "provider": "fraudkernel",
            }
            if "alert_id" in raw:
                out["alert_id"] = raw["alert_id"]
            return out

        return guard(_run)

    @server.tool(annotations=_READ)
    def list_alerts(
        status: Literal["open", "labeled", "all"] = "open", limit: int = 20, min_score: float | None = None
    ) -> dict[str, Any]:
        """List alerts, riskiest first. `status` filters by review state; `limit` caps the rows (1 to 200)."""
        return guard(client.list_alerts, status=status, limit=max(1, min(int(limit), 200)), min_score=min_score)

    @server.tool(annotations=_READ)
    def get_alert(alert_id: str) -> dict[str, Any]:
        """One alert with its reason codes (code, feature, contribution). The demo backend adds evidence rows; the HTTP scoring
        API returns the alert as it stores it. Structured data only."""
        return guard(client.get_alert, alert_id)

    @server.tool(annotations=_WRITE)
    def label_alert(alert_id: str, label: Literal["fraud", "legit"], note: str = "") -> dict[str, Any]:
        """Record the review verdict for an alert: fraud or legit. The note is kept by the demo backend only; the HTTP scoring
        API stores the verdict without it."""
        return guard(client.label_alert, alert_id, label, note)

    @server.tool(annotations=_RUN)
    def run_benchmark(
        config: str, scenarios: list[str] | None = None, seeds: list[int] | None = None, n_events: int | None = None
    ) -> dict[str, Any]:
        """Run an experiment config on one worker and write its result file into the leaderboard folder. `config` is the name
        of a config in the experiments folder, such as "smoke"; paths and files outside that folder are refused.
        `scenarios` (1 to 4 names), `seeds` (1 to 3 integers) and `n_events` (up to 200000) override the config; a run with
        an override writes its own result file (never over the config's own result), and is not comparable with the frozen
        spec (the result says full_spec false). Can take minutes."""
        return guard(ops.run_benchmark, config, scenarios, seeds, n_events)

    @server.tool(annotations=_READ)
    def stress_test_detector(
        detector: str,
        scenario: str = "cnp_card_testing",
        seed: int = 0,
        n_events: int = 10_000,
        budget: float = 0.01,
        attacks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Stress-test a registered detector against synthetic evasion transforms (smurfing_split, entity_rotation,
        amount_mimicry, velocity_pacing, label_delay_shock). Capped at 50,000 events and writes nothing to disk."""
        return guard(
            ops.stress_test_detector,
            detector,
            scenario,
            seed=seed,
            n_events=n_events,
            budget=budget,
            attacks=attacks,
        )

    @server.tool(annotations=_READ)
    def get_leaderboard(
        benchmark: Literal["fk-bench-v1", "fk-bench-v2"] = "fk-bench-v2",
        metric: str = "pr_auc",
        full_spec_only: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Rank the stored benchmark results by one metric (mean over scenarios, higher is better). Set full_spec_only to keep
        only runs of the full frozen spec."""
        return guard(ops.get_leaderboard, benchmark, metric, full_spec_only, limit)

    @server.tool(annotations=_READ)
    def list_detectors() -> dict[str, Any]:
        """The registered detectors: name, paradigm and which views each requires."""
        return guard(ops.list_detectors)

    @server.tool(annotations=_READ)
    def describe_schema(name: str | None = None) -> dict[str, Any]:
        """The JSON Schema of one contract (Event, Score, ReasonCode, Requirements, ExperimentConfig and others), or, with no
        name, the list of contract names with a one-line description each."""
        return guard(ops.describe_schema, name)

    return server
