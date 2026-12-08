"""The MCP tools that need no scoring API: detector catalogue, schemas, benchmark runs and the leaderboard."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ..schema import STAT_METRICS, ExperimentConfig, ResultRecord, SchemaError, json_schemas

__all__ = [
    "MAX_CONFIG_BYTES",
    "MAX_OVERRIDE_EVENTS",
    "MAX_OVERRIDE_SCENARIOS",
    "MAX_OVERRIDE_SEEDS",
    "MAX_STRESS_EVENTS",
    "LocalOps",
    "OpsError",
]

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
_YAML = (".yaml", ".yml")
MAX_CONFIG_BYTES = 64 * 1024  # an experiment config is a few dozen lines; anything larger is refused unread
# An assistant may override a config to try something small. These caps keep such a run to minutes on one worker; the frozen
# spec (four scenarios, ten seeds, two million events) is reached only through a config file the operator put in the folder.
MAX_OVERRIDE_EVENTS = 200_000
MAX_OVERRIDE_SEEDS = 3
MAX_OVERRIDE_SCENARIOS = 4
MAX_STRESS_EVENTS = 50_000


class OpsError(Exception):
    """A request the local tools refuse: unknown name, bad config, a result file name that is not safe."""


class LocalOps:
    """Runs in the MCP server's own process. Folders default to the ones the `fraudkernel bench run` command uses.

    Only configs that live inside `experiments_dir` run (after symlinks are resolved), an error never repeats what a file
    contains, and a run with overrides writes to its own result file, never over a full-spec result.
    """

    def __init__(self, results_dir: str | Path = "leaderboard/results", experiments_dir: str | Path = "experiments") -> None:
        self.results_dir = Path(results_dir)
        self.experiments_dir = Path(experiments_dir)

    def list_detectors(self) -> dict[str, Any]:
        from ..detectors import list_detectors

        rows = json.loads(json.dumps(list_detectors(), default=str))
        return {"detectors": rows, "count": len(rows)}

    def describe_schema(self, name: str | None = None) -> dict[str, Any]:
        schemas = json_schemas()
        if name is None:
            return {"names": sorted(schemas), "schemas": {k: (v.get("description") or "").strip() for k, v in schemas.items()}}
        if name not in schemas:
            raise OpsError(f"unknown contract {name!r}; choose from {sorted(schemas)}")
        return {"name": name, "json_schema": schemas[name]}

    def resolve_config(self, config: str) -> Path:
        """The real path of an experiment config: a name in the experiments folder (`smoke` finds `smoke.yaml`), or a path
        that, once symlinks are resolved, is a YAML file inside that folder. Anything else is refused with one message."""
        root = self.experiments_dir.resolve()
        refs: list[Path] = []
        if _SAFE_NAME.match(config):
            refs = [root / config] if config.endswith(_YAML) else [root / f"{config}{ext}" for ext in _YAML]
        elif config.endswith(_YAML):
            refs = [Path(config)]
        for ref in refs:
            try:
                real = ref.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if real.is_file() and real.suffix in _YAML and real.is_relative_to(root):
                return real
        known = sorted(p.stem for p in root.glob("*.y*ml") if p.resolve().is_relative_to(root)) if root.is_dir() else []
        raise OpsError(f"no experiment config {config!r}; known configs: {known}")

    def _load_config(self, path: Path) -> ExperimentConfig:
        """Read and validate a config without ever putting its text or values into an error."""
        if path.stat().st_size > MAX_CONFIG_BYTES:
            raise OpsError(f"experiment config {path.name} is too large (the limit is {MAX_CONFIG_BYTES} bytes)")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f" near line {mark.line + 1}" if mark is not None else ""
            raise OpsError(f"SchemaError: {path.name} is not valid YAML{where}") from None
        except UnicodeDecodeError:
            raise OpsError(f"SchemaError: {path.name} is not valid UTF-8 text") from None
        if not isinstance(data, dict):
            raise OpsError(f"SchemaError: {path.name} must be a mapping of settings")
        try:
            return ExperimentConfig.model_validate(data)
        except ValidationError as exc:
            # field paths and the validator's own wording only: no input values, no key names for unknown keys
            found = [
                ".".join(str(p) for p in e["loc"]) if e["type"] != "extra_forbidden" else "an unknown setting"
                for e in exc.errors(include_input=False, include_url=False, include_context=False)
            ]
            raise OpsError(
                f"ValidationError: {path.name} is not a valid experiment config; problems at: {sorted(set(found))[:10]}"
            ) from None

    @staticmethod
    def _check_overrides(scenarios: list[str] | None, seeds: list[int] | None, n_events: int | None) -> None:
        """Refuse empty, falsy or oversized overrides before anything runs (the runner would silently ignore falsy ones)."""
        if scenarios is not None and not (1 <= len(scenarios) <= MAX_OVERRIDE_SCENARIOS):
            raise OpsError(f"scenarios must list 1 to {MAX_OVERRIDE_SCENARIOS} names")
        if seeds is not None:
            if not (1 <= len(seeds) <= MAX_OVERRIDE_SEEDS):
                raise OpsError(f"seeds must list 1 to {MAX_OVERRIDE_SEEDS} integers")
            if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 or s > 2**31 - 1 for s in seeds):
                raise OpsError("seeds must be integers from 0 to 2147483647")
        if n_events is not None and not (1 <= n_events <= MAX_OVERRIDE_EVENTS):
            raise OpsError(f"n_events must be from 1 to {MAX_OVERRIDE_EVENTS} when it overrides a config")

    def _result_path(self, name: str, scenarios: list[str] | None, seeds: list[int] | None, n_events: int | None) -> Path:
        """`<name>.json` for a run of the config as written; an overridden run gets `<name>.override-<hash>.json`."""
        if scenarios is None and seeds is None and n_events is None:
            return self.results_dir / f"{name}.json"
        key = json.dumps({"scenarios": scenarios, "seeds": seeds, "n_events": n_events}, sort_keys=True)
        return self.results_dir / f"{name}.override-{hashlib.sha256(key.encode()).hexdigest()[:10]}.json"

    def run_benchmark(
        self,
        config: str,
        scenarios: list[str] | None = None,
        seeds: list[int] | None = None,
        n_events: int | None = None,
    ) -> dict[str, Any]:
        """Run an experiment config on one worker and write its result file into the results folder.

        A run with overrides writes `<name>.override-<hash>.json`, so it never replaces the result of the config as written.
        A result that is not full spec never replaces a stored full-spec result of the same name. Returns the summary.
        """
        from ..bench.runner import run_config
        from ..detectors import LeakageError

        self._check_overrides(scenarios, seeds, n_events)
        path = self.resolve_config(config)
        try:
            cfg = self._load_config(path)
            if not _SAFE_NAME.match(cfg.name):
                raise OpsError("the config's name is not a safe file name (letters, digits, '.', '_' and '-' only)")
            rec = run_config(cfg, scenarios=scenarios, seeds=seeds, n_events=n_events, workers=1)
        except LeakageError as exc:
            raise OpsError(f"LeakageError: {exc}") from exc
        except ValueError as exc:  # SchemaError from the runner, or a validation error on the overridden config
            if isinstance(exc, ValidationError):
                raise OpsError("ValidationError: the overrides make the config invalid") from None
            kind = "SchemaError" if isinstance(exc, SchemaError) else type(exc).__name__
            raise OpsError(f"{kind}: {exc}") from exc
        out = self._result_path(rec.config_name, scenarios, seeds, n_events)
        if not rec.dataset.full_spec and _is_full_spec_file(out):
            raise OpsError(f"{out.name} holds a full-spec result and this run is not full spec; not overwriting it")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rec.to_json(), encoding="utf-8")
        return {
            "out": str(out),
            "benchmark": rec.benchmark,
            "config_name": rec.config_name,
            "detector": rec.detector.name,
            "full_spec": rec.dataset.full_spec,
            "tasks": len(rec.rows),
            "summary": json.loads(json.dumps({sc: {m: v.model_dump() for m, v in ms.items()} for sc, ms in rec.summary.items()})),
        }

    def stress_test_detector(
        self,
        detector: str,
        scenario: str = "cnp_card_testing",
        *,
        seed: int = 0,
        n_events: int = 10_000,
        budget: float = 0.01,
        attacks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run synthetic evasion stress-tests against a registered detector (capped at ``MAX_STRESS_EVENTS``)."""
        if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= 2**31 - 1):
            raise OpsError("seed must be an integer from 0 to 2147483647")
        if isinstance(n_events, bool) or not isinstance(n_events, int) or not (1000 <= n_events <= MAX_STRESS_EVENTS):
            raise OpsError(f"n_events must be an integer from 1000 to {MAX_STRESS_EVENTS}")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not (0.0 < float(budget) <= 1.0):
            raise OpsError("budget must be in (0, 1]")

        from ..bench.stress import ATTACK_NAMES, evasion_stress_test

        if attacks is not None:
            if not attacks:
                raise OpsError(f"attacks must list at least one transform from {list(ATTACK_NAMES)}")
            bad = [a for a in attacks if a not in ATTACK_NAMES]
            if bad:
                raise OpsError(f"unknown attack(s) {bad}; choose from {list(ATTACK_NAMES)}")
        try:
            report = evasion_stress_test(
                detector,
                scenario,
                seed=seed,
                attacks=attacks,
                budget=float(budget),
                n_events=n_events,
            )
        except (KeyError, ValueError) as exc:
            raise OpsError(str(exc)) from exc
        return json.loads(json.dumps(report.to_dict(), default=str))

    def get_leaderboard(
        self, benchmark: str = "fk-bench-v2", metric: str = "pr_auc", full_spec_only: bool = False, limit: int = 20
    ) -> dict[str, Any]:
        """Rank the result files in the results folder by one metric (mean over scenarios, higher is better)."""
        if metric not in STAT_METRICS:
            raise OpsError(f"metric {metric!r} is not ranked; choose from {list(STAT_METRICS)}")
        rows: list[dict[str, Any]] = []
        skipped: list[str] = []
        files = sorted(self.results_dir.glob("*.json")) if self.results_dir.is_dir() else []
        for f in files:
            try:
                rec = ResultRecord.model_validate_json(f.read_text(encoding="utf-8"))
            except ValueError:
                skipped.append(f.name)
                continue
            if rec.benchmark != benchmark or (full_spec_only and not rec.dataset.full_spec):
                continue
            means = _mean_over_scenarios(rec)
            if means.get(metric) is None:
                continue
            rows.append(
                {
                    "config_name": rec.config_name,
                    "detector": rec.detector.name,
                    "detector_version": rec.detector.version,
                    "benchmark": rec.benchmark,
                    "full_spec": rec.dataset.full_spec,
                    "scenarios": list(rec.summary),
                    "metric": metric,
                    "value": means[metric],
                    "metrics": means,
                    "file": f.name,
                }
            )
        rows.sort(key=lambda r: (-r["value"], r["config_name"]))
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        return {
            "benchmark": benchmark,
            "metric": metric,
            "results_dir": str(self.results_dir),
            "entries": rows[: max(0, limit)],
            "count": len(rows),
            "skipped": skipped,
        }


def _is_full_spec_file(path: Path) -> bool:
    """True when `path` exists and holds a result record of the full frozen spec."""
    if not path.is_file():
        return False
    try:
        return ResultRecord.model_validate_json(path.read_text(encoding="utf-8")).dataset.full_spec
    except ValueError:
        return False


def _mean_over_scenarios(rec: ResultRecord) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    names = {m for ms in rec.summary.values() for m in ms}
    for m in sorted(names):
        vals = [v for v in (ms[m].mean for ms in rec.summary.values() if m in ms) if v is not None]
        out[m] = round(sum(vals) / len(vals), 6) if vals else None
    return out
