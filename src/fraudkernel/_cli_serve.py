"""CLI commands for the scoring service: ``fraudkernel serve`` and ``fraudkernel replay``.

The API key is read only from the environment (``FRAUDKERNEL_API_KEY``, comma-separated for several), never from a flag, so
it stays out of shell history and process listings. Exit codes: 0 done, 2 usage or configuration error, 3 runtime failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["KEY_ENV", "register_serve_commands"]

KEY_ENV = "FRAUDKERNEL_API_KEY"
MIN_KEY_LENGTH = 16  # kept equal to fraudkernel.serve.app.MIN_KEY_LENGTH (a test pins this)


def register_serve_commands(sub: Any) -> None:
    """Add ``serve`` and ``replay`` to the CLI's subparser group."""
    s = sub.add_parser("serve", help="run the scoring service and operations screen (needs the serve extra)")
    s.add_argument(
        "--host", default="127.0.0.1", help="address to bind (default %(default)s; use 0.0.0.0 only inside a container)"
    )
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--db", default=":memory:", help="SQLite file for alerts (default: in memory)")
    s.add_argument("--log", default=None, help="decision log file, one JSON object per line (default: none)")
    s.add_argument(
        "--model",
        default=None,
        help="directory of a saved scorer; if it does not exist yet the demo scorer is fitted and saved there",
    )
    s.add_argument("--scenario", default="cnp_card_testing", help="simulated world the demo scorer is fitted on")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n-events", type=int, default=20_000)
    s.add_argument("--threshold", type=float, default=None, help="alert threshold (default: flag the top 1%% of training scores)")
    s.add_argument(
        "--policy",
        default=None,
        help="optional policy bundle YAML file or directory (wires reason-code mapping and recommended actions)",
    )
    s.add_argument(
        "--use-labels",
        action="store_true",
        help="enable trailing *_known_fraud features updated live from alert verdicts",
    )
    s.add_argument("--max-body-bytes", type=int, default=65_536)
    s.add_argument("--rate-limit", type=int, default=600, help="requests per minute per key")
    s.set_defaults(handler=_serve)
    r = sub.add_parser("replay", help="stream a simulated world through a running service")
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--scenario", default="cnp_card_testing")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--n-events", type=int, default=2000, help="size of the simulated world (at least 1000)")
    r.add_argument("--limit", type=int, default=None, help="send only the first N events")
    r.add_argument("--rate", type=float, default=None, help="events per second (default: as fast as the service allows)")
    r.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the service to become healthy")
    r.add_argument("--json", action="store_true", help="print the summary as JSON")
    r.set_defaults(handler=_replay)


def _keys() -> list[str] | None:
    raw = os.environ.get(KEY_ENV, "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    return keys or None


def _need_key() -> list[str] | None:
    keys = _keys()
    if keys is None:
        print(
            f"fraudkernel: set {KEY_ENV} in the environment (at least {MIN_KEY_LENGTH} characters); there is no default key",
            file=sys.stderr,
        )
        return None
    if any(len(k) < MIN_KEY_LENGTH for k in keys):
        print(f"fraudkernel: every key in {KEY_ENV} must be at least {MIN_KEY_LENGTH} characters", file=sys.stderr)
        return None
    return keys


def _serve(args: argparse.Namespace) -> int:
    keys = _need_key()
    if keys is None:
        return 2
    try:
        from .policy import PolicyBundle, PolicyError, load_policy

        policy: PolicyBundle | None = None
        if args.policy is not None:
            try:
                policy = load_policy(args.policy)
            except PolicyError as exc:
                print(f"fraudkernel serve: {exc}", file=sys.stderr)
                return 2

        import uvicorn

        from .serve import DecisionLog, DecisionService, DetectorScorer, create_app, fit_demo_scorer
        from .serve.store import AlertStore

        model = None if args.model is None else Path(args.model)
        if model is not None and (model / "serve.json").exists():
            scorer = DetectorScorer.load(model)
            if policy is not None:
                scorer.policy = policy
                if scorer.policy_version is None:
                    scorer.policy_version = policy.version
        else:
            scorer = fit_demo_scorer(args.scenario, args.seed, args.n_events, use_labels=args.use_labels, policy=policy)
            if model is not None:
                scorer.save(model)
        service = DecisionService(
            scorer,
            store=AlertStore(args.db),
            decision_log=DecisionLog(args.log),
            alert_threshold=args.threshold,
            policy=policy,
        )
        app = create_app(
            scorer, api_keys=keys, service=service, max_body_bytes=args.max_body_bytes, rate_limit_per_minute=args.rate_limit
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except ImportError as exc:
        print(f"fraudkernel serve: {exc}; install the extra with: pip install 'fraudkernel[serve]'", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"fraudkernel serve: {exc}", file=sys.stderr)
        return 3
    return 0


def _replay(args: argparse.Namespace) -> int:
    keys = _need_key()
    if keys is None:
        return 2
    if args.n_events < 1000:
        print("fraudkernel replay: --n-events must be at least 1000", file=sys.stderr)
        return 2
    try:
        import httpx

        from .serve.replay import ReplayError, replay, simulated_payloads, wait_healthy

        with httpx.Client(base_url=args.url, timeout=30.0) as client:
            wait_healthy(client, args.wait)
            summary = replay(
                client,
                simulated_payloads(args.scenario, args.seed, args.n_events, limit=args.limit),
                api_key=keys[0],
                rate_per_second=args.rate,
            )
    except ImportError as exc:
        print(f"fraudkernel replay: {exc}; install the extra with: pip install 'fraudkernel[serve]'", file=sys.stderr)
        return 3
    except (ReplayError, OSError, ValueError, RuntimeError) as exc:
        print(f"fraudkernel replay: {exc}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"sent {summary.sent} events in {summary.elapsed_s:.1f} s; alerts: {summary.alerts}")
    return 0
