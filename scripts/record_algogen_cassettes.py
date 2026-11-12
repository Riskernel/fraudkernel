"""Record the Algogen recipe cassettes through the local subscription gateway (no paid key).

Needs ``ANTHROPIC_BASE_URL`` (the gateway) and ``ANTHROPIC_AUTH_TOKEN`` in the environment. Never prints
credentials. The gateway's default cloaking adds a preamble to each request (about 490 tokens by the author's
session note; the text was not captured); a note saying so is written into each cassette's metadata.
Usage: ``python scripts/record_algogen_cassettes.py [r1] [r2] [r3]``.
The held recipes are recorded only on request: ``python scripts/record_algogen_cassettes.py r4`` (or ``r5``, ``r6``).
Record mode appends, so a bare run never touches them.
"""

from __future__ import annotations

import os
import sys

from fraudkernel.algogen import (
    LLMClient,
    grid_feature_proposer,
    llm_feature_proposer,
    llm_proposer,
    propose_scenario,
    run_feature_guard,
    run_gate,
)
from fraudkernel.algogen.demo import CASSETTES, DEMO_CASES, DEMO_CATEGORY_NAMES, RULE_PRECISION_FLOOR, demo_frame

NOTE = (
    "Recorded through a local subscription gateway. Its default cloaking adds a preamble to every request, about 490 tokens "
    "by the author's session note; the text was not captured and the figure was not reproduced. The recorded input_tokens "
    "are the SDK's uncached count (2 per call), so they do not include it. Cost to the author: nothing beyond the subscription."
)


def client(kind: str) -> LLMClient:
    base = os.environ.get("ANTHROPIC_BASE_URL", "")
    if not base or not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        sys.exit("gateway env missing: set ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN")
    path = CASSETTES[kind]
    c = LLMClient(cassette=path, mode="record", base_url=base, max_usd=1.0)
    c.cassette.meta.note = NOTE  # type: ignore[union-attr]
    return c


def main(which: list[str]) -> None:
    df = demo_frame()
    if "r1" in which:
        c = client("r1")
        run_gate(df, {"llm": llm_proposer(c)}, precision_floor=RULE_PRECISION_FLOOR)
        print("r1 recorded", c.calls, "calls, notional $", round(c.spent_usd, 4))
    if "r2" in which:
        c = client("r2")
        run_feature_guard(df, {"llm": llm_feature_proposer(c), "grid": grid_feature_proposer})
        print("r2 recorded", c.calls, "calls, notional $", round(c.spent_usd, 4))
    if "r3" in which:
        c = client("r3")
        for text in DEMO_CASES.values():
            propose_scenario(c, text)
        print("r3 recorded", c.calls, "calls, notional $", round(c.spent_usd, 4))


def record_r4() -> None:
    """Record the R4 scoring calls. Arm (b) reads its rules from the R1 cassette in replay mode."""
    from fraudkernel.algogen.r4 import R4Config, run_r4

    scorer = client("r4")
    report = run_r4(demo_frame(), scorer, LLMClient.replay(CASSETTES["r1"]), R4Config(precision_floor=RULE_PRECISION_FLOOR))
    print("r4 recorded", scorer.calls, "calls, notional $", round(scorer.spent_usd, 4), report.notes)


def record_r5() -> None:
    """Record the R5 narrative calls: one per flagged case."""
    from fraudkernel.algogen.r5 import R5Config, llm_narrator, run_r5

    c = client("r5")
    report = run_r5(demo_frame(), {"llm": llm_narrator(c)}, R5Config(), category_names=DEMO_CATEGORY_NAMES)
    print("r5 recorded", c.calls, "calls, notional $", round(c.spent_usd, 4), report.cases)


def record_r6() -> None:
    """Record the R6 proposal calls: one per scenario. No retry; a bad answer is recorded as it came."""
    from fraudkernel.algogen.r6 import R6Config, llm_variant_proposer, run_r6

    c = client("r6")
    report = run_r6({"llm": llm_variant_proposer(c)}, R6Config())
    print("r6 recorded", c.calls, "calls, notional $", round(c.spent_usd, 4), len(report.results), "rendered")


if __name__ == "__main__":
    args = sys.argv[1:]
    held = {"r4": record_r4, "r5": record_r5, "r6": record_r6}
    for name, fn in held.items():
        if name in args:
            fn()
    args = [a for a in args if a not in held]
    if args or not any(a in held for a in sys.argv[1:]):
        main(args or ["r1", "r2", "r3"])
