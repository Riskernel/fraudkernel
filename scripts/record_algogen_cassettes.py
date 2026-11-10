"""Record the Algogen™ recipe cassettes through the local subscription gateway (no paid key).

Needs ``ANTHROPIC_BASE_URL`` (the gateway) and ``ANTHROPIC_AUTH_TOKEN`` in the environment. Never prints
credentials. The gateway prepends a fixed preamble of about 490 tokens to each prompt; that is written
into each cassette's metadata. Usage: ``python scripts/record_algogen_cassettes.py [r1] [r2] [r3]``.
The held recipe is recorded only on request: ``python scripts/record_algogen_cassettes.py r4``
(record mode appends, so a bare run never touches ``r4``).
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
from fraudkernel.algogen.demo import CASSETTES, DEMO_CASES, RULE_PRECISION_FLOOR, demo_frame

NOTE = (
    "Recorded through a local subscription gateway; the gateway adds a fixed preamble of about 490 tokens "
    "to every request, so input token counts include it. Cost to the author: nothing beyond the subscription."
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


if __name__ == "__main__":
    args = sys.argv[1:]
    if "r4" in args:
        record_r4()
        args = [a for a in args if a != "r4"]
        if args:
            main(args)
    else:
        main(args or ["r1", "r2", "r3"])
