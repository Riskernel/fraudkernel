"""Record the Algogen recipe cassettes through the local subscription gateway (no paid key).

Needs ``ANTHROPIC_BASE_URL`` (the gateway) and ``ANTHROPIC_AUTH_TOKEN`` in the environment. Never prints
credentials. The gateway's default cloaking adds a preamble to each request (about 490 tokens by the author's
session note; the text was not captured); a note saying so is written into each cassette's metadata.
Usage: ``python scripts/record_algogen_cassettes.py [r1] [r2] [r3]``.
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


if __name__ == "__main__":
    main(sys.argv[1:] or ["r1", "r2", "r3"])
