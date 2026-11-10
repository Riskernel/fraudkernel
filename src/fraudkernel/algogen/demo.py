"""Fixed inputs shared by the three recipe notebooks and the cassette recorder.

A cassette matches on the exact prompt, so the data and settings that shape the prompt live in one
place. Change a value here and the cassettes must be re-recorded (``scripts/record_algogen_cassettes.py``).
"""

from __future__ import annotations

import pandas as pd

from fraudkernel.sim import make
from fraudkernel.sim.scenarios.cnp import CATEGORIES

from . import CASSETTE_DIR

DEMO_SCENARIO = "cnp_card_testing"
DEMO_SEED = 0
DEMO_N_EVENTS = 60_000
RULE_PRECISION_FLOOR = 0.20
CASSETTES = {
    "r1": CASSETTE_DIR / "r1_rules.json",
    "r2": CASSETTE_DIR / "r2_features.json",
    "r3": CASSETTE_DIR / "r3_scenarios.json",
    "r4": CASSETTE_DIR / "r4_scores.json",  # class (c), held: the scoring arm of R4
    "r5": CASSETTE_DIR / "r5_narratives.json",  # class (c), held
    "r6": CASSETTE_DIR / "r6_variants.json",  # class (c), held
}
# Merchant category names for the card scenario, in the order of the integer codes in the ``category`` column.
DEMO_CATEGORY_NAMES = tuple(CATEGORIES)

# Invented for the demonstration. They describe typical public patterns in general words; they are
# not a real case and carry no figures.
DEMO_CASES: dict[str, str] = {
    "phone_scam": (
        "A regional bank warns that customers are being phoned by people posing as its fraud team. Callers talk "
        "victims into sending instant payments to a 'safe account'. The money does not stay: within hours it is "
        "split and forwarded through several newly opened accounts before being cashed out. Victims usually "
        "report within a day or two, but the accounts used as stepping stones are rarely reported at all."
    ),
    "donation_testing": (
        "A charity's online donation page is being hit by automated card checking. Bots submit large numbers of "
        "tiny donations with stolen card numbers to find out which ones work, then the working cards are sold "
        "on. Card owners notice the odd small charges only when they read their statements, so reports trickle "
        "in over weeks."
    ),
}


def demo_frame() -> pd.DataFrame:
    """The event table every recipe demo runs on."""
    return make(DEMO_SCENARIO, seed=DEMO_SEED, n_events=DEMO_N_EVENTS)
