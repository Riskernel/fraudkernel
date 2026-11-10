"""Registry of the Algogen™ recipes that ship in fraudkernel (used by ``fraudkernel recipes``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    """One shipped recipe: what the model proposes, what the code decides, and where to start."""

    id: str
    title: str
    model_proposes: str
    code_decides: str
    entry_point: str
    notebook: str


RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "R1", "Rule proposer + honest backtest gate",
        "fraud rules in a closed typed grammar",
        "forbidden-field screen, time split with label maturity, fixed precision floor under Holm/BH with Wilson bounds",
        "fraudkernel.algogen.run_gate", "notebooks/algogen_r1_rule_proposer.ipynb",
    ),
    Recipe(
        "R2", "Feature proposer + leakage guard",
        "point-in-time aggregate features as typed specs",
        "point-in-time proof by rewriting the future and the labels, then a lift interval above zero",
        "fraudkernel.algogen.run_feature_guard", "notebooks/algogen_r2_feature_proposer.ipynb",
    ),
    Recipe(
        "R3", "News case to scenario",
        "a scenario config from a public case write-up",
        "scenario exists, parameters inside documented ranges, realism guards on the rendered world",
        "fraudkernel.algogen.render_case", "notebooks/algogen_r3_case_to_scenario.ipynb",
    ),
)  # fmt: skip


def list_recipes() -> list[Recipe]:
    """The recipes available in this release."""
    return list(RECIPES)
