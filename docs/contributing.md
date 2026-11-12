# Contributing

Small, well-tested changes are the easiest to merge. The short rules file is
[CONTRIBUTING.md](https://github.com/Riskernel/fraudkernel/blob/main/CONTRIBUTING.md); this page adds how to extend each part of
the lab.

## Setup and checks

```bash
git clone https://github.com/Riskernel/fraudkernel && cd fraudkernel
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,ml,viz]'
pytest
ruff check .
mkdocs build --strict
```

CI also executes the notebooks, builds a wheel and installs it in a clean environment, and runs a secret scan.

## Ground rules

- **Seeded and deterministic.** Same seed, same data. No global random state.
- **Vectorized.** numpy and pandas operations, not Python loops over events.
- **Core dependencies stay small:** numpy, pandas, pyarrow, scikit-learn. Anything else is an optional extra.
- **No unbacked numbers.** Every number in the docs or a notebook comes from a run output in this repository or a cited
  public source. Simulator defaults are cited or labelled "illustrative".
- **Never tune the simulator to make a headline bigger.** If a result is weaker than hoped, the text changes, not the data.
- **Standard published methods only.** Cite the paper or documentation for anything non-obvious. Do not contribute material
  from an employer or any confidential source.
- **Adversarial content** is framed as "evade a detector on synthetic data", never as guidance for real fraud.
- A test for every behaviour you add or fix.

## Add a scenario

1. Write the generator in `src/fraudkernel/sim/scenarios/` and register it in `SCENARIOS`.
2. Keep the shared column layout. A column that does not apply holds `-1`, `0` or `none`.
3. Set every default for plausibility and document it in the [design notes](design.md) before any notebook runs, marked as
   cited or illustrative.
4. Make sure no single raw signal separates fraud from honest events; the realism test enforces it.
5. Add a diagram to [Scenarios](scenarios.md) and tests for determinism and shape.

## Add a case

Use the case request issue form first so the sources are agreed. A case notebook has the pattern in words with sources, a
scenario, an honest-split backtest, the shared chart style (`fraudkernel.viz`) and a box saying what it does not prove. It must
run in under three minutes on free Colab with no key. Facts come only from the cited sources.

## Add a recipe

Each Algogen recipe has a proposer, deterministic judges and a notebook that replays a recorded response. Judges must be code, every
proposer is judged by the same code on the same held-out window, the notebook must say exactly what each proposer sees
(for example labelled rows versus a summary), and it must say what it does not prove. Recipes that do not fit that shape
are better as a separate package. See [Algogen recipes](algogen.md).

## Docs and identity

Docs live in `docs/`. The colour and type system has one source, `fraudkernel.viz.PALETTE`; run
`python scripts/build_identity.py` after changing it and commit the regenerated files. `scripts/build_identity.py --check`
fails if they drift.

## Brand wording

Algogen is the name of a field, used as a method or category term. "Algogen recipes", "the Algogen pattern", "an Algogen"
and "built on Algogens" are all fine. Never add a ™ or ® sign, and never use Algogen as the name of a product, a company
or an API. Use the word only inside explanatory sentences: never as a badge, tagline, logo line, feature-chip label or
"Powered by" style label, because a label like that reads as a separate technology brand. The product brand is
Riskernel, and it carries no ™ either.

## Licensing

By contributing you agree your code is released under the MIT License and your prose under CC BY 4.0.

Open tasks are on the [good first issues](good_first_issues.md) page.
