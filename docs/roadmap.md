# Roadmap

What we plan to build next in the open lab. Items are intentions, not promises, and the order can change. Most can be picked
up by a contributor; see [Contributing](contributing.md).

## Now

- More scenarios: the six in [Scenarios](scenarios.md) are the base. Next candidates are check deposit fraud, synthetic
  identity onboarding and gift card draining.
- More cases: each new case follows [the case notebook shape](cases.md#add-a-case).
- Better audit report: more panels for `fraudkernel audit`, driven by what people ask for.

## Next

- Loaders for open-licensed public datasets (ULB creditcard, PaySim, Sparkov, TabFormer, AMLworld, gen-fraud-graph), downloaded
  from source and never redistributed, so the audit and the honest split work on them out of the box.
- Rolling and expanding-window backtests as first-class report panels.
- Docs translations, starting with the glossary.

## Later

- More Algogen™ recipes that keep the same shape: a proposer suggests, deterministic code decides. New recipes are only added
  when the judges are plain code anyone can read.
- A leaderboard format for honest backtests that publishes the protocol next to the score.
- A Colab-first path for every notebook.

## Not planned

- A hosted service. fraudkernel stays a library and a set of notebooks you run yourself.
- Real customer data in the repository.
- Guidance on committing fraud.

Ideas go in a GitHub issue. The [good first issues](good_first_issues.md) list shows small, scoped tasks.
