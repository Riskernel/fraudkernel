---
title: fraudkernel
hide:
  - navigation
  - toc
---

# fraudkernel { .fl-visually-hidden }

<div class="fl-hero" markdown>

![fraudkernel](assets/brand/wordmark.svg#only-light){ width=360 }
![fraudkernel](assets/brand/wordmark-dark.svg#only-dark){ width=360 }

**Alert-queue recall depends on what the model saw in training: the random-split gap is large in two of four worlds on point-in-time features and near zero on raw columns, case recall is at its ceiling in all four so it cannot show a gap, and only the label-noise gap (oracle minus matured labels) stays large with both feature sets, in one of four worlds.**
{ .lead }

</div>

fraudkernel is an open-source lab for production fraud data science. It gives you a synthetic fraud world where labels
arrive late, noisy or never, an honest backtest that respects that, and Algogen™ recipes where a model proposes and
deterministic code decides. Every case in the library is a real, publicly reported pattern rebuilt as a runnable world.

By Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel).

<div class="fl-actions" markdown>
[Quickstart](quickstart.md){ .md-button .md-button--primary }
[The six traps](concepts.md){ .md-button }
[Algogen™ recipes](algogen.md){ .md-button }
</div>

## What you get

<div class="fl-grid" markdown>
<div class="fl-card" markdown>
**Simulate**

Six scenarios with late, noisy and biased labels, shared devices, mule chains, several payment rails and an alert budget.
See [Scenarios](scenarios.md).
</div>
<div class="fl-card" markdown>
**Evaluate honestly**

A time split that respects label maturity next to the usual random split, with recall at a daily queue, dollar recall and
cost. See [Honest evaluation](evaluation.md).
</div>
<div class="fl-card" markdown>
**Algogen™ recipes**

Rule proposer, feature proposer and case-to-scenario, each judged by code and each runnable with no API key from recorded
responses. See [Algogen™ recipes](algogen.md).
</div>
<div class="fl-card" markdown>
**Real cases**

Nine notebooks: the creditcard.csv trap and eight case notebooks, each case sourced to public reporting, each rendered here. See the [Case library](cases.md).
</div>
</div>

## 30 seconds

```python
import fraudkernel

events = fraudkernel.make("cnp_card_testing", seed=0, n_events=100_000)
print(events.shape)
```

The same seed returns the same data. More in the [Quickstart](quickstart.md).

## Where to go next

- New to the idea: [Concepts, the six traps](concepts.md).
- Want to see numbers: the README results table and the [Honest evaluation](evaluation.md) page come from one results file.
- Want to extend it: [Contributing](contributing.md), [Roadmap](roadmap.md).

Code is MIT licensed; prose and notebooks' text are CC BY 4.0. Algogen™ is a trademark; see
[TRADEMARKS.md](https://github.com/ashachar/fraudkernel/blob/main/TRADEMARKS.md).
