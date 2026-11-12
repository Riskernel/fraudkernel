# Algogen recipes

Algogen recipes follow one shape, the Algogen pattern: **a proposer suggests something, then deterministic code
decides.** The proposer can be a language model, a plain enumerator or a scripted adversary. The judges are ordinary code:
a closed grammar, a time split, a confidence interval. They do not care who proposed.

```mermaid
flowchart LR
    P1["language model<br/>(recorded or live)"] --> G
    P2["enumerator<br/>(no AI)"] --> G
    P3["scripted adversary<br/>(tries every shortcut)"] --> G
    G["same training window and same judges; each proposer reads what its method reads<br/>(enumerator: labelled rows, model: summary only)"] --> J["deterministic judges in code"]
    J --> A["admitted"]
    J --> X["rejected, with the reason"]
```

Three things hold for every recipe:

1. **Proposers are compared head to head, but they do not see the same thing.** In R1 the enumerator reads the labelled training rows and ranks candidates by training precision; the model sees only a summary (quantiles and medians) and no labels per row. So an R1 win for the enumerator reflects its access as much as its method. The report shows both and states where the model's proposals all failed the gate.
2. **Code decides.** A proposal is data until a judge admits it. A rule is never executed as code; a feature is compiled
   from a typed spec.
3. **No API key needed.** Each notebook replays recorded responses (cassettes) shipped in the package. The LLM client
   behind them is provider-agnostic (the Anthropic SDK or any OpenAI-compatible endpoint), defaults to Claude Sonnet 5.5,
   keeps a response cache and enforces a hard dollar cap. The cassettes were recorded once through a subscription gateway: a
   local proxy in front of a Claude subscription. By default it "cloaks" requests that do not come from the Claude Code app,
   which puts Claude Code's standard identity line ("You are Claude Code, Anthropic's official CLI for Claude.") in front of
   the request, and by the proxy's own settings text may also rewrite the system prompt. The cassette notes say the gateway adds
   about 490 tokens. That figure is the author's session note: the exact preamble was not captured and the number was not
   reproduced, so this page cannot show its full text. The only text we can identify is the identity line, which says nothing
   about fraud, rules, features or scenarios. Any text placed in front of a prompt can in principle change a model's style or
   defaults, so read the recorded answers as one recording through that gateway, not as a clean call to the raw API. The
   recorded `input_tokens` are 2 per call, because the SDK reports only uncached input and the rest came from the gateway's
   prompt cache, so those counts do not include the preamble. The recipe itself adds nothing: the system prompt and prompt it
   sent are stored in full in each cassette, and replay keys on them only (never on the gateway or the notes). Re-recording
   through the direct API with your own key removes the question.

`fraudkernel recipes` lists the recipes that ship in your installed version. The install needs the `llm` extra only for live
calls: `pip install "fraudkernel[llm]"`.

## R1. Rule proposer and an honest backtest gate

Fraud teams ask a language model for rules all the time. The risk is not the proposal; it is how it is judged.

| part | in this recipe |
|---|---|
| **The proposer suggests** | fraud rules in a closed, typed grammar |
| **Code decides** | a forbidden-field screen (late labels, ground truth), a time split with label maturity, and a precision floor you choose once, tested under Holm and Benjamini-Hochberg correction with Wilson bounds |
| **Shown, never decisive** | dollar cost, as a descriptive column |
| **Start here** | `fraudkernel.algogen.run_gate`, [notebook R1](notebooks/algogen_r1_rule_proposer.ipynb) |

**Measured, plainly.** The gate's precision floor counts alerted cases and accounts, not events: one card-testing burst is about
30 events but one trial. With that bound, in the recorded run the model had 1 of 8 rules admitted (a device with a fraud label in the trailing 30 days and amount at least 50), the enumerator 1 of 8 (a device with at
least two fraud labels in the trailing 30 days), the scripted bad proposer 0 of 6. A first version of the gate counted events and admitted 3 of the enumerator's 8 and 1 of
the bad proposer's 6 (a thin-band overfit); those admissions did not survive the case-level bound. The model's rules also lost on
the plain numbers, and part of the reason is access: the enumerator read the labelled training rows, the model saw only summaries.
The counts come from the notebook output.

!!! limit "What this does not prove"
    One simulated world and one recording of one model. It says nothing about how any model would do on your data, and the
    simulator's numbers are illustrative. A rule that passes the gate has cleared a statistical floor on a time split; it has
    not been shown to be worth deploying.

## R2. Feature proposer and a point-in-time leakage guard

Feature ideas are cheap and easy to get wrong: one accidental peek at the future or at a label and the backtest looks
wonderful while production disappoints.

| part | in this recipe |
|---|---|
| **The proposer suggests** | point-in-time aggregate features as typed specs |
| **Code decides** | validate against a closed grammar; compile using only strictly earlier events; prove it by rewriting the future and shuffling every label; keep the feature only if its honest-split lift has a confidence interval above zero |
| **Start here** | `fraudkernel.algogen.run_feature_guard`, [notebook R2](notebooks/algogen_r2_feature_proposer.ipynb) |

**Measured, plainly.** In the recorded run one of the model's six feature proposals was kept (the mean session length per device over 30 days, +0.064 average precision; weakly, its
interval's lower bound is +0.008) and grid search kept none of its six. The lift is the mean over three model fits, and the interval resamples
whole test days (fraud arrives in bursts) and draws one of the three fitted models per resample, with 2,000 resamples so the
Bonferroni tail holds several draws. A **positive control** shows the guard can say yes: on the `promo_abuse` world (60,000 events, baseline average precision 0.472) the built-in
features contain nothing built from `geo_km`, grid search proposes six geo-distance aggregates, and the guard keeps all six (lower bounds +0.007 to +0.028). Nothing is removed from the baseline and the guard's
statistics are unchanged. An earlier version removed the rolling-count families from the cnp_card_testing baseline instead and kept none: grid search ranks the whole grammar by univariate average precision and
proposes geo-distance aggregates, not the removed families, so that design did not test what it claimed. The control shows the guard can say yes where a useful family is missing, not that those features help on your data. A feature that takes one value on every row (the recorded model's `referrer_id` sum in this world) gets its own status, `constant`, instead of `no_lift`. The numbers are in the notebook output; the test is `tests/algogen/test_features.py`.

!!! limit "What this does not prove"
    The point-in-time proof is empirical: it catches reads that the tested cut points expose. One simulated world, one
    recording of one model, and a lift measured against a specific baseline model.

## R3. News case to simulator scenario

A public write-up of a fraud case describes a pattern in words. The recipe turns that into a runnable world without trusting
the model.

| part | in this recipe |
|---|---|
| **The proposer suggests** | a scenario config from a case write-up |
| **Code decides** | the scenario exists, every option is known and inside a documented range, and the rendered world passes realism guards (no single signal separates fraud from honest events with an AUC of 0.95 or more) |
| **Start here** | `fraudkernel.algogen.render_case`, [notebook R3](notebooks/algogen_r3_case_to_scenario.ipynb) |

What the model contributes is mostly scenario classification. The one setting it can make that leaves the events alone is
`label_maturity_days`: it changes no event, label or label time. It decides which fraud events with no label yet a team would
treat as legitimate (older than the window) and which stay unknown (younger) when it trains at the end of the horizon.
`CaseResult.train_labels` holds that label view and `CaseResult.label_view` counts the fraud events in it.

!!! limit "What this does not prove"
    That the proposed option values match any real case. When a text gives only a qualitative hint, the model picks a rough
    value and says so; treat it as illustrative. The notebook's two write-ups are invented for the demonstration.

## What is not here

These recipes are the open, self-contained ones: runnable on a laptop, judged by public statistics. They are not a
substitute for calibration to a particular business, and nothing here depends on or describes any closed system.

## Algogen and Riskernel

fraudkernel is by Amir
Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel). The recipes above are the open version of the
Algogen pattern for fraud data science, and Riskernel's own engine is built on Algogens. fraudkernel is MIT licensed and has no dependency on Riskernel.
