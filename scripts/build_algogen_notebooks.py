"""Build and execute the three Algogen™ recipe notebooks (outputs are stored so docs can render them).

Run from the repo root with no API key set: ``python scripts/build_algogen_notebooks.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

OUT = Path(__file__).resolve().parents[1] / "notebooks"
FOOT = (
    "---\n*fraudkernel is by Amir Shachar, founder of "
    "[Riskernel](https://riskernel.com/?r=gh-fraudkernel). Code is MIT; this text is CC BY 4.0.*"
)


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


R1 = [
    md("""
# Algogen™ recipe R1: a rule proposer and an honest backtest gate

Fraud teams ask a language model for rules all the time. The risk is not the proposal. The risk is how it is judged.
This notebook shows the Algogen™ pattern on that problem: **a model proposes, deterministic code decides.**

Three proposers compete, and they do not see the same thing: a model replayed from a recorded answer (no API key needed; it sees
only a summary of the data, quantiles and medians), a plain enumerator (it reads the labelled training rows and ranks candidates
by training precision) and a scripted bad proposer that tries every shortcut. So a win for the enumerator reflects its access as much as its method. The code, not the model, decides what is admitted:
a closed rule grammar, a forbidden-field screen, a time split with label maturity, and a precision floor that you choose
once, tested with Holm correction and Wilson bounds. Dollar cost is shown as a column and never decides.

**What this does not prove.** One simulated world and one recording of one model. It says nothing about how any
model would do on your data, and the simulator's numbers are illustrative.
"""),
    code("""
import pandas as pd
from fraudkernel.algogen import (LLMClient, enumerator_proposer, llm_proposer, run_gate, scripted_bad_proposer)
from fraudkernel.algogen.demo import CASSETTES, RULE_PRECISION_FLOOR, demo_frame

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
world = demo_frame()
print(f"{len(world):,} events, {world.is_fraud.mean():.2%} fraud, scenario cnp_card_testing, seed 0")
"""),
    md("""
## 1. The question every proposer gets

The model sees summaries of the training window only (field quantiles, and medians among events already labelled fraud),
with labels that had arrived by the cutoff. Here is the exact prompt.
"""),
    code("""
from fraudkernel.algogen.rules import rule_prompt, RULE_SYSTEM
print(RULE_SYSTEM, "\\n")
# the gate builds the context; this prints the same text the recorded model answered
captured = {}
def spy(ctx): captured["ctx"] = ctx; return []
run_gate(world, {"spy": spy}, precision_floor=RULE_PRECISION_FLOOR)
print(rule_prompt(captured["ctx"])[:1500], "...")
"""),
    md("""
## 2. Run the gate

`run_gate` builds point-in-time features, trains on the first half of the timeline (a training label counts only if it had
arrived by the cutoff), and tests on a later window that stops before the last labels could still be missing.
The precision floor is fixed up front. It is never tuned by looking at results.
"""),
    code("""
client = LLMClient.replay(CASSETTES["r1"])          # no key, no network: answers come from the cassette
report = run_gate(
    world,
    {"llm (recorded)": llm_proposer(client), "enumerator": enumerator_proposer, "scripted bad": scripted_bad_proposer},
    precision_floor=RULE_PRECISION_FLOOR, alpha=0.05, correction="holm",
)
print(f"model calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
print(f"precision floor {report.floor:.0%}; test window holds {report.n_test:,} events, {report.n_test_fraud} of them fraud")
report.summary().round(3)
"""),
    md("## 3. Every rule the recorded model proposed, and why each was or was not admitted"),
    code("""
cols = ["rule", "status", "train_precision", "test_alerts", "test_precision", "wilson_low", "p_adjusted", "reason"]
report.table[report.table.proposer == "llm (recorded)"][cols].round(3)
"""),
    md("## 4. The scripted bad proposer: leaks and overfits"),
    code("""
bad = report.table[report.table.proposer == "scripted bad"]
bad[["name", "status", "reason", "test_alerts", "test_precision"]].round(3)
"""),
    md("""
The leaks never reach the backtest: a rule on a label column, a case id or a label arrival time is refused by name, and a
malformed rule (here an attempt to smuggle in code) is refused by the grammar. A rule is never run as code.
A thin-band overfit still gets tested like every other rule. If it holds up on unseen data, counted over cases rather than events,
it would be admitted, because the gate judges evidence, not intent.

## 5. Dollar cost is a descriptive column

The dollar columns below are summed over the rules in each outcome and are computed after the decision, so they cannot change it.
"""),
    code("""
tested = report.table[report.table.tested]
tested.groupby(["proposer", "status"])[["test_alerts", "fraud_usd_caught", "alert_amount_usd"]].sum().round(0)
"""),
    md("## 6. What the numbers say"),
    code("""
s = report.summary()
for name in s.index:
    row = s.loc[name]
    refused = int(row.rejected_grammar + row.rejected_forbidden)
    assert int(row.admitted) == {"llm (recorded)": 1, "enumerator": 1, "scripted bad": 0}[name], "the closing text below quotes these counts; update it if the gate or the recording changes"
    print(f"{name:16s} proposed {int(row.proposed)}, refused before testing {refused}, "
          f"admitted {int(row.admitted)}; admitted rules together alert {int(row.union_alerts)} times "
          f"with precision {row.union_precision:.2f} and recall {row.union_recall:.2f}")
"""),
    md("""
## 7. Positive control: the gate can say yes

A gate that admits nothing cannot be told apart from a gate with no power. So here is the same code, the same precision floor
and the same 60,000-event size on `promo_abuse`, a world where a referral ring leaves a precise trace in the referrer's
recent activity (illustrative simulator world, not a measured one). Nothing about the gate changes.
"""),
    code("""
from fraudkernel import make
promo = make("promo_abuse", seed=0, n_events=60_000)
control = run_gate(promo, {"enumerator": enumerator_proposer}, precision_floor=RULE_PRECISION_FLOOR, alpha=0.05, correction="holm")
ok = control.table[control.table.status == "admitted"]
assert len(ok) > 0, "the positive control must admit at least one rule"
print(f"promo_abuse: {int(control.summary().loc['enumerator'].admitted)} of {int(control.summary().loc['enumerator'].proposed)} rules admitted")
ok[["rule", "test_alerts", "test_precision", "wilson_low", "p_adjusted"]].round(3)
"""),
    md(
        """
Read it plainly. Every proposer was judged by the same code on the same held-out window, and the gate's precision floor counts
alerted cases and accounts, not events (one card-testing burst is about 30 events but one trial). In this recording, in this one world,
**the recorded model had 1 of 8 rules admitted (`device_id_known_fraud >= 1 AND amount >= 50`), the enumerator 1 of 8 (`device_id_known_fraud >= 2`; both use the count of fraud labels a device has collected in the trailing 30 days) and the scripted bad proposer 0 of 6**. An earlier version of the gate counted events and admitted 3 of the enumerator's 8 rules and 1 of the bad proposer's 6; once
the bound was computed over cases those admissions did not survive, which is the point of the correction. The scripted thin-band
overfit (log_amount, precision 1.00 on 34 test alerts) fails on the adjusted p-value, and the leaks are refused by name. That 34
alerts are mostly a few card-testing bursts is why they count for little. The result is the finding, not a hedge, and it is one
recording in one world, so a different recording, floor or world would change the counts. What does not change is that nothing
admitted depends on trusting the proposer. Section 7 shows the same gate admitting rules in a world where a precise rule exists.

**Next.** Pass your own event table to `run_gate` (it expects the columns in `fraudkernel.features.schema.Schema`), set your
own `precision_floor`, and for live proposals build `LLMClient(mode="live")` with `pip install "fraudkernel[llm]"`
and your own key. The client has a hard dollar cap that defaults to one dollar.

"""
        + FOOT
    ),
]

R2 = [
    md("""
# Algogen™ recipe R2: a feature proposer and a point-in-time leakage guard

Feature ideas are cheap to generate and easy to get wrong: one accidental peek at the future or at a label and the
backtest looks wonderful and production disappoints. The Algogen™ pattern fixes who does what: **a model proposes
typed feature specs, deterministic code compiles and judges them.**

For each spec the code (1) validates it against a closed grammar, (2) compiles it using only strictly earlier events,
(3) proves that by rewriting the future and shuffling every label, and (4) keeps the feature only if adding it lifts a
model on a held-out future window with a confidence interval above zero.

**What this does not prove.** The point-in-time proof is empirical: it catches reads that the tested cut points expose.
One simulated world, one recording of one model, and a lift measured against a specific baseline model.
"""),
    code("""
import pandas as pd
from fraudkernel.algogen import (LLMClient, grid_feature_proposer, llm_feature_proposer, run_feature_guard,
                              scripted_bad_feature_proposer)
from fraudkernel.algogen.demo import CASSETTES, demo_frame

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
world = demo_frame()
print(f"{len(world):,} events, {world.is_fraud.mean():.2%} fraud")
"""),
    md("""
## 1. The grammar and the proof, on a feature that cheats

A feature spec names an entity, an aggregation and a window. There is no way to say "next week" or "the label".
To see why the proof matters, here is a compiler that counts a device's events in a window centred on now, which
reads the future. The guard catches it.
"""),
    code("""
import numpy as np
from fraudkernel.algogen import FeatureSpec, check_point_in_time

def centred_window_count(spec, df):
    t = df["event_time"].astype("int64").to_numpy() / 1e9
    codes = pd.factorize(df[spec.entity])[0]
    out = np.zeros(len(df))
    for c in np.unique(codes):
        idx = np.flatnonzero(codes == c); tt = t[idx]
        out[idx] = [(np.abs(tt - x) <= 3600).sum() - 1 for x in tt]
    return out

spec = FeatureSpec("device_burst", "device_id", "count", "1h")
sample = world.iloc[:20_000]
print("honest compiler :", check_point_in_time(spec, sample))
print("leaky compiler  :", check_point_in_time(spec, sample, compile_fn=centred_window_count))
"""),
    md("## 2. Three proposers, one guard"),
    code("""
client = LLMClient.replay(CASSETTES["r2"])
report = run_feature_guard(
    world,
    {"llm (recorded)": llm_feature_proposer(client), "grid search": grid_feature_proposer,
     "scripted bad": scripted_bad_feature_proposer},
    alpha=0.05,
)
print(f"model calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
print(f"baseline average precision on the test window: {report.base_ap:.3f}")
report.summary()
"""),
    code("""
report.table[["proposer", "name", "spec", "status", "lift", "lift_low", "lift_high"]].round(3)
"""),
    md("""
## 3. Reading the table

* `rejected_forbidden`: the spec named a label or ground-truth column.
* `rejected_grammar`: the spec was malformed or asked for a window that does not exist.
* `rejected_leak`: the spec parsed but failed the point-in-time proof.
* `constant`: the feature takes one value on every row (for example a window with no data in this world), so it is not tested.
* `no_lift`: the feature is safe but its lift interval includes zero. Most proposals end here, which is normal.
* `kept`: the lift interval is above zero at a level corrected for the number of candidates.

Duplicates of built-in features show a lift of exactly zero, which is what a working guard should say. A kept feature
whose lower bound sits barely above zero is a weak keep: read the interval, not just the verdict. An empty kept table
is a result, not a bug: most proposed features do not help a model that already has good velocity features.
"""),
    code("""
kept = report.table[report.table.status == "kept"]
print(f"features kept: {len(kept)} of {len(report.table)} proposals")
kept[["proposer", "spec", "lift", "lift_low", "lift_high"]].round(4)
"""),
    md("""
## 4. A positive control: the guard can say yes

Section 2 ends with a table in which most proposals fail, so it needs a case where the right answer is "keep". The
simulator's `promo_abuse` world is that case, the same way section 7 of the R1 notebook uses it. Nothing is removed from
the baseline and the guard is unchanged: the built-in point-in-time features contain no feature built from the
`geo_km` column (the distance of an event from the account's usual location), and in both worlds fraud events sit much
further from it than legitimate ones (counts below are printed). Grid search enumerates the grammar, ranks by
training-window average precision and proposes the top six; this time it proposes geo-distance aggregates, and the
guard is allowed to keep them.
"""),
    code("""
from fraudkernel import make
promo = make("promo_abuse", seed=0, n_events=60_000)
for label, df in (("cnp_card_testing (section 2)", world), ("promo_abuse (this control)", promo)):
    med = df.groupby("is_fraud").geo_km.median()
    print(f"{label}: median geo_km legitimate {med[0]:.0f}, fraud {med[1]:.0f}; fraud rate {df.is_fraud.mean():.2%}")
control = run_feature_guard(promo, {"grid search on promo_abuse": grid_feature_proposer}, alpha=0.05)
print(f"baseline average precision on the test window: {control.base_ap:.3f}")
control.table[["name", "spec", "status", "lift", "lift_low", "lift_high"]].round(3)
"""),
    code("""
n_kept = int((control.table.status == "kept").sum())
print(f"positive control: {n_kept} of {len(control.table)} proposals kept")
assert n_kept >= 1, "the guard kept nothing in a world where the baseline lacks a useful feature family"
"""),
    md(
        """
**What this demo shows.** The table above is the result, read plainly: of the 18 proposals one was kept, and it came from the recorded model
(the mean session length per device over 30 days, weakly: the lower bound of its interval sits barely above zero); grid search kept none of its six.
One keep in 18 proposals is a finding about this world, one base model and one recording, not a rate. The lift is the mean over three model fits; the interval resamples whole test
days and draws one of the three fitted models per resample, with 2,000 resamples so the Bonferroni tail still holds several
draws. Section 4 is the positive control: on `promo_abuse` the baseline has no geo-distance feature, grid search proposes six geo-distance
aggregates and the guard keeps all six at the same alpha. Nothing was removed from the baseline and no statistic was loosened. The control shows
the guard can say yes in a world where a useful family is missing; it does not say that those six features would help on your data.

**Next.** Pass your own event table to `run_gate` (it expects the columns in `fraudkernel.features.schema.Schema`), set your
own `precision_floor`, and for live proposals build `LLMClient(mode="live")` with `pip install "fraudkernel[llm]"`
and your own key. The client has a hard dollar cap that defaults to one dollar.

"""
        + FOOT
    ),
]

R2 = [
    md("""
# Algogen™ recipe R2: a feature proposer and a point-in-time leakage guard

Feature ideas are cheap to generate and easy to get wrong: one accidental peek at the future or at a label and the
backtest looks wonderful and production disappoints. The Algogen™ pattern fixes who does what: **a model proposes
typed feature specs, deterministic code compiles and judges them.**

For each spec the code (1) validates it against a closed grammar, (2) compiles it using only strictly earlier events,
(3) proves that by rewriting the future and shuffling every label, and (4) keeps the feature only if adding it lifts a
model on a held-out future window with a confidence interval above zero.

**What this does not prove.** The point-in-time proof is empirical: it catches reads that the tested cut points expose.
One simulated world, one recording of one model, and a lift measured against a specific baseline model.
"""),
    code("""
import pandas as pd
from fraudkernel.algogen import (LLMClient, grid_feature_proposer, llm_feature_proposer, run_feature_guard,
                              scripted_bad_feature_proposer)
from fraudkernel.algogen.demo import CASSETTES, demo_frame

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
world = demo_frame()
print(f"{len(world):,} events, {world.is_fraud.mean():.2%} fraud")
"""),
    md("""
## 1. The grammar and the proof, on a feature that cheats

A feature spec names an entity, an aggregation and a window. There is no way to say "next week" or "the label".
To see why the proof matters, here is a compiler that counts a device's events in a window centred on now, which
reads the future. The guard catches it.
"""),
    code("""
import numpy as np
from fraudkernel.algogen import FeatureSpec, check_point_in_time

def centred_window_count(spec, df):
    t = df["event_time"].astype("int64").to_numpy() / 1e9
    codes = pd.factorize(df[spec.entity])[0]
    out = np.zeros(len(df))
    for c in np.unique(codes):
        idx = np.flatnonzero(codes == c); tt = t[idx]
        out[idx] = [(np.abs(tt - x) <= 3600).sum() - 1 for x in tt]
    return out

spec = FeatureSpec("device_burst", "device_id", "count", "1h")
sample = world.iloc[:20_000]
print("honest compiler :", check_point_in_time(spec, sample))
print("leaky compiler  :", check_point_in_time(spec, sample, compile_fn=centred_window_count))
"""),
    md("## 2. Three proposers, one guard"),
    code("""
client = LLMClient.replay(CASSETTES["r2"])
report = run_feature_guard(
    world,
    {"llm (recorded)": llm_feature_proposer(client), "grid search": grid_feature_proposer,
     "scripted bad": scripted_bad_feature_proposer},
    alpha=0.05,
)
print(f"model calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
print(f"baseline average precision on the test window: {report.base_ap:.3f}")
report.summary()
"""),
    code("""
report.table[["proposer", "name", "spec", "status", "lift", "lift_low", "lift_high"]].round(3)
"""),
    md("""
## 3. Reading the table

* `rejected_forbidden`: the spec named a label or ground-truth column.
* `rejected_grammar`: the spec was malformed or asked for a window that does not exist.
* `rejected_leak`: the spec parsed but failed the point-in-time proof.
* `constant`: the feature takes one value on every row (for example a window with no data in this world), so it is not tested.
* `no_lift`: the feature is safe but its lift interval includes zero. Most proposals end here, which is normal.
* `kept`: the lift interval is above zero at a level corrected for the number of candidates.

Duplicates of built-in features show a lift of exactly zero, which is what a working guard should say. A kept feature
whose lower bound sits barely above zero is a weak keep: read the interval, not just the verdict. An empty kept table
is a result, not a bug: most proposed features do not help a model that already has good velocity features.
"""),
    code("""
kept = report.table[report.table.status == "kept"]
print(f"features kept: {len(kept)} of {len(report.table)} proposals")
kept[["proposer", "spec", "lift", "lift_low", "lift_high"]].round(4)
"""),
    md("""
## 4. A positive control: the guard can say yes

Section 2 ends with a table in which most proposals fail, so it needs a case where the right answer is "keep". The
simulator's `promo_abuse` world is that case, the same way section 7 of the R1 notebook uses it. Nothing is removed from
the baseline and the guard is unchanged: the built-in point-in-time features contain no feature built from the
`geo_km` column (the distance of an event from the account's usual location), and in both worlds fraud events sit much
further from it than legitimate ones (counts below are printed). Grid search enumerates the grammar, ranks by
training-window average precision and proposes the top six; this time it proposes geo-distance aggregates, and the
guard is allowed to keep them.
"""),
    code("""
from fraudkernel import make
promo = make("promo_abuse", seed=0, n_events=60_000)
for label, df in (("cnp_card_testing (section 2)", world), ("promo_abuse (this control)", promo)):
    med = df.groupby("is_fraud").geo_km.median()
    print(f"{label}: median geo_km legitimate {med[0]:.0f}, fraud {med[1]:.0f}; fraud rate {df.is_fraud.mean():.2%}")
control = run_feature_guard(promo, {"grid search on promo_abuse": grid_feature_proposer}, alpha=0.05)
print(f"baseline average precision on the test window: {control.base_ap:.3f}")
control.table[["name", "spec", "status", "lift", "lift_low", "lift_high"]].round(3)
"""),
    code("""
n_kept = int((control.table.status == "kept").sum())
print(f"positive control: {n_kept} of {len(control.table)} proposals kept")
assert n_kept >= 1, "the guard kept nothing in a world where the baseline lacks a useful feature family"
"""),
    md(
        """
**What this demo shows.** The table above is the result, read plainly: of the 18 proposals one was kept, and it came from the recorded model
(a 24-hour geo-distance sum per account, weakly: the lower bound of its interval sits barely above zero); grid search kept none of its six.
One keep in 18 proposals is a finding about this world, one base model and one recording, not a rate. The lift is the mean over three model fits; the interval resamples whole test
days and draws one of the three fitted models per resample, with 2,000 resamples so the Bonferroni tail still holds several
draws. Section 4 is the positive control: a case where the right answer is "keep". The planted-feature check under it is weaker: its lift estimate is positive but the interval includes zero, so the guard says `no_lift` at this test size. The control shows the guard can say yes, not that it recovers a specific known feature.

**Next.** Pass your own events to `run_feature_guard`, or compile any kept spec with `compile_feature` and join it to your
own feature table. Live proposals use `llm_feature_proposer(LLMClient(mode="live"))` after
`pip install "fraudkernel[llm]"`.

"""
        + FOOT
    ),
]

R3 = [
    md("""
# Algogen™ recipe R3: from a news case to a simulator scenario

A public write-up of a fraud case describes a pattern in words. The Algogen™ pattern turns that into a runnable world
without trusting the model: **the model proposes a scenario config, deterministic code checks and renders it.**

Code checks that the scenario exists, that every option is a known one inside a documented range, and that the rendered
world passes realism guards: no single signal separates fraud from legitimate events with an AUC of 0.95 or more, and
skilled operators blend in at least as often as sloppy ones.

The two write-ups below are **invented for this demonstration**. They describe common patterns in general words and
contain no real names or figures. **What this does not prove:** that the proposed option values match any real case.
When a text gives only a qualitative hint, the model picks a rough value and says so; treat it as illustrative.
"""),
    code("""
import json
import pandas as pd
from fraudkernel.algogen import LLMClient, propose_scenario, render_case, validate_scenario
from fraudkernel.algogen.demo import CASSETTES, DEMO_CASES

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
client = LLMClient.replay(CASSETTES["r3"])           # no key, no network
for name, text in DEMO_CASES.items():
    print(f"[{name}]\\n{text}\\n")
"""),
    md("## 1. The recorded model proposes, the validator checks"),
    code("""
results = {}
for name, text in DEMO_CASES.items():
    raw = propose_scenario(client, text)
    proposal, problems = validate_scenario(raw)
    print(name, "->", json.dumps(raw)[:260])
    print("   problems:", problems or "none")
    results[name] = proposal
print(f"\\nmodel calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
"""),
    md("## 2. Render the world and run the realism guards"),
    code("""
cases = {name: render_case(p, n_events=20_000, seed=0) for name, p in results.items()}
for name, c in cases.items():
    print(f"{name}: accepted={c.accepted}, {len(c.frame):,} events, {int(c.frame.is_fraud.sum())} fraud")
pd.concat({n: c.guards for n, c in cases.items()}).round(3)
"""),
    md("""
## 3. The validator says no

Proposals the code refuses, each with a reason. None of these ever reaches the simulator.
"""),
    code("""
bad_proposals = {
    "unknown scenario": {"scenario": "crypto_rug_pull", "options": {}},
    "out of range": {"scenario": "cnp_card_testing", "options": {"fraud_rate": 0.7}},
    "not a tunable option": {"scenario": "cnp_card_testing", "options": {"seed": 7, "label_specs": {}}},
    "contradictory operators": {"scenario": "ato_payout_change",
                                "options": {"fraud_blend_skilled": 0.1, "fraud_blend_sloppy": 0.6}},
}
for label, raw in bad_proposals.items():
    _, problems = validate_scenario(raw)
    print(f"{label}:\\n   " + "\\n   ".join(problems))
"""),
    md("""
## 4. A world that looks too easy is refused too

The guard that matters most for honest benchmarks: if one column alone nearly separates fraud from legitimate events,
a model would score well for the wrong reason. Here a made-up column is added that leaks the label.
"""),
    code("""
import numpy as np
from fraudkernel.algogen.scenarios import signal_aucs
frame = cases["donation_testing"].frame.copy()
print("best single signal before :", signal_aucs(frame).round(3).head(1).to_dict())
frame["tell"] = frame.is_fraud * 5 + np.random.default_rng(0).normal(0, 0.01, len(frame))
print("best single signal with a leak:", signal_aucs(frame).round(3).head(1).to_dict(), "(limit 0.95)")
"""),
    md(
        """
**What the model contributed here.** Each recorded proposal picks one of the six existing scenarios and sets a maturity parameter, so
it is closer to case-to-scenario classification plus one parameter than to open-ended world building.

**Next.** Write your own case text, call `propose_scenario(LLMClient(mode="live"), text)` after
`pip install "fraudkernel[llm]"`, validate, render, and keep only accepted worlds.

"""
        + FOOT
    ),
]


def build(name: str, cells: list, run: bool = True) -> None:
    nb = nbf.v4.new_notebook(
        cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    )
    path = OUT / name
    if run:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        NotebookClient(nb, timeout=170, kernel_name="python3").execute()
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    build("algogen_r1_rule_proposer.ipynb", R1)
    build("algogen_r2_feature_proposer.ipynb", R2)
    build("algogen_r3_case_to_scenario.ipynb", R3)
