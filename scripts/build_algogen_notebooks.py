"""Build and execute the three Algogen recipe notebooks (outputs are stored so docs can render them).

Run from the repo root with no API key set: ``python scripts/build_algogen_notebooks.py [r1 ... r6]`` (default r1 to r3).
"""

from __future__ import annotations

import os
import subprocess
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
# Algogen recipe R1: a rule proposer and an honest backtest gate

Fraud teams ask a language model for rules all the time. The risk is not the proposal. The risk is how it is judged.
This notebook shows the Algogen pattern on that problem: **a model proposes, deterministic code decides.**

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
    md("""
## 3. Every rule the recorded model proposed, and why each was or was not admitted

`test_alerts` and `test_precision` count events. The gate does not. It counts units: one fraud case is one unit (a burst of 30
probes is one attacker) and one legitimate account is one unit. The p-value and the Wilson bound are computed over
`n_units_alerted` units, of which `n_cases_alerted` are fraud units, so `unit_precision` is `n_cases_alerted / n_units_alerted`.
That is why a Wilson bound can sit above the event precision beside it. Read the bound next to the unit count and the unit
precision, not next to the event precision.
"""),
    code("""
cols = ["rule", "status", "train_precision", "test_alerts", "test_precision", "n_units_alerted", "n_cases_alerted",
        "unit_precision", "wilson_low", "p_adjusted", "reason"]
t = report.table[report.table.proposer == "llm (recorded)"].copy()
t["unit_precision"] = t.n_cases_alerted / t.n_units_alerted
for r in t[t.status == "admitted"].itertuples():
    print(f"admitted: {r.rule}: {int(r.test_alerts)} alerted events, event precision {r.test_precision:.3f}; over "
          f"{int(r.n_units_alerted)} units ({int(r.n_cases_alerted)} of them fraud), unit precision {r.unit_precision:.3f}, "
          f"Wilson lower bound {r.wilson_low:.3f}")
t[cols].round(3)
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
ok = ok.assign(unit_precision=ok.n_cases_alerted / ok.n_units_alerted)
print(f"each admitted rule rests on {int(ok.n_units_alerted.min())} to {int(ok.n_units_alerted.max())} independent alerted units "
      f"({int(ok.n_cases_alerted.min())} to {int(ok.n_cases_alerted.max())} of them fraud), "
      f"not on its {int(ok.test_alerts.min())} to {int(ok.test_alerts.max())} alerted events")
ok[["rule", "test_alerts", "test_precision", "n_units_alerted", "n_cases_alerted", "unit_precision", "wilson_low", "p_adjusted"]].round(3)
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
admitted depends on trusting the proposer. Section 7 shows the same gate admitting rules in a world where a precise rule exists. The control's Wilson bounds rest on the few
independent units printed just above its table, not on its alerted events, so read the control as a small-sample yes. The floor
`min_alerts` (20) still counts events, not units; counting it in units would change which rules are admitted, so it is left as it is.

**Next.** Pass your own event table to `run_gate` (it expects the columns in `fraudkernel.features.schema.Schema`), set your
own `precision_floor`, and for live proposals build `LLMClient(mode="live")` with `pip install "fraudkernel[llm]"`
and your own key. The client has a hard dollar cap that defaults to one dollar.

"""
        + FOOT
    ),
]

R2 = [
    md("""
# Algogen recipe R2: a feature proposer and a point-in-time leakage guard

Feature ideas are cheap to generate and easy to get wrong: one accidental peek at the future or at a label and the
backtest looks wonderful and production disappoints. The Algogen pattern fixes who does what: **a model proposes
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
    code("""
from IPython.display import Markdown, display

t = report.table
kept = t[t.status == "kept"].sort_values("lift_low", ascending=False)
by_proposer = ", ".join(
    f"{p}: {int((g.status == 'kept').sum())} of {len(g)}" for p, g in t.groupby("proposer", sort=False)
)
if len(kept):
    kept_text = "; ".join(
        f"`{r.spec}` from {r.proposer} (lift {r.lift:.4f}, interval [{r.lift_low:.4f}, {r.lift_high:.4f}])"
        for r in kept.itertuples()
    )
    head = f"of the {len(t)} proposals in section 2, {len(kept)} kept: {kept_text}."
else:
    head = f"of the {len(t)} proposals in section 2, none were kept."
ctrl = control.table[control.table.status == "kept"].sort_values("lift_low", ascending=False)
ctrl_text = (
    f"the positive control (section 4) kept {len(ctrl)} of {len(control.table)} proposals, the best being `{ctrl.iloc[0].spec}` "
    f"(lift {ctrl.iloc[0].lift:.4f}, interval [{ctrl.iloc[0].lift_low:.4f}, {ctrl.iloc[0].lift_high:.4f}])"
    if len(ctrl)
    else f"the positive control (section 4) kept none of its {len(control.table)} proposals"
)
display(Markdown(
    f"**What this demo shows.** The tables above are the result, read plainly: {head} By proposer, kept out of proposed: "
    f"{by_proposer}. A keep whose lower bound sits barely above zero is weak: read the interval, not the verdict. "
    f"And {ctrl_text}, so the guard can say yes in a world where the baseline lacks a useful feature family; "
    "that shows it can say yes, not that it recovers a specific known feature. "
    "Kept counts are a finding about these worlds, one base model and one recording, not a rate. "
    "The lift is the mean over three model fits; the interval resamples whole test days and draws one of the three fitted "
    "models per resample, with 2,000 resamples so the Bonferroni tail still holds several draws."
))
"""),
    md(
        """
**Next.** Pass your own events to `run_feature_guard`, or compile any kept spec with `compile_feature` and join it to your
own feature table. Live proposals use `llm_feature_proposer(LLMClient(mode="live"))` after
`pip install "fraudkernel[llm]"`.

"""
        + FOOT
    ),
]

R3 = [
    md("""
# Algogen recipe R3: from a news case to a simulator scenario

A public write-up of a fraud case describes a pattern in words. The Algogen pattern turns that into a runnable world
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
def blend_proxy(frame, min_events=4):
    # Observable check of the blend guard. Skill belongs to the operator (the fraud case), and a skilled one blends every signal.
    # Classify each case on geo_km alone (share of its events inside the honest 10th to 90th percentile band), then measure the
    # other signal, session_sec, in each group: a different column is measured than the one that split the cases.
    legit, fraud = frame[frame.is_fraud == 0], frame[(frame.is_fraud == 1) & (frame.case_id >= 0)]
    g = legit.geo_km.quantile([0.1, 0.9]).to_numpy()
    s = legit.session_sec.quantile([0.1, 0.9]).to_numpy()
    d = pd.DataFrame({
        "case": fraud.case_id.to_numpy(),
        "geo_in": fraud.geo_km.between(*g).to_numpy(),
        "sess_in": fraud.session_sec.between(*s).to_numpy(),
    })
    per = d.groupby("case").agg(n=("geo_in", "size"), geo=("geo_in", "mean"), sess=("sess_in", "mean"))
    per = per[per.n >= min_events]
    blenders = per.geo >= 0.5
    return {
        "cases (4+ events)": len(per),
        "share that look blended on geo_km": round(float(blenders.mean()), 3),
        "session_sec in honest band, blended-on-geo cases": round(float(per.sess[blenders].mean()), 3),
        "session_sec in honest band, other cases": round(float(per.sess[~blenders].mean()), 3),
        "honest events in that band (baseline)": round(float(legit.session_sec.between(*s).mean()), 3),
    }

measured = pd.DataFrame({n: blend_proxy(c.frame) for n, c in cases.items()})
print("Measured from the rendered frames (an observable proxy for operator skill, not the latent flag):")
print(measured.to_string())
higher = int((measured.loc["session_sec in honest band, blended-on-geo cases"] >= measured.loc["session_sec in honest band, other cases"]).sum())
print(
    f"The blended-on-geo group also shows the higher session_sec rate in {higher} of {measured.shape[1]} worlds, on only "
    f"{', '.join(str(int(v)) for v in measured.loc['cases (4+ events)'])} cases. That is too few, and the signals overlap even for unblended fraud, "
    "so this proxy cannot confirm the configured 0.80 against 0.10. The last guard row below checks the configuration "
    "(the values handed to the simulator), not the data."
)
print()
pd.concat({n: c.guards for n, c in cases.items()}).round(3)
"""),
    md("""
## 3. The one setting that is not about the events: the label window

Of everything the model can set, `label_maturity_days` is the odd one out. It does not change a single event, label or label time
in the rendered world. It decides which events with no label yet a team would treat as legitimate when it trains on the last
day: an event older than the window with no label becomes a negative (how teams label in practice, so late fraud turns into
negatives), and a younger one stays unknown and is left out of training. The table counts only the fraud events in that view.
"""),
    code("""
from dataclasses import replace

print("Training labels at the end of each world, with the window the model chose:")
view = pd.DataFrame({n: c.label_view for n, c in cases.items()}).drop(index="events")
view.loc["label_maturity_days"] = [int(c.frame.attrs["label_maturity_days"]) for c in cases.values()]
print(view.to_string())
print()
print("The same proposal rendered again with other windows (14, 45, 90 days): same events, different training labels.")
rows = []
for n, c in cases.items():
    for days in (14, 45, 90):
        alt = render_case(replace(results[n], options={**results[n].options, "label_maturity_days": days}), n_events=20_000, seed=0)
        rows.append({
            "case": n, "window_days": days, "events_identical": alt.frame.equals(c.frame),
            "fraud_labelled_fraud": alt.label_view["fraud_labelled_fraud"],
            "fraud_treated_legitimate": alt.label_view["fraud_treated_legitimate"],
            "fraud_unknown": alt.label_view["fraud_unknown"],
        })
print(pd.DataFrame(rows).to_string(index=False))
"""),
    md("""
## 4. The validator says no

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
## 5. A world that looks too easy is refused too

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
**What the model contributed here.** Two things. First, it classified each write-up into one of the four scenarios it was offered
(`app_scam_mules` for the phone scam, `cnp_card_testing` for the donation page). Second, it set one number, the label window,
and that number leaves the events exactly as they were. What it decides is the training-label view printed in section 3: of the fraud
events no label has reached by the last day, those older than the window count as legitimate (the "treated as legitimate" column) and
younger ones are left out as unknown. A longer window leaves more fraud in the unknown column and less in the legitimate column; the
fraud that was labelled does not change. In these two recorded proposals everything else in the world comes from the scenario's own defaults, so this is
case-to-scenario classification plus one label-window setting, not open-ended world building.

**Next.** Write your own case text, call `propose_scenario(LLMClient(mode="live"), text)` after
`pip install "fraudkernel[llm]"`, validate, render, and keep only accepted worlds.
"""
        + FOOT
    ),
]


R4 = [
    md("""
# Algogen recipe R4: should the model score, or should it propose?

Two ways to put a language model in a fraud pipeline. It can **score** every transaction itself, or it can **propose**
rules and let deterministic code decide which ones are good enough to run. This notebook puts the two side by side on the
same simulated world and the same time split, next to a plain gradient-boosting model, and counts what each costs and
how each one fails. The Algogen pattern is the second way: **a model proposes, deterministic code decides.**

The three arms see the same training window. They are compared on a later window, with the same analyst budget: a queue
of events per review day, of which a fixed number can be alerted.

**What this does not prove.** One simulated world, one recording of one model, a small scored sample. The queues are drawn
with ground truth, so a fixed number of frauds sits in each, and precision there is not production precision. Read recall
at the budget, the failure counts and the cost columns as a demonstration of the method, not as a ranking of models.
"""),
    code("""
import pandas as pd
from fraudkernel.algogen import LLMClient
from fraudkernel.algogen.demo import CASSETTES, RULE_PRECISION_FLOOR, demo_frame
from fraudkernel.algogen.r4 import R4Config, run_r4

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
world = demo_frame()
cfg = R4Config(precision_floor=RULE_PRECISION_FLOOR)
scorer = LLMClient.replay(CASSETTES["r4"])          # no key, no network: every model answer comes from a cassette
rules = LLMClient.replay(CASSETTES["r1"])           # the rule proposals are the R1 recording
rep = run_r4(world, scorer, rules, cfg)
print(f"{len(world):,} events, {world.is_fraud.mean():.2%} fraud, scenario cnp_card_testing, seed 0")
print(f"model calls made: {scorer.calls + rules.calls}; spend: ${scorer.spent_usd + rules.spent_usd:.2f}")
print(f"scoring runs replayed: {len(rep.runs)}, all from the cassette: {all(r.source == 'cassette' for r in rep.runs)}")
print(f"review-day sample: {cfg.n_batches} queues of {cfg.batch_size} events, {rep.sample_fraud} frauds in all, "
      f"budget {cfg.budget} alerts per queue")
"""),
    md("""
## 1. What each arm is asked

**(a) The model scores.** It gets a queue of events as rows of point-in-time features, plus the same training-window
summary the rule proposer reads, and must return a fraud score for every row. Here is the exact prompt for the first queue.
The model is shown only a short list of fields; the code refuses any forbidden field before the prompt is built.
"""),
    code("""
from fraudkernel.algogen.r4 import SCORE_SYSTEM
print(SCORE_SYSTEM, "\\n")
print(rep.example_prompt[:2600], "...")
"""),
    md("""
**(b) The model proposes.** The same model writes rules in the R1 grammar. The R1 gate judges them on a window that comes
*before* the window the arms are compared on, against the precision floor you fixed in advance, with Holm correction and
Wilson bounds. Only admitted rules may raise an alert.

**(c) Gradient boosting.** scikit-learn's histogram booster, seeded and untuned, trained on the labels that had arrived by
the cutoff. It runs twice: on every point-in-time feature, and on only the fields the scoring model was shown (c').

**(b0) is a contrast, not an arm:** the same proposed rules with the gate switched off, to show what the gate decided.

## 2. Recall at the analyst budget
"""),
    code("""
cols = ["fraud", "alerts", "caught", "recall", "recall_low", "recall_high", "precision", "pr_auc"]
rep.arms[cols].round(3)
"""),
    code("""
for name, r in rep.arms.iterrows():
    print(f"{name:42s} caught {int(r.caught):2d} of {int(r.fraud)} frauds with {int(r.alerts)} alerts "
          f"(recall {r.recall:.2f}, 95% Wilson interval {r.recall_low:.2f} to {r.recall_high:.2f})")
print()
if rep.n_admitted_rules == 0:
    print("Arm (b) raises no alerts: the gate admitted none of the proposed rules (section 5), so its recall is zero by construction.")
print("PR-AUC pools scores across queues. The scoring model answers each queue in a separate call, so its scale can")
print("differ between queues; treat its PR-AUC as indicative. A rule indicator has one threshold, so PR-AUC is undefined (nan).")
"""),
    md("""
## 3. Cost and latency

Token counts are descriptive. The gateway's usage report counts only part of the prompt as input, so the table also shows
an estimate from prompt length. Notional dollars use illustrative list prices and never decide anything. Latency is
seconds per 1,000 events: for the model, the recorded wall-clock time of the scoring calls; for the booster and the rules,
the time of this run on this machine, which differs across computers.
"""),
    code("""
rep.cost.round(4)
"""),
    code("""
c = rep.cost
a, g = "(a) model scores", "(c) gradient boosting, all fields"
print(f"scoring {rep.sample_rows} events took {c.loc[a, 'model_calls']:.0f} model calls, about "
      f"{c.loc[a, 'seconds_per_1k_events']:.0f} s per 1,000 events and {c.loc[a, 'output_tokens']:.0f} output tokens")
print(f"gradient boosting scored 1,000 events in {c.loc[g, 'seconds_per_1k_events']:.3f} s after a one-time fit of "
      f"{c.loc[g, 'one_time_setup_s']:.1f} s")
print(f"the rule proposal cost {c.loc['(b) model proposes, code judges', 'model_calls']:.0f} call once; applying the rules "
      f"takes {c.loc['(b) model proposes, code judges', 'seconds_per_1k_events']:.5f} s per 1,000 events")
"""),
    md("""
## 4. Failure modes of the scoring arm

Code can parse a score but cannot check it. Every defect is counted, and a row without a usable score ranks last so it can
never take an alert. A parse failure is never retried or repaired. `hit_output_cap` marks an answer that was cut off at
the output allowance.
"""),
    code("""
rep.failures
"""),
    md("""
**Unstable scores.** Two queues were scored three times with the identical prompt. If the model were a stable function of
the row, the runs would agree.
"""),
    code("""
st = rep.stability
print(st.round(3).to_string(index=False))
ok = st[st.both_runs_complete]
print(f"\\n{len(st) - len(ok)} of {len(st)} run pairs involve a run that returned unusable scores and are left out below")
print(f"across the other {len(ok)} pairs: mean rank correlation {ok.spearman.mean():.2f}, lowest {ok.spearman.min():.2f}; "
      f"the {int(ok.top_k.iloc[0])} highest-scored rows agree on average on {ok.top_k_overlap.mean():.1f} rows")
"""),
    md("""
**Forbidden fields.** The R1 gate refuses a rule that reads a label or a case reference, by name, before any backtest. The
scoring arm has the same screen on its input, and it works: the screen refuses the field. The probe below bypasses it on
purpose, adding a ground-truth case reference to one queue, to show what a scorer does when nothing screens its input.
A rule-writing model cannot be probed this way, because the gate sees the rule text and rejects the field.
"""),
    code("""
lp = rep.leak_probe
print(f"input screen refused the case reference: {lp['screen_refused_the_field']}")
print(f"queue with {lp['fraud_in_queue']} frauds: caught {lp['caught_without_leak']} without the leaked field, "
      f"{lp['caught_with_leak']} with it; ROC AUC {lp['roc_auc_without_leak']:.2f} without, {lp['roc_auc_with_leak']:.2f} with")
verdict = "helped" if lp["caught_with_leak"] > lp["caught_without_leak"] else "did not help"
print(f"the leaked field {verdict} in this one probe; with no screen on the input, nothing in code would say either way")
bad = rep.gate.table[rep.gate.table.proposer == "scripted bad"]
print(f"scripted bad proposer: {len(bad)} proposals, {(bad.status == 'rejected_forbidden').sum()} refused for a forbidden "
      f"field, {(bad.status == 'rejected_grammar').sum()} refused by the grammar, {(bad.status == 'admitted').sum()} admitted")
llm = rep.gate.table[rep.gate.table.proposer == "llm rules"]
print(f"the model's own rules: {len(llm)} proposed, {(llm.status.str.startswith('rejected')).sum()} refused before testing")
"""),
    md("""
## 5. What the gate decided about the proposed rules
"""),
    code("""
t = rep.gate.table[rep.gate.table.proposer == "llm rules"]
t[["rule", "status", "test_alerts", "test_precision", "wilson_low", "p_adjusted", "reason"]].round(3)
"""),
    code("""
print(f"floor {rep.gate.floor:.0%}; gate window holds {rep.gate.n_test:,} events, {rep.gate.n_test_fraud} fraud; "
      f"{rep.n_proposed_rules} rules proposed, {rep.n_admitted_rules} admitted")
for n in rep.notes:
    print("note:", n)
"""),
    md("""
The review-day sample holds a fixed number of frauds per queue, so a rule that looks fine on it can still fall far below the
floor on a real day, where fraud is rare. This is why the gate judges on real prevalence, on an earlier window. The next table
repeats arms (b), (b0) and (c) on every calendar day of the evaluation window with a small fixed daily budget. The scoring
arm is not in it: scoring every event of the window would multiply the model calls.
"""),
    code("""
ew = rep.eval_window
print(f"{ew['events']:.0f} events over {ew['days']:.0f} days ({ew['events_per_day']:.0f} per day), {ew['fraud']:.0f} fraud; "
      f"daily budget {cfg.daily_budget_full} alerts, {cfg.daily_budget_full / ew['events_per_day']:.1%} of a day's events")
rep.full_window[["fraud", "alerts", "caught", "recall", "recall_low", "recall_high", "precision", "pr_auc"]].round(3)
"""),
    md("""
## 6. What the numbers say
"""),
    code("""
r = rep.arms
for name in r.index:
    print(f"{name:42s} recall {r.loc[name, 'recall']:.2f} at {cfg.budget} alerts per {cfg.batch_size}-event queue")
a, b, c = r.loc["(a) model scores"], r.loc["(b) model proposes, code judges"], r.loc["(c) gradient boosting, all fields"]
print()
print(f"model scoring recall {a.recall:.2f} versus gradient boosting {c.recall:.2f}, "
      f"with {int(rep.failures.loc['main', 'rows_unusable'])} unusable scores in "
      f"{int(rep.failures.loc['main', 'rows_scored'])} rows")
print(f"gated rules: {rep.n_admitted_rules} admitted of {rep.n_proposed_rules}, recall {b.recall:.2f}; "
      f"the same rules ungated reach recall {r.loc['(b0) contrast: same rules, no gate', 'recall']:.2f} on the sample")
"""),
    md(
        """
Read it plainly. Whatever the scoring arm returned was used as given: the code could rank scores, not vouch for them, and
repeat calls did not always agree (one repeat came back with no usable scores, and the others differed by a few hundredths). The proposing arm produced text that code could read, test and refuse, so its failures were visible
before any alert was raised, and the numbers above say how many proposals survived. A different recording, floor, budget or
world would change every figure; the structure of the comparison is what carries over.

**Next.** Swap in your own event table, set your own precision floor and budget in `R4Config`, and for live calls build
`LLMClient(mode="live")` with `pip install "fraudkernel[llm]"` and your own key. The client has a hard dollar cap that
defaults to one dollar.

"""
        + FOOT
    ),
]


R5 = [
    md("""
# Algogen recipe R5: a case summary where every fact must be in the evidence

A language model is good at writing a readable summary of a flagged case, and just as good at slipping in a number
that is not in the data. This notebook shows the Algogen pattern on that problem: **a model proposes, deterministic
code decides.**

The model gets a table of evidence rows (E0 is a summary row computed by code, E1 onward are the case's events) and writes a
short summary. Every sentence must cite the rows it relies on. Then plain code reads every number, date, time and
identifier in each sentence and keeps the sentence only if each one appears in the rows that sentence cites. A sentence
that fails is dropped from the published summary and listed, with the reason. Nothing is rewritten and the model is not
asked a second time.

**What this does not prove.** The check confirms that a sentence's numbers, dates and ids appear in the rows it cites. It
does not confirm that the sentence uses them correctly. It does not read words (merchant categories, rails), number
words ("seven") or relative times ("two hours later"). This is one synthetic world and one recording of one model.
"""),
    code("""
import textwrap
import pandas as pd
from fraudkernel.algogen import LLMClient
from fraudkernel.algogen.demo import CASSETTES, DEMO_CATEGORY_NAMES, demo_frame
from fraudkernel.algogen.r5 import (R5_SYSTEM, R5Config, check_sentence, llm_narrator, narrative_prompt,
                                    run_r5, scripted_bad_narrator, template_narrator)

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 110)
world = demo_frame()
print(f"{len(world):,} events, {world.is_fraud.mean():.2%} fraud, scenario cnp_card_testing, seed 0")

client = LLMClient.replay(CASSETTES["r5"])          # no key, no network: the draft comes from a cassette
report = run_r5(
    world,
    {"llm (recorded)": llm_narrator(client), "template (no model)": template_narrator,
     "scripted bad": scripted_bad_narrator},
    R5Config(), category_names=DEMO_CATEGORY_NAMES,
)
print("flagged accounts:", report.cases, "(an event in the top 1% of the simulator's own alert score)")
print(f"model calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
"""),
    md("""
## 1. The evidence and the exact question

The alert score is the simulator's legacy alert queue (a noisy hand-written rule score), not a trained model, so the
prompt is the same on every machine. Ground truth and labels that arrive later are never shown. Here is the evidence for the
first flagged account, then the exact prompt the model answered.
"""),
    code("""
case = report.cases[0]
ev = report.evidence[case]
print(ev.table_text())
"""),
    code("""
print(R5_SYSTEM, "\\n")
print(narrative_prompt(ev).split("Evidence:")[0])
"""),
    md("""
## 2. The rule, in four lines

1. A sentence with no citation is rejected, even if it holds no numbers, so every kept sentence is traceable.
2. Every number, date, time and identifier in the sentence must appear, written the same way, in a row the sentence cites.
3. A form the checker cannot read (`1.2k`, `January 6`, a range like `[E1-E3]`, a bare `E3`) is rejected, not guessed at.
4. Nothing is rewritten, repaired or retried. A rejected sentence is removed and shown.

## 3. The recorded model's draft, the published version, and what was dropped
"""),
    code("""
nc = report.checks[("llm (recorded)", case)]
print("DRAFT\\n" + textwrap.fill(nc.raw_text, 120), "\\n")
print("PUBLISHED\\n" + (textwrap.fill(nc.published, 120) if nc.published else "no sentence survived the check"))
audit = report.audit
audit[(audit.narrator == "llm (recorded)") & (audit.case == case)][["index", "kept", "reason", "cited", "offending", "sentence"]]
"""),
    code("""
dropped = audit[(audit.narrator == "llm (recorded)") & ~audit.kept]
print(f"{len(dropped)} sentence(s) dropped across all cases by the recorded model:")
dropped[["case", "reason", "offending", "sentence"]]
"""),
    md("""
In this recording every dropped sentence is of the unreadable-form kind: the model wrote a bare row label such as `E1`
inside the sentence, outside the brackets. Rule 3 refuses that form, so the numbers in the sentence were never compared with the
rows. The check refuses; it does not guess what the model meant.
"""),
    md("## 4. All narrators, all cases"),
    code("""
report.summary.drop(columns=["rejected"]).round(2)
"""),
    code("""
s = report.summary.groupby("narrator")[["sentences", "kept"]].sum()
for name, row in s.iterrows():
    print(f"{name:22s} kept {int(row.kept)} of {int(row.sentences)} sentences")
"""),
    md("""
## 5. The scripted bad narrator: each defect is caught, row by row

The first sentence is correct. Each later one has exactly one defect: an amount that is not in the table, a date one day off, an
id that does not exist, the right fact cited to the wrong row, a correct fact with no citation, a month-name date, and an
abbreviated amount.
"""),
    code("""
bad = audit[(audit.narrator == "scripted bad") & (audit.case == case)]
bad[["index", "kept", "reason", "offending", "found_in_uncited", "sentence"]]
"""),
    md("""
## 6. A known gap, shown on purpose

The check compares strings, not meaning. A number word is not a checkable string, and a number that happens to appear
somewhere in the cited row passes whatever it is claimed to be. Both sentences below are kept.
"""),
    code("""
first_row = [r for r in ev.table.index if r != "E0"][0]
amount = ev.table.loc[first_row, "amount"].replace("$", "").replace(",", "")
for text in (f"There were seven attempts [{first_row}].", f"The distance was {amount} km [{first_row}]."):
    c = check_sentence(text, ev)
    print("kept" if c.kept else "rejected", "|", text)
"""),
    md(
        """
**Next.** Run it live with `pip install "fraudkernel[llm]"` and your own key (`LLMClient(mode="live")`; the client has a hard
dollar cap that defaults to one dollar). Pass your own detector's scores with `run_r5(..., score=...)` to choose which
accounts are flagged.

"""
        + FOOT
    ),
]

R6 = [
    md("""
# Algogen recipe R6: which simulated attack variants slip past your detector?

On synthetic data, a language model proposes changes to the simulated fraud (for example "more of the fraud blends in
with honest customers"). Deterministic code checks each proposal with the simulator's own parameter ranges. The
simulator renders every accepted variant, your detector scores it, and the report ranks the variants by how much
recall at a fixed alert budget falls compared with the unchanged world. This is the Algogen pattern once more: **a model
proposes, deterministic code decides.**

The recipe is red-team only. It measures and stops. It does not retrain, re-weight or fix the detector; what to do about
a weak spot is a separate decision.

**What this does not prove.**
- One detector, two synthetic scenarios, three seeds. A drop here says how this detector reacts to these simulated changes,
  not how real fraud will change.
- The model can only move the parameters the simulator has. Changes the simulator cannot express, such as slower
  card-testing bursts or smaller test amounts, are not covered.
- The 0.10 drop that counts as "evades" is illustrative. The seed-spread table below shows how much recall
  moves on noise alone.
"""),
    code("""
import pandas as pd
from fraudkernel.algogen import LLMClient
from fraudkernel.algogen.demo import CASSETTES
from fraudkernel.algogen.detector import fit_detector
from fraudkernel.algogen.r6 import (HELD_FIXED, R6_SYSTEM, R6Config, grid_variant_proposer,
                                    llm_variant_proposer, run_r6, scripted_bad_variant_proposer, variant_prompt)
from fraudkernel.eval.splits import honest_split
from fraudkernel.sim import make

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 100); pd.set_option("display.max_rows", 60)
cfg = R6Config()
detectors = {}
for sc in cfg.scenarios:
    train = make(sc, seed=cfg.train_seed, n_events=cfg.n_events)
    detectors[sc] = fit_detector(train, seed=cfg.train_seed, train_frac=cfg.train_frac)
    visible = int(honest_split(train, train_frac=cfg.train_frac).y_train.sum())
    cutoff = pd.to_datetime(detectors[sc].cutoff_s, unit="s").date()
    print(f"{sc}: detector trained on events before {cutoff}, {visible} fraud labels visible at that date")

client = LLMClient.replay(CASSETTES["r6"])          # no key, no network: the proposals come from a cassette
report = run_r6(
    {"llm (recorded)": llm_variant_proposer(client), "grid (no model)": grid_variant_proposer,
     "scripted bad": scripted_bad_variant_proposer},
    cfg, detectors=detectors,
)
print(f"model calls made: {client.calls}; spend: ${client.spent_usd:.2f}")
by_seed = report.baseline.pivot(index="scenario", columns="seed", values="recall").round(3)
by_seed.rename_axis(columns="seed: recall at the 1% budget")
"""),
    code("""
sp = report.seed_spread.copy()
sp.insert(0, "row", "baseline (seed spread)")
sp.round(3)
"""),
    md("""
## 1. The exact question, and what may change

Only five existing simulator parameters may change. Every other parameter has a fixed reason to stay put, listed below, so a
drop in recall can be attributed to the fraud and not to a bigger base rate, a shifted time axis or different honest customers.
"""),
    code("""
print(R6_SYSTEM, "\\n")
print(variant_prompt("cnp_card_testing", cfg))
"""),
    code("""
pd.DataFrame({"parameter": list(HELD_FIXED), "held fixed because": list(HELD_FIXED.values())})
"""),
    md("## 2. What the recorded model proposed, and the verdict on each proposal"),
    code("""
from fraudkernel.algogen.r6 import validate_variant
raw = llm_variant_proposer(LLMClient.replay(CASSETTES["r6"]))("app_scam_mules", cfg)
rows = []
for r in raw:
    v, problems = validate_variant(r, "app_scam_mules")
    rows.append({"verdict": "accepted" if v else "rejected", "changes": r.get("changes"), "problems": "; ".join(problems)})
pd.DataFrame(rows)
"""),
    md("## 3. Every accepted variant, ranked by how far recall fell"),
    code("""
cols = ["rank", "id", "changes", "recall_baseline", "recall_variant", "recall_drop_mean", "recall_drop_min",
        "recall_drop_max", "drop_main_typology", "no_effect", "evades"]
res = report.results
res[cols].round(3)
"""),
    code("""
for r in res[res.evades].itertuples():
    print(f"{r.id}: recall fell from {r.recall_baseline:.2f} to {r.recall_variant:.2f} "
          f"(drop {r.recall_drop_mean:.2f}, seeds {r.recall_drop_min:.2f} to {r.recall_drop_max:.2f})")
if not res.evades.any():
    print("no variant met the evasion rule")
"""),
    md("""
`no_effect` is a measured flag, not a filter: the mule settings change nothing in the card-testing world, and the
table says so instead of hiding the row. `evades` needs a mean drop of at least 0.10 with a drop in every seed.
Compare the drops with the seed-spread table above before reading too much into any single row.

## 4. Model versus grid
"""),
    code("""
by = res.groupby("proposer").agg(variants=("id", "count"), evading=("evades", "sum"), top_drop=("recall_drop_mean", "max"))
print(by.round(3))
best = by.top_drop.idxmax()
print(f"\\nthe largest mean drop came from: {best} ({by.top_drop.max():.3f})")
print("evading variants: " + ", ".join(f"{p} {int(n)}" for p, n in by.evading.items()))
"""),
    md("""
The grid is a plain enumeration: each parameter alone at the low end and at the high end of its range, no model involved. If it
finds drops as large as the model's, that is worth knowing, and the table above shows who found what.

## 5. The scripted bad proposer: every proposal refused, none rendered
"""),
    code("""
bad = report.rejected[report.rejected.proposer == "scripted bad"]
print(f"{len(bad[bad.scenario == 'cnp_card_testing'])} of 8 proposals refused; rendered from this proposer:",
      int((res.proposer == "scripted bad").sum()))
bad[bad.scenario == "cnp_card_testing"][["raw", "problems"]]
"""),
    md(
        """
## 6. Plug in your own detector

Any object with `score(frame)` and a `cutoff_s` attribute works. If your model is a function that returns one score per
row, wrap it:

```python
mine = wrap_detector(lambda frame: my_model_scores(frame), cutoff_s=my_training_cutoff_seconds, name="mine")
run_r6({"llm": llm_variant_proposer(client)}, cfg, detectors={"cnp_card_testing": mine})
```

For live proposals build `LLMClient(mode="live")` with `pip install "fraudkernel[llm]"` and your own key. The client has a
hard dollar cap that defaults to one dollar.

"""
        + FOOT
    ),
]


def tidy(source: str) -> str:
    """Run a code cell through ruff format so the shipped notebooks pass the repo's format gate."""
    cmd = ["ruff", "format", "--stdin-filename", "cell.py", "-"]
    out = subprocess.run(cmd, input=source, capture_output=True, text=True, check=False)
    return (out.stdout if out.returncode == 0 and out.stdout.strip() else source).rstrip("\n")


def build(name: str, cells: list, run: bool = True) -> None:
    for cell in cells:
        if cell.cell_type == "code":
            cell.source = tidy(cell.source)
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
    import sys

    which = sys.argv[1:] or ["r1", "r2", "r3"]  # r4 to r6 are class (c), held: build them only when named
    books = {
        "r1": ("algogen_r1_rule_proposer.ipynb", R1), "r2": ("algogen_r2_feature_proposer.ipynb", R2),
        "r3": ("algogen_r3_case_to_scenario.ipynb", R3), "r4": ("algogen_r4_scores_vs_proposes.ipynb", R4),
        "r5": ("algogen_r5_grounded_narrative.ipynb", R5), "r6": ("algogen_r6_attack_variants.ipynb", R6),
    }  # fmt: skip
    for key in which:
        build(*books[key])
