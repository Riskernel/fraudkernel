"""Rebuild notebooks/01_the_creditcard_csv_trap.ipynb and execute it so the stored outputs match the code.

    python scripts/build_notebook01.py

The notebook runs one world live (about 20 seconds) and reads the 10-seed table from results/results.json, which
``scripts/make_results.py`` writes. It also writes docs/assets/headline.gif from that JSON. Prose that states a finding is
computed from the JSON in the cell above it, so the text follows the data.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb"

INTRO = """# What the model saw in training: protocols and the alert queue

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Riskernel/fraudkernel/blob/main/notebooks/01_the_creditcard_csv_trap.ipynb)

Most people learn fraud detection on Kaggle's `creditcard.csv`: shuffle all the rows, train on most, score the rest, read off an AUC
(section 8 runs that habit on the real file). This notebook asks one question about a world with late labels: **holding the test rows fixed, how much does recall at a 1% alert
queue depend on what the model was allowed to see in training?**

Five training protocols, one model (gradient boosting), the same final-period test rows for all five:

| protocol | trains on | labels it sees |
|---|---|---|
| `honest_time` | the past only | labels as known at the cutoff; a fraud not yet reported looks legitimate |
| `honest_exclude` | the past, minus the last 30 days before the cutoff | the same, but the immature window is dropped instead of labelled 0 |
| `matured_labels` | the same past rows | final observed labels (what you would know a year later) |
| `oracle` | the same past rows | ground truth |
| `naive_random` | a random sample of every row outside the test set, **including the rest of the final period** | final labels |

The test rows are a seeded random half of the final 40% of time. Every protocol except `honest_exclude` trains on the same number of rows (`honest_exclude` drops the last 30 days before the cutoff, so it trains on fewer; the `n_train` column in section 2 shows how many). So `matured_labels`
minus `honest_time` is the cost of label delay alone, `oracle` minus `matured_labels` is the cost of label noise and unreviewed fraud, and
`naive_random` minus `honest_time` is what the `creditcard.csv` habit (future neighbours in training, final labels) adds. The older comparison,
a random 30% of all weeks against the last 40% of time, scores the two protocols on **different rows**; it is kept as a secondary view
(`legacy_*` in `results/results.json`) and is not the headline.

Everything is simulated and seeded. Numbers in the text are computed by the cell above them. Simulator history (`docs/design.md`, section 3.6):
the realism blend was added after a first score table showed AUC near 1.000 in every scenario, and the `app_scam_mules` parameters were changed after a
first run showed that scenario perfectly separable. A test keeps that scenario's honest AUC below 0.99 at seed 0. **That ceiling was set after the
re-parameterisation, so no number that sits near it is used as a headline here.** Entity ids are randomly relabelled after generation, so no id range
carries the label."""

SETUP = """try:
    import fraudkernel
except ImportError:  # on Colab: install from the repo (use the PyPI name once released)
    %pip install -q "fraudkernel[ml,viz] @ git+https://github.com/Riskernel/fraudkernel"
    import fraudkernel

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from fraudkernel import _results
from fraudkernel.baselines import GradientBoosting
from fraudkernel.eval import compare_protocols
from fraudkernel.features import build_features

# The four scenarios fixed at v0.1, before the other two existed; the six-scenario table is results/score_table.md.
SCENARIOS = ["cnp_card_testing", "app_scam_mules", "ato_payout_change", "promo_abuse"]


def read_result(name):
    # results/<name> next to the notebook if it exists (a repository checkout), else the copy packaged with fraudkernel (Colab)
    return _results.load(name, Path("results") / name, Path("..") / "results" / name)


print(fraudkernel.__version__, SCENARIOS)"""

LIVE = """# One world, live: gradient boosting on point-in-time features plus the raw observable columns.
X = build_features(df, include_raw=True)
res = compare_protocols(df, X, [GradientBoosting], budget=0.01, seed=0)
cols = ["protocol", "n_train", "test_fraud", "test_cases", "auc", "pr_auc", "recall_at_budget", "dollar_recall", "case_recall"]
display(res[cols].round(3).set_index("protocol"))
print("dollar_recall is weighted by loss_usd (the victim payment once), not by every mule hop's amount.")
h0 = res[res.protocol == "honest_time"].iloc[0]
n_seeds_table = len(read_result("results.json")["seeds"])
print(f"This test window holds {int(h0.test_cases)} fraud cases ({int(h0.test_fraud)} fraud events); one draw like this is noise, so read the rows above for how the code works, not for which protocol wins. "
      f"The evidence is the {n_seeds_table}-seed table in section 3.")"""

TABLE = """# The 10-seed table. scripts/make_results.py writes it; this cell only reads it.
R = read_result("results.json")  # the local file when present, else the copy shipped with the package
if R:
    H = R["headline"]
    n_seeds = len(R["seeds"])
    f = lambda d: f"{d['mean']:.2f} ± {d['sd']:.2f}"
    rows = ["| scenario | honest | honest_exclude | matured_labels | oracle | naive_random | max recall | test fraud events | test fraud cases (min) |", "|---|---|---|---|---|---|---|---|---|"]
    for sc in SCENARIOS:
        h = H[sc]
        rows.append(f"| `{sc}` | {f(h['recall_honest'])} | {f(h['recall_honest_exclude'])} | {f(h['recall_matured'])} | {f(h['recall_oracle'])} | {f(h['recall_naive'])} | {f(h['max_recall'])} | {h['test_fraud']['mean']:.0f} | {h['test_cases']['mean']:.1f} ({min(h['test_cases']['per_seed']):.0f}) |")
    display(Markdown(f"Recall at a 1% queue, mean ± sd over {n_seeds} seeds ({R['n_events']:,} events per world), gradient boosting, same test rows within a seed:\\n\\n" + "\\n".join(rows)))"""

GAPS = """if R is not None:
    names = {"label_delay": "label delay (matured_labels minus honest)", "label_noise": "label noise and unreviewed fraud (oracle minus matured_labels)",
             "naive_vs_honest": "the creditcard.csv habit (naive_random minus honest)", "immature_exclusion": "dropping the immature window (honest_exclude minus honest)"}
    rows = ["| scenario | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
    for sc in SCENARIOS:
        cells = []
        for k in names:
            g = H[sc]["gaps"][k]
            cells.append(f"{g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]" + (" (interval includes 0)" if g["crosses_zero"] else "") + f"; {g['n_positive']} of {g['n_seeds']} seeds positive")
        rows.append(f"| `{sc}` | " + " | ".join(cells) + " |")
    display(Markdown("Seed-paired differences in event-level recall with a 95% interval across seeds (per cell, uncorrected for the number of cells):\\n\\n" + "\\n".join(rows)))
    rows = ["| scenario | case recall, naive minus honest | case recall, label delay | dollar recall, naive minus honest |", "|---|---|---|---|"]
    for sc in SCENARIOS:
        U = H[sc]["unit_gaps"]
        cell = lambda g: f"{g['mean']:+.2f}" + (" (interval includes 0)" if g["crosses_zero"] else f" [{g['lo']:+.2f}, {g['hi']:+.2f}]") + f"; {g['n_positive']} of {g['n_seeds']} seeds positive"
        rows.append(f"| `{sc}` | {cell(U['case_recall']['naive_vs_honest'])} | {cell(U['case_recall']['label_delay'])} | {cell(U['dollar_recall']['naive_vs_honest'])} |")
    display(Markdown("The same gaps at the unit of a fraud case (caught if any event is alerted) and of dollars:\\n\\n" + "\\n".join(rows)))
    clear = [(sc, k) for sc in SCENARIOS for k in ("label_delay", "naive_vs_honest") if not H[sc]["gaps"][k]["crosses_zero"] and H[sc]["gaps"][k]["mean"] > 0]
    unclear = [(sc, k) for sc in SCENARIOS for k in ("label_delay", "naive_vs_honest") if H[sc]["gaps"][k]["crosses_zero"]]
    min_cases = min(min(H[sc]["test_cases"]["per_seed"]) for sc in SCENARIOS)
    display(Markdown(
        f"**What this says.** In {len(clear)} of {2 * len(SCENARIOS)} (scenario, gap) cells the model that sees more (matured labels, or future neighbours) beats the honest one with an interval that excludes zero; "
        f"in {len(unclear)} the interval includes zero, so the data does not support a direction. Every test window holds at least {min_cases:.0f} whole fraud cases, so these are not single-case flukes, "
        "but the gaps still differ by world and the intervals are per cell. "
        "These gaps are for the point-in-time model with a label-derived feature; the raw-columns-only table below shows what survives a different feature set."
    ))
    st_rows = {(r["scenario"], r["protocol"]): r["n_train"] for r in R["score_table"] if r["baseline"] == "gradient_boosting"}
    ex = []
    for sc in SCENARIOS:
        g = H[sc]["gaps"]["immature_exclusion"]
        cut = 1 - st_rows[(sc, "honest_exclude")] / st_rows[(sc, "honest_time")]
        ex.append(f"`{sc}` {g['mean']:+.2f}" + (" (interval includes 0)" if g["crosses_zero"] else f" [{g['lo']:+.2f}, {g['hi']:+.2f}]") + f", {cut:.0%} fewer training rows")
    display(Markdown(
        "**About `honest_exclude`.** Dropping the immature window removes the last 30 days before the cutoff, which are the newest rows and a share of all training rows (shown per world). "
        "Its gap to `honest_time` (`honest_exclude` minus `honest`) is " + "; ".join(ex) + ". "
        "The comparison cannot separate the lost rows from the lost recency, so it is not a verdict on the textbook protocol; it only shows that dropping young rows is not free."
    ))
    HR = R["headline_raw"]
    rows = ["| scenario | model | honest | matured_labels | oracle | naive_random | label delay | label noise | naive minus honest |", "|---|---|---|---|---|---|---|---|---|"]
    for sc in SCENARIOS:
        for label, HH in (("point-in-time + raw", H), ("raw columns only", HR)):
            h = HH[sc]
            g = lambda k, h=h: f"{h['gaps'][k]['mean']:+.2f}" + (" (interval includes 0)" if h["gaps"][k]["crosses_zero"] else f" [{h['gaps'][k]['lo']:+.2f}, {h['gaps'][k]['hi']:+.2f}]")
            rows.append(f"| `{sc}` | {label} | {f(h['recall_honest'])} | {f(h['recall_matured'])} | {f(h['recall_oracle'])} | {f(h['recall_naive'])} | {g('label_delay')} | {g('label_noise')} | {g('naive_vs_honest')} |")
    display(Markdown("**The same protocols with two feature sets**, so no gap rests on one baseline. `raw columns only` has no rolling windows and no label feature:\\n\\n" + "\\n".join(rows)))"""

AUCSEC = """if R is not None:
    rows = ["| scenario | AUC honest | PR-AUC honest | recall@1% honest | dollar recall (loss_usd) | case recall | alerted within 1h of the first fraud event | within 24h | before the last fraud event |", "|---|---|---|---|---|---|---|---|---|"]
    for sc in SCENARIOS:
        h = H[sc]
        rows.append(f"| `{sc}` | {h['auc_honest']['mean']:.3f} | {f(h['pr_auc_honest'])} | {f(h['recall_honest'])} | {f(h['dollar_recall_honest'])} | {f(h['case_recall_honest'])} | {f(h['case_within_1h_honest'])} | {f(h['case_within_24h_honest'])} | {f(h['case_before_exit_honest'])} |")
    display(Markdown("\\n".join(rows)))
    aucs = [H[sc]["auc_honest"]["mean"] for sc in SCENARIOS]
    ceil = [sc for sc in SCENARIOS if H[sc]["case_recall_honest"]["mean"] >= 0.97]
    display(Markdown(f"Honest AUC runs from {min(aucs):.3f} to {max(aucs):.3f}, and it does not rank the worlds the way recall at the queue does. "
        f"Case recall (a case counts as caught if any of its events is alerted) is above event recall because one alerted probe is enough; it is at least 0.97 in {len(ceil)} of {len(SCENARIOS)} worlds, "
        "which is a ceiling: a metric pinned at its maximum cannot show a protocol gap. The three right-hand columns say how early the alert comes, which is where the worlds differ."))"""

TYP = """typ_cols = [c for c in res.columns if c.startswith("recall[")]
t = res[res.protocol == "honest_time"][typ_cols].round(3)
t.columns = [c[7:-1] for c in t.columns]
t.dropna(axis=1, how="all")"""

PICTURE = """from PIL import Image
import io
import hashlib
import textwrap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if R is None:
    print("no results.json: skipping the picture")
else:
    out = Path("../docs/assets") if Path("../docs").exists() else Path("docs/assets")
    labels = ["\\n".join(textwrap.wrap(s.replace("_", " "), 12)) for s in SCENARIOS]
    x = np.arange(len(SCENARIOS))
    ink, red, blue, grey = "#1f2937", "#c0392b", "#2c7fb8", "#9ca3af"

    def val(k, field="mean"):
        return np.array([H[sc][k][field] for sc in SCENARIOS])

    pale = [i for i, sc in enumerate(SCENARIOS) if sc == "app_scam_mules"]  # re-parameterised world: no headline number

    def dim(bars):
        for i in pale:
            for b in bars:
                b[i].set_alpha(0.3)
        return bars

    def frame(draw):
        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=100)
        handles = draw(ax)  # explicit full-colour handles, so the pale world never tints the legend
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, 1.08)
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            fontsize=7.5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.035 if pale else 0.0),
        )
        if pale:
            fig.text(
                0.01,
                0.01,
                "Pale bars: app scam mules is not a headline world (re-parameterised after a perfectly separable first build).",
                fontsize=6.5,
                color=grey,
            )
        fig.tight_layout(rect=(0, 0.1 if pale else 0.07, 1, 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("P", palette=Image.ADAPTIVE)

    def f1(ax):
        b1 = ax.bar(x - 0.19, val("auc_honest"), 0.38, color=grey, label="AUC")
        b2 = ax.bar(
            x + 0.19,
            val("recall_honest"),
            0.38,
            yerr=val("recall_honest", "sd"),
            color=red,
            label="recall at a 1% queue",
            capsize=3,
        )
        dim([b1, b2])
        ceil = val("max_recall")
        ax.hlines(ceil, x + 0.19 - 0.22, x + 0.19 + 0.22, color=ink, linewidth=2, label="max recall a 1% queue allows", zorder=5)
        ax.set_title("Honest time split: a high AUC does not mean the queue catches the fraud", fontsize=9)
        return [
            Patch(color=grey, label="AUC"),
            Patch(color=red, label="recall at a 1% queue"),
            Line2D([0], [0], color=ink, linewidth=2, label="max recall a 1% queue allows"),
        ]

    def f2(ax):
        protocols = [
            ("recall_honest", "honest", red),
            ("recall_matured", "matured labels", blue),
            ("recall_oracle", "oracle labels", ink),
            ("recall_naive", "naive random", grey),
        ]
        for i, (k, lab, c) in enumerate(protocols):
            dim([ax.bar(x + (i - 1.5) * 0.2, val(k), 0.2, yerr=val(k, "sd"), color=c, label=lab, capsize=2)])
        ax.set_title(f"Same test rows, four training protocols (mean ± sd, {len(R['seeds'])} seeds)", fontsize=9)
        return [Patch(color=c, label=lab) for _, lab, c in protocols]

    def f3(ax):
        b1 = ax.bar(x - 0.19, val("recall_honest"), 0.38, color=red, label="event recall")
        b2 = ax.bar(
            x + 0.19,
            val("dollar_recall_honest"),
            0.38,
            yerr=val("dollar_recall_honest", "sd"),
            color=blue,
            label="dollar recall (loss_usd)",
            capsize=3,
        )
        dim([b1, b2])
        ax.set_title("Event recall and dollar recall are different questions", fontsize=9)
        return [Patch(color=red, label="event recall"), Patch(color=blue, label="dollar recall (loss_usd)")]

    frames = [frame(f1), frame(f2), frame(f3)]
    frames[0].save(
        out / "headline.gif", save_all=True, append_images=frames[1:], duration=[2600, 3200, 2600], loop=0, optimize=True
    )
    print("wrote", out / "headline.gif", [fr.size for fr in frames])
    # Freshness stamp: a hash of this very cell's source (IPython keeps the executed text in _ih). tests/test_notebook01_stamp.py
    # compares it with the stored cell source, so editing the drawing code without re-executing the notebook fails the gate.
    print("drawing-code stamp:", hashlib.sha256(get_ipython().user_ns["_ih"][-1].encode()).hexdigest()[:12])"""

CC = """# The real creditcard.csv: scripts/creditcard_split.py downloads it from OpenML at run time and writes results/creditcard_split.json.
try:
    C = read_result("creditcard_split.json")
except FileNotFoundError:
    C = None
    display(Markdown("No `creditcard_split.json` is available. Run `python scripts/creditcard_split.py` (needs network)."))
if C is not None:

    g = C["gap_random_minus_time"]["recall"]
    r, t = C["random"]["recall_at_budget"], C["time"]["recall_at_budget"]
    verdict = ("its interval across seeds includes 0, so on this file the effect is not detected" if g["crosses_zero"]
               else f"interval [{g['lo']:+.2f}, {g['hi']:+.2f}]")
    display(Markdown(
        f"Real ULB data ({C['rows']:,} rows, {C['fraud']} fraud, two days), same baseline, recall at a {C['budget']:.0%} queue: random 70/30 split "
        f"**{r['mean']:.2f}**, time-ordered split **{t['mean']:.2f}** (mean of {len(C['seeds'])} seeds). Random minus time is {g['mean']:+.2f}; {verdict}. "
        "The two splits also test on different rows, so this is a check of the habit on real data, not a clean measurement of leakage. "
        "The simulated worlds above are where the protocols share a test set."
    ))"""

TAKE = """## What to take away

* Do not report AUC alone. Report recall at the alert budget your team can review, dollar-weighted recall on actual loss, case recall, and false positives per true positive, from a time split that says how it treats immature labels.
* Compare protocols on the same test rows. Scoring them on different windows mixes the protocol with the window, which is exactly what the older comparison did.
* How much label delay and the `creditcard.csv` habit cost depends on the world and on the feature set, and some intervals include zero. Read the tables above, not a slogan.
* Change a simulator option (`fraudkernel.make(..., friendly_fraud_rate=0.01)`, `label_maturity_days=...`) and rerun to see how fragile your own conclusion is.

Simulator defaults are illustrative, not measured on any institution. By Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)."""


def build() -> nbf.NotebookNode:
    old = nbf.read(NB, as_version=4)
    keep = {i: old.cells[i] for i in (3, 4, 13)}
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(INTRO),
        code(SETUP),
        md("## 1. One world: card-not-present fraud with late labels"),
        code("".join(keep[3].source)),
        code("".join(keep[4].source)),
        md("## 2. One world, five training protocols, the same test rows"),
        code(LIVE),
        md("## 3. Ten seeds"),
        code(TABLE),
        code(GAPS),
        md("## 4. What AUC hides"),
        code(AUCSEC),
        md("## 5. Why label delay matters: what the model can see on retrain day"),
        code("res0 = df\n" + "".join(keep[13].source).split("res0 = df\n", 1)[1]),
        md("## 6. Recall per typology at a 1% budget (honest, this world)"),
        code(TYP),
        md("## 7. The headline picture (also the README animation)"),
        code(PICTURE),
        md("## 8. The same comparison on the real creditcard.csv"),
        code(CC),
        md(TAKE),
    ]
    # the live cell needs `df`; cell 3 defines it. Setup first, world second.
    nb = nbf.v4.new_notebook(cells=cells, metadata=old.metadata)
    return nb


def main() -> None:
    nb = build()
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, NB)
    # The committed notebook is ruff-formatted (the gate checks it). Every cell is already stable under it, so this changes the
    # other cells' layout only; the picture cell's source (and so its stamp) is identical before and after.
    subprocess.run(["ruff", "format", str(NB)], check=True)
    print("wrote", NB)


if __name__ == "__main__":
    main()
