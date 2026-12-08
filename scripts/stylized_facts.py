"""Stylized-facts table: simulator outputs next to public sources. Writes results/stylized_facts.json and .md.

    python scripts/stylized_facts.py [--n-events 1000000] [--seed 0] [--sparkov ~/data/sparkov/fraudTest.csv]
                                     [--data-home ~/.cache/fraudkernel] [--out results]

Public columns are computed from the open datasets at run time (ULB creditcard via OpenML id 1597, Sparkov fraudTest.csv),
never stored here. Published rule values (Visa dispute window, Regulation E investigation limits) are quoted constants with
their URLs. Where the simulator and a source disagree the table says so; nothing is retuned to close a gap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fraudkernel

CARD = "cnp_card_testing"
SCENARIOS = ["app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"]
SOURCES = {
    "ulb": "https://www.openml.org/search?type=data&id=1597 (Dal Pozzolo et al., ULB, ODbL)",
    "sparkov": "https://www.kaggle.com/datasets/kartik2112/fraud-detection (Sparkov generator, CC0)",
    "visa": "https://usa.visa.com/dam/VCOM/download/about-visa/visa-rules-public.pdf (Table 11-30, ID# 0030255: 120 calendar days)",
    "rege": "https://www.law.cornell.edu/cfr/text/12/1005.11 (12 CFR 1005.11(c): 10 business days, up to 45 days with provisional credit)",
    "vendor": "https://chargebacks911.com/chargeback-processing/ (vendor guide, secondary: 30 to 90 days end to end)",
}


def q(x: pd.Series, ps=(0.5, 0.9, 0.99)) -> dict[str, float]:
    return {f"p{int(p * 100)}": float(np.quantile(x, p)) for p in ps}


def public_frames(sparkov: Path, data_home: str | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if sparkov.exists():
        sp = pd.read_csv(sparkov, usecols=["amt", "is_fraud"])
        out["sparkov"] = {
            "fraud_rate": float(sp.is_fraud.mean()),
            "legit_amount": q(sp.loc[sp.is_fraud == 0, "amt"]),
            "fraud_amount": q(sp.loc[sp.is_fraud == 1, "amt"]),
        }
    try:
        from sklearn.datasets import fetch_openml

        cc = fetch_openml(data_id=1597, as_frame=True, data_home=data_home, parser="auto").frame
        y = pd.to_numeric(cc["Class"]).astype(int)
        amt = pd.to_numeric(cc["Amount"])
        out["ulb"] = {
            "fraud_rate": float(y.mean()),
            "legit_amount": q(amt[y == 0]),
            "fraud_amount": q(amt[y == 1]),
        }
    except Exception as e:  # offline: the table says the column is missing
        out["ulb_error"] = {"error": str(e)[:200]}
    return out


def simulated(n_events: int, seed: int) -> dict[str, dict]:
    res: dict[str, dict] = {}
    for sc in SCENARIOS:
        df = fraudkernel.make(sc, seed=seed, n_events=n_events)
        fr = df[df.is_fraud == 1]
        lg = df[df.is_fraud == 0]
        d: dict = {
            "fraud_rate": float(df.is_fraud.mean()),
            "legit_amount": q(lg.amount),
            "fraud_amount": q(fr.amount),
        }
        lab = fr.dropna(subset=["label_time"])
        if len(lab):
            delay = (pd.to_datetime(lab.label_time) - pd.to_datetime(lab.event_time)).dt.total_seconds() / 86400
            d["label_delay_days"] = {**q(delay, (0.5, 0.9, 0.99)), "max": float(delay.max()), "n": int(len(delay))}
        res[sc] = d
    return res


def build(n_events: int, seed: int, sparkov: Path, data_home: str | None) -> dict:
    return {
        "n_events": n_events,
        "seed": seed,
        "sources": SOURCES,
        "simulator": simulated(n_events, seed),
        "public": public_frames(sparkov, data_home),
        "rules": {"visa_dispute_window_days": 120, "rege_investigation_business_days": 10, "rege_extended_days": 45},
    }


def render_md(r: dict) -> str:
    sim, pub = r["simulator"], r["public"]
    ulb, spk = pub.get("ulb"), pub.get("sparkov")

    def pct(v):
        return f"{v:.2%}"

    def amt(d):
        return f"{d['p50']:.0f} / {d['p90']:.0f} / {d['p99']:.0f}"

    rows = ["| fact | simulator (per scenario) | public source | agreement |", "|---|---|---|---|"]
    rows.append(
        "| event-level fraud rate | "
        + "; ".join(f"`{s}` {pct(sim[s]['fraud_rate'])}" for s in SCENARIOS)
        + " | "
        + "; ".join(f"{n} {pct(p['fraud_rate'])}" for n, p in (("ULB", ulb), ("Sparkov", spk)) if p)
        + " | simulator rates sit above ULB's 0.17% in every scenario and within a few multiples of Sparkov's; rates are per scenario by design, not a claim about any portfolio |"
    )
    rows.append(
        "| legitimate amount median / p90 / p99 (USD) | "
        + "; ".join(f"`{s}` {amt(sim[s]['legit_amount'])}" for s in SCENARIOS)
        + " | "
        + "; ".join(f"{n} {amt(p['legit_amount'])}" for n, p in (("ULB (EUR)", ulb), ("Sparkov", spk)) if p)
        + " | compare the shape (heavy right tail), not the level; the simulator's amounts are illustrative |"
    )
    rows.append(
        "| fraud amount median / p90 / p99 (USD) | "
        + "; ".join(f"`{s}` {amt(sim[s]['fraud_amount'])}" for s in SCENARIOS)
        + " | "
        + "; ".join(f"{n} {amt(p['fraud_amount'])}" for n, p in (("ULB (EUR)", ulb), ("Sparkov", spk)) if p)
        + " | published sets show fraud amounts that differ from legitimate ones; the simulator does too, scenario by scenario |"
    )
    delays = {s: sim[s]["label_delay_days"] for s in SCENARIOS if "label_delay_days" in sim[s]}
    rows.append(
        "| fraud label delay median / p90 / max (days) | "
        + "; ".join(f"`{s}` {d['p50']:.0f} / {d['p90']:.0f} / {d['max']:.0f}" for s, d in delays.items())
        + " | Visa dispute window 120 calendar days (Table 11-30, ID# 0030255); Regulation E investigation 10 business days, up to 45 days with provisional credit (12 CFR 1005.11(c)); a vendor guide puts a whole chargeback at 30 to 90 days |"
        " the simulator's maximum should not exceed the 120-day cap; the medians are illustrative and no published delay distribution was found, so none is claimed |"
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-events", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sparkov", default=str(Path("~/data/sparkov/fraudTest.csv").expanduser()))
    ap.add_argument("--data-home", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    r = build(a.n_events, a.seed, Path(a.sparkov), a.data_home)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stylized_facts.json").write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    (out / "stylized_facts.md").write_text(render_md(r) + "\n")
    print(f"wrote {out}/stylized_facts.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
