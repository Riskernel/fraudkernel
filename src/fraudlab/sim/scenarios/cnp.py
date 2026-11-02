"""Card-not-present fraud with card testing.

Three fraud typologies, all on ``card_cnp``:

* ``card_testing``: bots run bursts of tiny charges on a weakly protected merchant (a donation
  form, a digital-goods shop) to find which stolen card numbers are live. Hosted on a few
  shared attacker devices behind popular proxy IPs.
* ``card_cashout``: the cards that survived testing are used for one large purchase hours later.
* ``stolen_card``: one-off fraud on a stolen card from an attacker device.

Mix and sizes are illustrative (docs/design.md, section 3.1).
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
    ETYPE,
    RAIL,
    expand,
    fit_sizes,
    legit_identity,
    make_population,
    part,
    pick,
    sample_times,
    zipf_cdf,
)  # fmt: skip
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.01
DEFAULT_FRIENDLY_FRAUD_RATE = 0.003
# merchant category = merchant_id % 8; median basket in dollars per category (illustrative)
CATEGORIES = ["grocery", "food_delivery", "electronics", "digital_goods", "travel", "donation",
              "apparel", "subscription"]  # fmt: skip
_CAT_MEDIAN = np.array([55.0, 32.0, 380.0, 22.0, 420.0, 25.0, 70.0, 14.0])
_WEAK = (3, 5)  # digital_goods, donation: weak controls, favourite card-testing targets
_HIGH_VALUE = (2, 3, 4)  # electronics, digital goods, travel: cash-out targets
_MIX = {"card_testing": 0.55, "card_cashout": 0.15, "stolen_card": 0.30}


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_acc = max(200, n // 12)
    pop = make_population(rng, n_acc)
    n_merch = max(80, n // 400)
    merch_cdf = zipf_cdf(n_merch, 0.9)
    cat_of = np.arange(n_merch) % 8
    weak = np.flatnonzero(np.isin(cat_of, _WEAK))
    high = np.flatnonzero(np.isin(cat_of, _HIGH_VALUE))
    n_rings = max(2, n // 20_000)
    att_dev = pop.dev_attacker_base  # attacker devices live above the legit device ids

    def attacker_ip(k):
        return pop.ip_proxy_base + pick(rng, pop.proxy_cdf, k)

    n_fraud = int(n * fraud_rate)
    parts = []

    # ---- card testing bursts -----------------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * _MIX["card_testing"]), 30, 0.8, 5, 400)
    case, _ = expand(sizes)
    nt = case.size
    if nt:
        t0 = rng.uniform(0.02 * H, 0.92 * H, sizes.size)
        span = np.clip(rng.lognormal(np.log(1200.0), 0.8, sizes.size), 60.0, 6 * 3600.0)
        ring = rng.integers(0, n_rings, sizes.size)
        merchant = weak[rng.integers(0, weak.size, sizes.size)]
        t = t0[case] + span[case] * rng.random(nt)
        amount = rng.choice([0.5, 1.0, 1.0, 1.0, 2.0, 5.0], nt)
        test = part(
            nt, "card_testing",
            t=t, account=rng.integers(0, n_acc, nt),  # random card numbers, not activity-weighted
            device=att_dev + ring[case] * 8 + rng.integers(0, 3, nt), ip=attacker_ip(nt),
            cp=merchant[case], cp_type=CPT["merchant"], etype=ETYPE["purchase"],
            rail=RAIL["card_cnp"], amount=amount,
            geo=rng.lognormal(np.log(4000.0), 0.7, nt), sess=rng.uniform(2, 12, nt),
            category=cat_of[merchant[case]], case=case,
        )  # fmt: skip
        parts.append(test)
        # ---- cash-out on the cards that tested live ---------------------------------------
        n_cash = int(n_fraud * _MIX["card_cashout"])
        sel = np.flatnonzero(rng.random(nt) < min(1.0, n_cash / nt))
        k = sel.size
        m = high[rng.integers(0, high.size, k)]
        parts.append(
            part(
                k, "card_cashout",
                t=np.minimum(t[sel] + rng.lognormal(np.log(6 * 3600.0), 0.8, k), H - 1.0),
                account=test["account"][sel], device=test["device"][sel], ip=attacker_ip(k),
                cp=m, cp_type=CPT["merchant"], etype=ETYPE["purchase"], rail=RAIL["card_cnp"],
                amount=np.maximum(30.0, rng.lognormal(np.log(350.0), 0.7, k)),
                geo=rng.lognormal(np.log(4000.0), 0.7, k), sess=rng.uniform(20, 90, k),
                category=cat_of[m],
            )
        )  # fmt: skip

    # ---- one-off stolen cards --------------------------------------------------------
    n_sc = int(n_fraud * _MIX["stolen_card"])
    if n_sc:
        m = high[rng.integers(0, high.size, n_sc)]
        ring = rng.integers(0, n_rings, n_sc)
        parts.append(
            part(
                n_sc, "stolen_card",
                t=sample_times(rng, n_sc, cfg.horizon_days), account=rng.integers(0, n_acc, n_sc),
                device=att_dev + ring * 8 + rng.integers(0, 3, n_sc), ip=attacker_ip(n_sc),
                cp=m, cp_type=CPT["merchant"], etype=ETYPE["purchase"], rail=RAIL["card_cnp"],
                amount=np.maximum(20.0, rng.lognormal(np.log(180.0), 0.9, n_sc)),
                geo=rng.lognormal(np.log(3000.0), 0.8, n_sc), sess=rng.uniform(15, 120, n_sc),
                category=cat_of[m],
            )
        )  # fmt: skip

    # ---- legitimate traffic ------------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    acct = pick(rng, pop.activity_cdf, nl)
    dev, ip = legit_identity(rng, pop, acct)
    mer = pick(rng, merch_cdf, nl)
    cat = cat_of[mer]
    geo = rng.exponential(15.0, nl)
    far = rng.random(nl) < 0.05
    geo[far] = rng.lognormal(np.log(600.0), 0.8, far.sum())
    legit = part(
        nl, "legit",
        t=sample_times(rng, nl, cfg.horizon_days), account=acct, device=dev, ip=ip, cp=mer,
        cp_type=CPT["merchant"], etype=ETYPE["purchase"], rail=RAIL["card_cnp"],
        amount=np.maximum(0.5, rng.lognormal(np.log(_CAT_MEDIAN[cat]), 0.9)),
        geo=geo, sess=rng.lognormal(np.log(180.0), 0.6, nl), category=cat,
    )  # fmt: skip
    parts.append(legit)
    ff_eligible = np.concatenate([np.zeros(n_fr, bool), np.ones(nl, bool)])
    return parts, ff_eligible
