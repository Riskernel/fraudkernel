"""Credit card bust-out.

A bust-out identity behaves like a good customer for weeks and then spends the whole line and never
repays. Every fraud identity (one ``case_id``) goes through three stages, recorded in ``hop``:

* stage 0, build-up: small everyday purchases, paid off in full on time;
* stage 1, pump: one large credit-limit increase (the issuer sees a customer in good standing);
* stage 2, run-up: a burst of large charges, mostly at a ring's few sham merchants, adding up to
  about the new limit; no payment ever follows.

Identities belong to rings that share a few devices, proxy IPs and sham merchants. Honest customers
are noisier than the textbook story: some carry a balance and pay in part, some get limit increases,
and a few spend a lot in one week (a wedding, a move, a trip).

The label process is the point of the scenario: the issuer learns the identity was fake only at
charge-off, months after the last run-up charge (``LabelSpec.anchor_end``), so no report-sourced label
exists for any event of an identity until the loss is already done.

Every default is illustrative, set for plausibility and fixed before any notebook ran (docs/design.md,
section 3.7). The U.S. Federal Reserve describes busting out as "maxing out a line of credit with no
intention to repay"; the stage lengths, amounts and shares below are not measured on any issuer.
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
    DAY,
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

DEFAULT_FRAUD_RATE = 0.02
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
_EVENTS_PER_IDENTITY = 19  # about 8 + 3 + 1 + 6, used to size the number of identities
_SHAM_BASE = 5_000_000  # sham merchant ids, clear of the ordinary merchant range
_LUXURY = 7  # merchant category used for luxury goods and jewellery (illustrative label)
_RING_MEDIAN, _RING_SIGMA = 12.0, 0.6  # identities per ring (illustrative)
_SHAM_SHARE = 0.7  # share of run-up charges at the ring's sham merchants (illustrative)
_PAY_PER_MONTH_CAP = 0.3  # honest payments never exceed this share of honest events
_BURST_USER_RATE = 0.04  # honest users with a one-week spending burst (illustrative)
_LIMIT_USER_RATE = 0.12  # honest users who get a limit increase (illustrative)
_FULL_PAYER_RATE = 0.55  # honest users who pay the statement in full (illustrative)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud
    U = max(50, n_legit // 20)
    pop = make_population(rng, U, super_ip_rate=0.08)
    n_merch = max(80, n // 400)
    merch_cdf = zipf_cdf(n_merch, 0.9)
    parts = []

    # ---- fraud identities -----------------------------------------------------------------
    m = 0 if n_fraud == 0 else max(1, n_fraud // _EVENTS_PER_IDENTITY)
    if m:
        ring_sizes = fit_sizes(rng, m, _RING_MEDIAN, _RING_SIGMA, 3, 60)
        if ring_sizes.size == 0:
            ring_sizes = np.array([m])
        ring, _ = expand(ring_sizes)  # ring index of each identity
        m = ring.size  # fit_sizes may trim a remainder smaller than the smallest ring
        n_sham = rng.integers(3, 7, ring_sizes.size)
        acct = U + np.arange(m)
        t0 = rng.uniform(0.02 * H, 0.5 * H, m)
        build_len = H * rng.uniform(0.18, 0.30, m)
        t_pump = t0 + build_len + 0.01 * H
        limit = np.clip(rng.lognormal(np.log(9000.0), 0.5, m), 3000.0, 30_000.0)
        run_start = t_pump + H * rng.uniform(0.001, 0.015, m)
        run_len = H * rng.uniform(0.02, 0.065, m)
        base_dev = pop.dev_attacker_base + ring * 8
        ip_of = lambda k: pop.ip_proxy_base + (ring[k] * 3 + rng.integers(0, 3, k.size)) % pop.n_proxy_ip  # noqa: E731
        ident = np.arange(m)

        def block(idx):
            k = idx.size
            return dict(account=acct[idx], case=idx, device=base_dev[idx] + rng.integers(0, 4, k), ip=ip_of(idx),
                        geo=rng.lognormal(np.log(300.0), 1.0, k))  # fmt: skip

        # stage 0: everyday purchases and on-time payments
        nb = rng.integers(6, 11, m)
        bi, _ = expand(nb)
        bt = t0[bi] + rng.random(bi.size) * build_len[bi]
        mer = pick(rng, merch_cdf, bi.size)
        amt = np.clip(rng.lognormal(np.log(45.0), 0.7, bi.size), 3.0, 600.0)
        parts.append(part(bi.size, "bust_out", t=bt, etype=ETYPE["purchase"], rail=RAIL["card_cnp"], amount=amt,
                          cp=mer, cp_type=CPT["merchant"], category=mer % 8, hop=0,
                          sess=rng.lognormal(np.log(90.0), 0.6, bi.size), **block(bi)))  # fmt: skip
        spend = np.bincount(bi, weights=amt, minlength=m)
        npay = rng.integers(2, 5, m)
        pi, _ = expand(npay)
        pt = t0[pi] + build_len[pi] * rng.uniform(0.2, 1.0, pi.size)
        parts.append(part(pi.size, "bust_out", t=pt, etype=ETYPE["payment"], rail=RAIL["ach"],
                          amount=spend[pi] / npay[pi] * rng.uniform(1.0, 1.3, pi.size), hop=0,
                          sess=rng.lognormal(np.log(60.0), 0.6, pi.size), **block(pi)))  # fmt: skip
        # stage 1: the limit is raised
        parts.append(part(m, "bust_out", t=t_pump, etype=ETYPE["limit_increase"], rail=RAIL["card_cnp"],
                          amount=limit - 1000.0, hop=1, sess=rng.lognormal(np.log(60.0), 0.6, m),
                          **block(ident)))  # fmt: skip
        # stage 2: the run-up, never repaid
        nr = rng.integers(4, 9, m)
        ri, _ = expand(nr)
        rt = run_start[ri] + rng.random(ri.size) * run_len[ri]
        share = 1.0 / nr  # equal slices of the limit, jittered below
        ramt = limit[ri] * rng.uniform(0.9, 1.0, ri.size) * share[ri] * rng.uniform(0.8, 1.2, ri.size)
        sham = rng.random(ri.size) < _SHAM_SHARE
        sham_id = _SHAM_BASE + ring[ri] * 8 + (rng.random(ri.size) * n_sham[ring[ri]]).astype(np.int64)
        ord_id = pick(rng, merch_cdf, ri.size)
        rmer = np.where(sham, sham_id, ord_id)
        cat = np.where(rng.random(ri.size) < 0.6, _LUXURY, rng.integers(0, 8, ri.size))
        parts.append(part(ri.size, "bust_out", t=rt, etype=ETYPE["purchase"], rail=RAIL["card_cnp"], amount=ramt,
                          cp=rmer, cp_type=CPT["merchant"], category=cat, hop=2,
                          sess=rng.uniform(5.0, 60.0, ri.size), **block(ri)))  # fmt: skip

    # ---- honest customers ---------------------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    uid = np.arange(U)
    months = max(1, cfg.horizon_days // 30)
    n_pay = int(min(U * months, nl * _PAY_PER_MONTH_CAP))
    n_lim = int(_LIMIT_USER_RATE * U)
    n_burst = max(1, int(_BURST_USER_RATE * U))
    burst_k = rng.integers(3, 7, n_burst)
    n_pur = nl - n_pay - n_lim - int(burst_k.sum())
    if n_pur < 0:
        raise ValueError("n_events too small for this scenario")
    dev, ip = legit_identity(rng, pop, uid)
    geo = rng.exponential(15.0, U)

    def at(ix, etype, t, **kw):
        k = ix.size
        return part(k, "legit", t=t, account=ix, device=dev[ix], ip=ip[ix], etype=etype, geo=geo[ix],
                    sess=rng.lognormal(np.log(90.0), 0.6, k), **kw)  # fmt: skip

    # purchases: Zipf-popular merchants, heavy-tailed amounts, activity concentrated on some users
    act = np.minimum(pick(rng, pop.activity_cdf, n_pur), U - 1)
    mer = pick(rng, merch_cdf, n_pur)
    parts.append(at(act, ETYPE["purchase"], sample_times(rng, n_pur, cfg.horizon_days), rail=RAIL["card_cnp"],
                    amount=np.clip(rng.lognormal(np.log(55.0), 1.0, n_pur), 1.0, 8000.0), cp=mer,
                    cp_type=CPT["merchant"], category=mer % 8))  # fmt: skip
    # monthly payments: some in full, some partial (revolvers)
    pu = np.arange(n_pay) % U
    pm = (np.arange(n_pay) // U) % months
    full = rng.random(U) < _FULL_PAYER_RATE
    pay_amt = np.clip(rng.lognormal(np.log(180.0), 0.8, n_pay), 5.0, 6000.0) * np.where(full[pu], 1.0, 0.35)
    day = rng.integers(0, 28, U)[pu]
    parts.append(at(pu, ETYPE["payment"], (pm * 30 + day + rng.random(n_pay)) * DAY, rail=RAIL["ach"], amount=pay_amt))
    # honest limit increases: modest steps offered by the issuer
    lu = rng.choice(U, n_lim, replace=False) if n_lim else np.zeros(0, np.int64)
    parts.append(at(lu, ETYPE["limit_increase"], rng.uniform(0.0, H - DAY, n_lim), rail=RAIL["card_cnp"],
                    amount=np.clip(rng.lognormal(np.log(1500.0), 0.5, n_lim), 200.0, 5000.0)))  # fmt: skip
    # honest spending bursts: a wedding, a move, a trip, in one week
    bu = rng.choice(U, n_burst, replace=False)
    bstart = rng.uniform(0.0, H - 8 * DAY, n_burst)
    bi2, _ = expand(burst_k)
    bm = pick(rng, merch_cdf, bi2.size)
    parts.append(at(bu[bi2], ETYPE["purchase"], bstart[bi2] + rng.random(bi2.size) * 7 * DAY, rail=RAIL["card_cnp"],
                    amount=np.clip(rng.lognormal(np.log(700.0), 0.5, bi2.size), 200.0, 4000.0), cp=bm,
                    cp_type=CPT["merchant"], category=bm % 8))  # fmt: skip
    ff_eligible = np.zeros(n, bool)
    return parts, ff_eligible
