"""Declined card payments that come back as refund credits, then leave as cash.

Modelled on the publicly reported 2022 Revolut US incident (episode 002): card payments that were declined were
treated as needing a refund, the account was credited from the firm's own funds, and the credit was withdrawn as cash.
The public record does not say how the declined payment became a credit, so none of that mechanism is modelled; the
simulator only reproduces the observable footprint in the event table:

* ``auth``: a card authorisation that was declined (in this world an ``auth`` event is always a declined one;
  approved payments are ``purchase`` events).
* ``refund``: a credit to the account. An honest refund points at a settled purchase by the same account at the same
  merchant. The fraud credit points at a declined authorisation and no settled purchase exists.
* ``withdrawal``: cash taken out at an ATM, in chunks of at most the ATM limit.

Fraud case = one recruited account repeating decline, credit, cash-out a few times, with large amounts. Honest traffic
has purchases, honest declines (no credit follows), purchase-matched refunds (mostly full) and small cash withdrawals.

Every default is illustrative (fixed before any notebook ran); only the shape of the sequence comes from the reports.
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
    DAY,
    ETYPE,
    RAIL,
    expand,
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
_ATM_LIMIT = 500.0  # cash per ATM withdrawal (illustrative)
_SHARE_DECLINE, _SHARE_REFUND, _SHARE_ATM = 0.07, 0.05, 0.10  # honest event mix (illustrative)
_FULL_REFUND_RATE = 0.85  # honest refunds for the full price (illustrative)


def _delay(rng, median_days, sigma, lo_days, hi_days, t, H):
    """Seconds from ``t`` to a follow-up event: lognormal, clipped, and never past the end of the horizon."""
    d = np.clip(rng.lognormal(np.log(median_days * DAY), sigma, t.size), lo_days * DAY, hi_days * DAY)
    room = np.maximum(H - 1.0 - t, 0.0) * rng.uniform(0.5, 1.0, t.size)
    return np.maximum(np.minimum(d, room), 60.0)


def _chain(rng, k, t0, median_s, sigma):
    """Times of k[i] events for case i: starts at t0[i], then lognormal gaps."""
    ci, pos = expand(k)
    gaps = rng.lognormal(np.log(median_s), sigma, ci.size) * (pos > 0)
    cs = np.cumsum(gaps)
    first = np.cumsum(k) - k
    return ci, pos, t0[ci] + cs - np.repeat(cs[first], k)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    budget = int(n * fraud_rate)
    U = max(60, (n - budget) // 15)
    pop = make_population(rng, U, super_ip_rate=0.08)
    dev_all, ip_all = legit_identity(rng, pop, np.arange(U))
    n_merch = max(80, n // 400)
    merch_cdf = zipf_cdf(n_merch, 0.9)
    parts = []

    # ---- fraud: decline, credit, cash out; repeated per recruited account -------------------------------------
    cand = budget // 8 + 2
    rounds = np.clip(np.rint(rng.lognormal(np.log(4.0), 0.5, cand)), 2, 12).astype(np.int64)
    amt_all = np.clip(rng.lognormal(np.log(1200.0), 0.5, 20 * cand), 300.0, 4000.0)
    r_acct, _ = expand(rounds)
    r_amt = amt_all[: r_acct.size]
    per_round = 2 + np.ceil(r_amt / _ATM_LIMIT).astype(np.int64)  # events per round
    per_case = np.bincount(r_acct, weights=per_round, minlength=cand).astype(np.int64)
    keep = int(np.searchsorted(np.cumsum(per_case), budget, side="right"))
    if budget >= 40 and keep:
        k = rounds[:keep]
        sel = r_acct < keep
        amt = r_amt[sel]
        t0 = rng.uniform(0.05 * H, 0.9 * H, keep)
        ci, pos, rt = _chain(rng, k, t0, 1.0 * DAY, 0.6)
        rt = np.minimum(rt, H - 2 * DAY)
        acct = U + ci
        dev = pop.dev_attacker_base + 4_000_000 + ci // 2
        ip = pop.ip_proxy_base + (ci * 3 + rng.integers(0, 3, ci.size)) % pop.n_proxy_ip
        mer = pick(rng, merch_cdf, ci.size)
        common = dict(account=acct, device=dev, ip=ip, cp=mer, cp_type=CPT["merchant"], case=ci,
            geo=rng.exponential(15.0, ci.size),
                      rail=RAIL["card_cnp"])  # fmt: skip
        parts.append(part(ci.size, "declined_refund", t=rt, etype=ETYPE["auth"], amount=amt, hop=3 * pos,
                          sess=rng.lognormal(np.log(60.0), 0.5, ci.size), category=mer % 8, **common))  # fmt: skip
        ct = rt + rng.lognormal(np.log(25 * 60.0), 0.6, ci.size).clip(180.0, 6 * 3600.0)
        parts.append(part(ci.size, "declined_refund", t=ct, etype=ETYPE["refund"], amount=amt, hop=3 * pos + 1,
                          sess=rng.uniform(5.0, 30.0, ci.size), category=mer % 8, **common))  # fmt: skip
        nw = np.ceil(amt / _ATM_LIMIT).astype(np.int64)
        wi, wpos = expand(nw)
        wamt = np.where(wpos < nw[wi] - 1, _ATM_LIMIT, amt[wi] - _ATM_LIMIT * (nw[wi] - 1))
        wt = ct[wi] + rng.uniform(5.0, 40.0, wi.size) * 60.0 + wpos * rng.uniform(2.0, 10.0, wi.size) * 60.0
        parts.append(part(wi.size, "declined_refund", t=wt, etype=ETYPE["withdrawal"], amount=wamt, account=acct[wi],
                          device=dev[wi], ip=ip[wi], cp=-1, cp_type=CPT["none"], rail=RAIL["card_cnp"], case=ci[wi],
                          hop=3 * pos[wi] + 2, geo=rng.exponential(15.0, wi.size), sess=rng.uniform(20.0, 120.0,
                              wi.size)))  # fmt: skip

    # ---- honest traffic ---------------------------------------------------------------------------------------
    nl = n - sum(p["t"].size for p in parts)
    D, R, W = int(_SHARE_DECLINE * nl), int(_SHARE_REFUND * nl), int(_SHARE_ATM * nl)
    P = nl - D - R - W
    geo = rng.exponential(15.0, U)

    def ev(acct, etype, t, **kw):
        k = acct.size
        return part(k, "legit", t=t, account=acct, device=dev_all[acct], ip=ip_all[acct], etype=etype, geo=geo[acct],
                    sess=rng.lognormal(np.log(90.0), 0.6, k), **kw)  # fmt: skip

    cust = pick(rng, pop.activity_cdf, P) % U
    pt = sample_times(rng, P, cfg.horizon_days)
    mer = pick(rng, merch_cdf, P)
    amt = np.clip(rng.lognormal(np.log(40.0), 1.0, P), 2.0, 3000.0)
    parts.append(
        ev(cust, ETYPE["purchase"], pt, rail=RAIL["card_cnp"], amount=amt, cp=mer, cp_type=CPT["merchant"], category=mer % 8)
    )
    r_idx = rng.choice(P, R, replace=False)
    full = rng.random(R) < _FULL_REFUND_RATE
    r_amt2 = np.round(amt[r_idx] * np.where(full, 1.0, rng.uniform(0.3, 0.9, R)), 2)
    parts.append(ev(cust[r_idx], ETYPE["refund"], pt[r_idx] + _delay(rng, 6.0, 0.7, 1.0, 30.0, pt[r_idx], H),
        rail=RAIL["card_cnp"],
                    amount=r_amt2, cp=mer[r_idx], cp_type=CPT["merchant"], category=mer[r_idx] % 8))  # fmt: skip
    dc = pick(rng, pop.activity_cdf, D) % U  # honest declines: no credit follows
    dm = pick(rng, merch_cdf, D)
    parts.append(ev(dc, ETYPE["auth"], sample_times(rng, D, cfg.horizon_days), rail=RAIL["card_cnp"],
                    amount=np.clip(rng.lognormal(np.log(60.0), 1.0, D), 2.0, 3000.0), cp=dm, cp_type=CPT["merchant"],
                        category=dm % 8))  # fmt: skip
    wc = pick(rng, pop.activity_cdf, W) % U  # honest ATM cash
    parts.append(ev(wc, ETYPE["withdrawal"], sample_times(rng, W, cfg.horizon_days), rail=RAIL["card_cnp"],
                    amount=np.clip(np.rint(rng.lognormal(np.log(80.0), 0.6, W) / 20.0) * 20.0, 20.0, _ATM_LIMIT)))  # fmt: skip
    return parts, np.zeros(n, dtype=bool)
