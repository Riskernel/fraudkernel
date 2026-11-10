"""Refund abuse on a delivery marketplace.

Customers buy, drivers deliver and get paid per order, and sometimes the retailer refunds a purchase.
Two fraud typologies abuse the refund and payout steps:

* ``refund_service``: an ordinary customer pays a service a cut to get "item not received" refunds.
  The customer buys, keeps the item and is refunded the full price weeks later. These are real
  customers on their own devices and IPs, so single-event signals look honest. The tell is the
  account's refund history: refunds that match purchases to the cent, on high-value orders, again
  and again. Some refunds are issued at a handful of shared in-store terminals (recruited insiders).
* ``order_reset``: an insider-assisted loop. An order is marked delivered and paid, then reset to
  "in process" and reassigned to a driver account the group controls, hundreds of times. In event
  terms: one order id, many ``driver_payout`` events to a few accounts on shared devices, minutes apart.

Honest traffic has its own refunds (returns, mostly full, mostly within a few weeks), serial returners
who send back a third of what they buy, and honest re-dispatches where an order is paid to a second driver.

Every default is illustrative and was fixed before any notebook ran (docs/design.md, section 3.7);
none is measured on a retailer or platform.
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

DEFAULT_FRAUD_RATE = 0.025
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
_MIX_SERVICE = 0.6  # share of fraud events that are refund-service events (illustrative)
_ORDER_BASE = 100_000_000  # order ids used as the counterparty of a payout
_FRAUD_ORDER_BASE = 150_000_000
_TERMINAL = 5 * 10**9  # in-store refund terminals (device and IP ids), clear of every other range
_DELIVERY_RATE = 0.40  # share of purchases delivered by a driver (illustrative)
_REDISPATCH_RATE = 0.05  # honest deliveries re-assigned and paid to a second driver (illustrative)
_STORE_REFUND_RATE = 0.10  # honest refunds issued at an in-store terminal (illustrative)
_RETURN_RATE = 0.09  # refunds per purchase, all honest returns (illustrative)
_SERIAL_RATE, _SERIAL_WEIGHT = 0.03, 12.0  # serial returners: share of users, and how much more they return
_FULL_REFUND_RATE = 0.85  # honest refunds for the full price
_INSIDER_REFUND_RATE = 0.30  # refund-service refunds issued at one of 3 insider terminals (illustrative)


def _delay(rng, median_days, sigma, lo_days, hi_days, t, H):
    """Seconds from ``t`` to a follow-up event: lognormal, and never past the end of the horizon."""
    d = np.clip(rng.lognormal(np.log(median_days * DAY), sigma, t.size), lo_days * DAY, hi_days * DAY)
    room = np.maximum(H - 1.0 - t, 0.0) * rng.uniform(0.5, 1.0, t.size)
    return np.maximum(np.minimum(d, room), 3600.0)


def _pick_cases(rng, per_case: np.ndarray, budget: int) -> int:
    """How many leading cases fit in ``budget`` events."""
    return int(np.searchsorted(np.cumsum(per_case), budget, side="right"))


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    n_a = int(n_fraud * _MIX_SERVICE)
    n_b = n_fraud - n_a
    nl_guess = n - n_fraud
    U = max(60, nl_guess // 12)
    D = max(10, U // 10)
    pop = make_population(rng, U + D, super_ip_rate=0.08)
    dev_all, ip_all = legit_identity(rng, pop, np.arange(U + D))
    n_merch = max(80, n // 400)
    merch_cdf = zipf_cdf(n_merch, 0.9)
    n_term = max(10, n // 2000)
    term_cdf = zipf_cdf(n_term, 0.8)
    insider_terms = rng.choice(n_term, 3, replace=False)
    att = pop.dev_attacker_base
    parts = []
    next_case = 0
    next_acct = U + D

    # ---- refund service: ordinary customers, matching refunds ----------------------------------
    if n_a >= 2:
        k_all = rng.integers(1, 7, n_a // 2 + 1)  # orders per customer
        keep = _pick_cases(rng, 2 * k_all, n_a)
        if keep == 0:
            k_all, keep = np.array([n_a // 2]), 1
        k = k_all[:keep]
        m = min(k.size, U)
        k = k[:m]
        cust = rng.choice(U, m, replace=False)
        ci, pos = expand(k)
        t0 = rng.uniform(0.02 * H, 0.6 * H, m)
        pt = t0[ci] + pos * rng.lognormal(np.log(4 * DAY), 0.6, ci.size)
        pt = np.minimum(pt, H - 2 * DAY)
        amt = np.clip(rng.lognormal(np.log(260.0), 0.7, ci.size), 60.0, 3000.0)
        mer = pick(rng, merch_cdf, ci.size)
        acct = cust[ci]
        base = dict(account=acct, case=next_case + ci, cp=mer, cp_type=CPT["merchant"], category=mer % 8,
                    geo=rng.exponential(15.0, ci.size))  # fmt: skip
        parts.append(part(ci.size, "refund_service", t=pt, etype=ETYPE["purchase"], rail=RAIL["card_cnp"], amount=amt,
                          device=dev_all[acct], ip=ip_all[acct], hop=0, sess=rng.lognormal(np.log(90.0), 0.6, ci.size),
                          **base))  # fmt: skip
        rt = pt + _delay(rng, 12.0, 0.5, 3.0, 40.0, pt, H)
        insider = rng.random(ci.size) < _INSIDER_REFUND_RATE
        term = insider_terms[rng.integers(0, 3, ci.size)]
        r_dev = np.where(insider, _TERMINAL + term, dev_all[acct])
        r_ip = np.where(insider, _TERMINAL + term, ip_all[acct])
        parts.append(part(ci.size, "refund_service", t=rt, etype=ETYPE["refund"], rail=RAIL["card_cnp"], amount=amt,
                          device=r_dev, ip=r_ip, hop=1, sess=rng.lognormal(np.log(90.0), 0.6, ci.size),
                          **base))  # fmt: skip
        next_case += m

    # ---- order reset: one order, paid again and again ---------------------------------------------
    if n_b >= 40:
        cand = n_b // 20 + 2
        k = rng.integers(2, 5, cand)  # orders per operator
        oc, _ = expand(k)
        loops = np.clip(np.rint(rng.lognormal(np.log(25.0), 0.6, oc.size)), 6, 250).astype(np.int64)
        per_case = k + np.bincount(oc, weights=loops, minlength=cand).astype(np.int64)
        keep = _pick_cases(rng, per_case, n_b)
        if keep:
            sel = oc < keep
            oc, loops = oc[sel], loops[sel]
            nd = rng.integers(3, 7, keep)  # fake driver accounts per operator
            t0 = rng.uniform(0.02 * H, 0.85 * H, keep)
            o_pos = np.arange(oc.size) - np.repeat(np.cumsum(k[:keep]) - k[:keep], k[:keep])
            ot = t0[oc] + o_pos * rng.lognormal(np.log(3 * 3600.0), 0.5, oc.size)
            ord_id = _FRAUD_ORDER_BASE + np.arange(oc.size)
            cust = next_acct + oc * 8 + rng.integers(0, 2, oc.size)
            dev_base = att + 3_000_000 + oc * 4
            mer = pick(rng, merch_cdf, oc.size)
            parts.append(part(oc.size, "order_reset", t=ot, etype=ETYPE["purchase"], rail=RAIL["card_cnp"],
                              amount=np.clip(rng.lognormal(np.log(180.0), 0.5, oc.size), 40.0, 1500.0),
                              account=cust, device=dev_base + rng.integers(0, 3, oc.size),
                              ip=pop.ip_proxy_base + (oc * 5 + rng.integers(0, 3, oc.size)) % pop.n_proxy_ip, cp=mer,
                              cp_type=CPT["merchant"], category=mer % 8, case=next_case + oc, hop=0,
                              geo=rng.exponential(15.0, oc.size),
                              sess=rng.lognormal(np.log(90.0), 0.6, oc.size)))  # fmt: skip
            li, lpos = expand(loops)  # one row per loop
            gaps = rng.lognormal(np.log(200.0), 0.5, li.size)
            cs = np.cumsum(gaps)
            first = np.cumsum(loops) - loops
            lt = ot[li] + 600.0 + cs - np.repeat(cs[first] - gaps[first], loops)
            lc = oc[li]
            drv = next_acct + 8 * keep + lc * 8 + (rng.random(li.size) * nd[lc]).astype(np.int64)
            parts.append(part(li.size, "order_reset", t=lt, etype=ETYPE["driver_payout"], rail=RAIL["instant"],
                              amount=np.clip(rng.lognormal(np.log(18.0), 0.35, li.size), 5.0, 60.0), account=drv,
                              device=att + 3_000_000 + lc * 4 + rng.integers(0, 2, li.size),
                              ip=pop.ip_proxy_base + (lc * 5 + rng.integers(0, 3, li.size)) % pop.n_proxy_ip,
                              cp=ord_id[li], cp_type=CPT["none"], case=next_case + lc, hop=lpos,
                              geo=rng.exponential(15.0, li.size), sess=rng.uniform(5.0, 40.0, li.size)))  # fmt: skip
            next_case += keep

    # ---- honest traffic -------------------------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    P = int(nl / (1.0 + _DELIVERY_RATE + _RETURN_RATE))
    n_out = int(_DELIVERY_RATE * P)
    n_ref = nl - P - n_out
    if P < 1 or n_ref < 0 or n_ref > P:
        raise ValueError("n_events too small for this scenario")
    cust = pick(rng, pop.activity_cdf, P) % U
    pt = sample_times(rng, P, cfg.horizon_days)
    mer = pick(rng, merch_cdf, P)
    amt = np.clip(rng.lognormal(np.log(40.0), 1.0, P), 2.0, 3000.0)
    oid = _ORDER_BASE + np.arange(P)
    geo = rng.exponential(15.0, U + D)

    def ev(acct, etype, t, **kw):
        k = acct.size
        return part(k, "legit", t=t, account=acct, device=kw.pop("device", dev_all[acct]),
                    ip=kw.pop("ip", ip_all[acct]), etype=etype, geo=geo[acct],
                    sess=rng.lognormal(np.log(90.0), 0.6, k), **kw)  # fmt: skip

    parts.append(ev(cust, ETYPE["purchase"], pt, rail=RAIL["card_cnp"], amount=amt, cp=mer, cp_type=CPT["merchant"],
                    category=mer % 8))  # fmt: skip
    # deliveries: one payout per delivered order, a few paid again to a second driver
    n_re = int(_REDISPATCH_RATE * n_out)
    base_idx = rng.choice(P, n_out - n_re, replace=False)
    d_idx = np.concatenate([base_idx, base_idx[:n_re]])
    first_pay = pt[d_idx] + np.maximum(300.0, rng.lognormal(np.log(2400.0), 0.5, d_idx.size))
    second = np.arange(d_idx.size) >= base_idx.size
    d_t = np.where(second, first_pay + rng.uniform(600.0, 3600.0, d_idx.size), first_pay)
    drv = U + rng.integers(0, D, d_idx.size)
    parts.append(ev(drv, ETYPE["driver_payout"], d_t, rail=RAIL["instant"],
                    amount=np.clip(rng.lognormal(np.log(8.0), 0.4, d_idx.size), 2.0, 40.0), cp=oid[d_idx],
                    cp_type=CPT["none"]))  # fmt: skip
    # refunds: serial returners return far more; most honest refunds are full and arrive within weeks
    serial = rng.random(U) < _SERIAL_RATE
    w = np.where(serial[cust], _SERIAL_WEIGHT, 1.0)
    keys = rng.random(P) ** (1.0 / w)
    r_idx = np.argpartition(-keys, n_ref - 1)[:n_ref] if n_ref else np.zeros(0, np.int64)
    r_t = pt[r_idx] + _delay(rng, 7.0, 0.7, 1.0, 45.0, pt[r_idx], H)
    r_amt = amt[r_idx] * np.where(rng.random(n_ref) < _FULL_REFUND_RATE, 1.0, rng.uniform(0.2, 0.9, n_ref))
    store = rng.random(n_ref) < _STORE_REFUND_RATE
    tix = _TERMINAL + pick(rng, term_cdf, n_ref)
    parts.append(ev(cust[r_idx], ETYPE["refund"], r_t, rail=RAIL["card_cnp"], amount=np.round(r_amt, 2),
                    cp=mer[r_idx], cp_type=CPT["merchant"], category=mer[r_idx] % 8,
                    device=np.where(store, tix, dev_all[cust[r_idx]]),
                    ip=np.where(store, tix, ip_all[cust[r_idx]])))  # fmt: skip
    ff_eligible = np.zeros(n, bool)
    return parts, ff_eligible
