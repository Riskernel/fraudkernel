"""Unauthorized peer-to-peer transfers, disputed by the customer, and a firm that challenges the chargebacks.

Modelled on the January 2025 CFPB consent order against the operator of Cash App (episode 014), which found that
customers who reported unauthorized transfers were told to dispute with their own bank, and that the firm then
challenged at least 75% of the peer-to-peer chargebacks it received without assessing the claim. The order reports a
win rate of 25 to 36 percent in 2019 to 2022 (the share of chargeback requests the firm did not pay).

What the table carries:

* ``transfer``: a peer-to-peer payment (instant or wallet rail) to a payee account.
* ``dispute``: the customer's notice of error, filed on the customer's own device, pointing at the payee and the amount.
* ``chargeback``: the customer's bank charges the transfer back to the firm, a few days after the dispute.
* ``reversal``: the customer is made whole. The firm's handling is the same for every claim: about 75% of chargebacks are
  challenged (order, paragraph 44); a challenged chargeback sticks (no reversal) with probability 0.40, so about
  30% of requests go unpaid (inside the reported 25 to 36%, order paragraph 47). Challenged claims take weeks longer
  (illustrative). The handling never looks at whether the claim is genuine, which is what the order criticises.

Fraud case = an account takeover: a few failed logins, a successful login on a device the account never used, one to three
transfers to payees that also receive from other victims, then the victim's disputes. Honest claims are transfers the
customer made and later disputes (wrong person, merchant dispute); they are not fraud, but they look like claims too.
Only the transfer carries dollar loss.

Every rate and delay is illustrative except the 75% challenge rate and the resulting 30% unpaid share (0.75 x 0.40),
which follow the order.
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
CHALLENGE_RATE = 0.75  # share of chargebacks the firm challenges (CFPB order, paragraph 44)
STICK_RATE = 0.40  # challenged chargebacks left unpaid: 0.75 x 0.40 = 30% of requests, inside paragraph 47's 25 to 36%
_HONEST_CLAIM_RATE = 0.008  # honest transfers later disputed (illustrative)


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


def _outcomes(rng, k: int):
    """Handling of k chargebacks: (made whole?, challenged?). Independent of whether the claim is genuine."""
    challenged = rng.random(k) < CHALLENGE_RATE
    stuck = challenged & (rng.random(k) < STICK_RATE)
    return ~stuck, challenged


def _claim_parts(rng, typ, H, t_dispute, acct, dev, ip, cp, amt, case, hop0, whole, challenged, ev_geo):
    """The dispute, the chargeback and (when the customer is made whole) the reversal for each claim."""
    k = acct.size
    base = dict(account=acct, cp=cp, cp_type=CPT["account"], case=case, amount=amt, rail=RAIL["instant"], geo=ev_geo)
    out = [
        part(
            k,
            typ,
            t=t_dispute,
            etype=ETYPE["dispute"],
            device=dev,
            ip=ip,
            hop=hop0,
            sess=rng.lognormal(np.log(120.0), 0.6, k),
            **base,
        )
    ]
    t_cb = t_dispute + _delay(rng, 3.0, 0.5, 1.0, 10.0, t_dispute, H)
    out.append(part(k, typ, t=t_cb, etype=ETYPE["chargeback"], device=-1, ip=-1, hop=hop0 + 1, sess=0.0, **base))  # fmt: skip
    late = np.where(challenged, _delay(rng, 30.0, 0.4, 14.0, 90.0, t_cb, H), _delay(rng, 2.0, 0.5, 1.0, 10.0, t_cb, H))
    w = whole
    sub = {x: (v[w] if isinstance(v, np.ndarray) else v) for x, v in base.items()}
    out.append(part(int(w.sum()), typ, t=(t_cb + late)[w], etype=ETYPE["reversal"], device=-1, ip=-1, hop=hop0[w] + 2,
        sess=0.0, **sub))  # fmt: skip
    return out


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    budget = int(n * fraud_rate)
    U = max(60, (n - budget) // 12)
    pop = make_population(rng, U, super_ip_rate=0.08)
    dev_all, ip_all = legit_identity(rng, pop, np.arange(U))
    geo = rng.exponential(15.0, U)
    payee_cdf = zipf_cdf(U, 0.9)
    att = pop.dev_attacker_base
    parts = []

    # ---- takeover cases: failed logins, a login on a new device, transfers, then the victim's disputes ----------
    cand = budget // 8 + 2
    nf = rng.integers(0, 4, cand)  # failed logins
    q = rng.integers(1, 4, cand)  # transfers per case
    cl, _ = expand(q)
    whole_all, chal_all = _outcomes(rng, cl.size)
    per_case = nf + 1 + 3 * q - np.bincount(cl, weights=(~whole_all), minlength=cand).astype(np.int64)
    keep = int(np.searchsorted(np.cumsum(per_case), budget, side="right"))
    if budget >= 40 and keep:
        nf, q = nf[:keep], q[:keep]
        sel = cl < keep
        whole, chal = whole_all[sel], chal_all[sel]
        t0 = rng.uniform(0.05 * H, 0.9 * H, keep)
        victim = pick(rng, pop.activity_cdf, keep) % U
        a_dev = att + 5_000_000 + np.arange(keep)
        a_ip = pop.ip_proxy_base + (np.arange(keep) * 3 + rng.integers(0, 3, keep)) % pop.n_proxy_ip
        pool = U + np.arange(max(6, keep // 3))
        # failed logins, then the successful one
        fi, fpos = expand(nf + 1)
        lt = t0[fi] + fpos * rng.uniform(20.0, 90.0, fi.size)
        ok = fpos == nf[fi]
        parts.append(part(fi.size, "unauthorized_claim", t=lt, etype=np.where(ok, ETYPE["login"], ETYPE["login_failed"]),
                          account=victim[fi], device=a_dev[fi], ip=a_ip[fi], rail=RAIL["instant"], case=fi, hop=fpos,
                          geo=rng.exponential(300.0, fi.size), sess=rng.uniform(3.0, 25.0, fi.size)))  # fmt: skip
        login_t = t0 + nf * 60.0 + 60.0
        ti, tpos = expand(q)
        tt = login_t[ti] + (tpos + 1) * rng.uniform(2.0, 15.0, ti.size) * 60.0
        tamt = np.clip(rng.lognormal(np.log(400.0), 0.6, ti.size), 80.0, 3000.0)
        payee = pool[rng.integers(0, pool.size, ti.size)]
        parts.append(part(ti.size, "unauthorized_claim", t=tt, etype=ETYPE["transfer"], account=victim[ti], device=a_dev[ti],
                          ip=a_ip[ti], cp=payee, cp_type=CPT["account"], rail=np.where(rng.random(ti.size) < 0.6,
                              RAIL["instant"], RAIL["wallet"]),
                          amount=tamt, case=ti, hop=nf[ti] + 1 + tpos, geo=rng.exponential(300.0, ti.size),
                          sess=rng.uniform(5.0, 40.0, ti.size)))  # fmt: skip
        notice = np.minimum(tt + 0.0, H) + _delay(rng, 2.0, 0.8, 0.2, 14.0, tt, H) + rng.uniform(0.0, 600.0, ti.size)
        vd, vi = dev_all[victim[ti]], ip_all[victim[ti]]
        parts += _claim_parts(rng, "unauthorized_claim", H, notice, victim[ti], vd, vi, payee, tamt, ti,
                              nf[ti] + 1 + q[ti] + 3 * tpos, whole, chal, geo[victim[ti]])  # fmt: skip

    # ---- honest traffic -----------------------------------------------------------------------------------------
    nl = n - sum(p["t"].size for p in parts)
    T = int(0.8 * nl)
    c = int(_HONEST_CLAIM_RATE * T)
    whole_h, chal_h = _outcomes(rng, c)
    L = nl - T - 2 * c - int(whole_h.sum())
    acct = pick(rng, pop.activity_cdf, T) % U
    dev, ip = legit_identity(rng, pop, acct)
    tt = sample_times(rng, T, cfg.horizon_days)
    payee = pick(rng, payee_cdf, T)
    amt = np.clip(rng.lognormal(np.log(45.0), 1.0, T), 1.0, 2500.0)
    parts.append(part(T, "legit", t=tt, etype=ETYPE["transfer"], account=acct, device=dev, ip=ip, cp=payee,
        cp_type=CPT["account"],
                      rail=np.where(rng.random(T) < 0.6, RAIL["instant"], RAIL["wallet"]), amount=amt, geo=geo[acct],
                      sess=rng.lognormal(np.log(90.0), 0.6, T)))  # fmt: skip
    ci = rng.choice(T, c, replace=False)
    dd, di = legit_identity(rng, pop, acct[ci])
    parts += _claim_parts(rng, "legit", H, tt[ci] + _delay(rng, 6.0, 0.8, 1.0, 60.0, tt[ci], H), acct[ci], dd, di,
        payee[ci], amt[ci],
                          np.full(c, -1, np.int64), np.zeros(c, np.int32), whole_h, chal_h, geo[acct[ci]])  # fmt: skip
    la = pick(rng, pop.activity_cdf, L) % U
    ld, li = legit_identity(rng, pop, la)
    parts.append(part(L, "legit", t=sample_times(rng, L, cfg.horizon_days), etype=ETYPE["login"], account=la, device=ld, ip=li,
                      rail=RAIL["instant"], geo=geo[la], sess=rng.lognormal(np.log(30.0), 0.6, L)))  # fmt: skip
    return parts, np.zeros(n, dtype=bool)
