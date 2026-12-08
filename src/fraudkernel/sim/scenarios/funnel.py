"""Funnel accounts: fake-ID account opening and student-aid refund mules.

One module, two typologies. Both end the same way for the bank: a new account is funded from outside and the
money leaves again within hours or days.

* ``fake_id_account``: an operator opens a batch of accounts over a few days from a small device pool behind proxy
  IPs. Each account is funded from outside by ACH, then moves most of it out within hours to destinations shared by
  the operator. The identity documents are not in this data; only the account and money events are.
* ``ghost_refund``: mule accounts of one ring, opened over about two weeks from shared devices, each receive several
  school-labelled ACH credits (category 8) from different schools and forward a fixed share of every credit about a
  day later to ring-shared destinations. The share kept is a parameter, not a measurement.

Honest look-alikes keep the catch from being trivial: ordinary accounts with one outside funding credit, and a
student segment that also receives school-labelled credits, sometimes within days of opening, often from a campus
NAT IP, sometimes twice a year, and spends the money in a few pieces to varied payees.

Every default below is illustrative unless a comment cites a source (docs/design.md, section 3.9). The fraud
moves are the outline of two public cases, written as a pattern to evade a detector on synthetic data.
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
_SHARE_FAKE_ID = 0.5  # share of fraud events carried by the fake-ID batches (illustrative)
_EVENTS_PER_FAKE_ACCOUNT = 5.0  # one signup plus about two funding-and-outflow cycles (illustrative)
_EVENTS_PER_MULE = 9.0  # one signup plus about four credit-and-forward cycles (illustrative)
_PAYER_POOL = 3_000  # outside payers who fund accounts, honest or not (illustrative)
_STUDENT_RATE = 0.15  # honest accounts that belong to students (illustrative)
_CAT_SCHOOL = 8  # category code of a school-labelled credit; merchant categories elsewhere use 0 to 7
_FUNDING_FORWARD = (0.90, 0.99)  # share of a funding credit moved out again (illustrative)
_MULE_FORWARD = 0.70  # share of a school credit a mule forwards; the rest is kept (illustrative)
_ID_PAYER, _ID_SCHOOL, _ID_FAKE_DEST, _ID_MULE_DEST = 8_000_000, 9_000_000, 5_000_000, 5_500_000
_ID_EMPLOYER, _ID_WITHDRAW, _ID_MERCHANT = 6_000_000, 4_000_000, 100_000


def _within(rng: np.random.Generator, t: np.ndarray, start: np.ndarray, horizon: float) -> np.ndarray:
    """Pull times past the horizon back between start and the horizon so they do not pile up at its edge."""
    cap = horizon - 60.0
    late = t > cap
    redo = start + rng.random(t.size) * np.maximum(cap - start, 0.0)
    return np.where(late, redo, t)


def _fit_pair(rng: np.random.Generator, dep_t, out_t, floor_t, horizon: float):
    """Shift a credit and its outflow back together when the outflow would pass the horizon."""
    over = np.maximum(0.0, out_t - (horizon - 600.0))
    shift = np.where(over > 0, over + rng.uniform(0.0, 3600.0, dep_t.size), 0.0)
    dep_t = np.maximum(dep_t - shift, floor_t + 60.0)
    out_t = np.maximum(out_t - shift, dep_t + 60.0)
    return dep_t, out_t


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    n_users = max(100, int((n - n_fraud) / 9.0))
    pop = make_population(rng, n_users, super_ip_rate=0.10)  # campuses and carrier NAT
    att_dev = pop.dev_attacker_base
    n_school = max(30, n // 1500)
    school_cdf = zipf_cdf(n_school, 1.0)
    next_acct = n_users
    next_case = 0
    parts = []

    # ---- fake-ID account batches ---------------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * _SHARE_FAKE_ID / _EVENTS_PER_FAKE_ACCOUNT), 12, 0.7, 3, 60)
    fcase, _ = expand(sizes)
    na = fcase.size
    if na:
        t0 = rng.uniform(0.02 * H, 0.8 * H, sizes.size)
        acct = next_acct + np.arange(na)
        sign_t = t0[fcase] + rng.random(na) * 3 * DAY
        n_dev = np.maximum(1, sizes // 6)
        dev = att_dev + fcase * 64 + (rng.random(na) * n_dev[fcase]).astype(np.int64)
        ip = pop.ip_proxy_base + (fcase * 6 + rng.integers(0, 6, na)) % pop.n_proxy_ip
        parts.append(part(na, "fake_id_account", t=sign_t, account=acct, device=dev, ip=ip,
                          case=next_case + fcase, etype=ETYPE["signup"], rail=RAIL["wallet"],
                          geo=rng.lognormal(np.log(300.0), 1.2, na), sess=rng.lognormal(np.log(70.0), 0.6, na),
                          hop=0))  # fmt: skip
        ai, cpos = expand(rng.integers(1, 4, na))  # one to three funding cycles per account
        m = ai.size
        op_amt = rng.lognormal(np.log(900.0), 0.4, sizes.size)  # operator-level funding size
        amt = op_amt[fcase[ai]] * rng.lognormal(0.0, 0.25, m)
        dep_t = sign_t[ai] + rng.lognormal(np.log(6 * 3600.0), 0.8, m) + cpos * rng.lognormal(np.log(1.5 * DAY), 0.6, m)
        out_t = dep_t + rng.lognormal(np.log(3 * 3600.0), 0.7, m)
        dep_t, out_t = _fit_pair(rng, dep_t, out_t, sign_t[ai], H)
        c = dict(account=acct[ai], device=dev[ai], ip=ip[ai], case=next_case + fcase[ai],
                 geo=rng.lognormal(np.log(300.0), 1.2, m), sess=rng.lognormal(np.log(70.0), 0.6, m))  # fmt: skip
        parts.append(part(m, "fake_id_account", t=dep_t, etype=ETYPE["deposit"], rail=RAIL["ach"], amount=amt,
                          cp=_ID_PAYER + rng.integers(0, _PAYER_POOL, m), cp_type=CPT["external"], hop=1, **c))  # fmt: skip
        out_rail = np.where(rng.random(m) < 0.6, RAIL["instant"], RAIL["ach"])
        parts.append(part(m, "fake_id_account", t=out_t, etype=ETYPE["transfer"], rail=out_rail,
                          amount=amt * rng.uniform(*_FUNDING_FORWARD, m),
                          cp=_ID_FAKE_DEST + fcase[ai] * 3 + rng.integers(0, 3, m), cp_type=CPT["external"],
                          hop=2, **c))  # fmt: skip
        next_acct += na
        next_case += sizes.size

    # ---- student-aid refund mule rings ------------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * (1 - _SHARE_FAKE_ID) / _EVENTS_PER_MULE), 6, 0.8, 2, 40)
    rcase, _ = expand(sizes)
    na = rcase.size
    if na:
        t0 = rng.uniform(0.02 * H, 0.5 * H, sizes.size)
        acct = next_acct + np.arange(na)
        sign_t = t0[rcase] + rng.random(na) * 14 * DAY
        n_dev = np.maximum(1, sizes // 3)
        dev = att_dev + 100_000 + rcase * 64 + (rng.random(na) * n_dev[rcase]).astype(np.int64)
        ip = pop.ip_proxy_base + (rcase * 5 + rng.integers(0, 5, na)) % pop.n_proxy_ip
        parts.append(part(na, "ghost_refund", t=sign_t, account=acct, device=dev, ip=ip,
                          case=next_case + rcase, etype=ETYPE["signup"], rail=RAIL["wallet"],
                          geo=rng.lognormal(np.log(300.0), 1.2, na), sess=rng.lognormal(np.log(70.0), 0.6, na),
                          hop=0))  # fmt: skip
        ai, _kp = expand(1 + rng.poisson(3.0, na))  # school credits per mule
        m = ai.size
        amt = rng.lognormal(np.log(1800.0), 0.5, m)
        dep_t = sign_t[ai] + rng.uniform(0.5, 60.0, m) * DAY
        out_t = dep_t + rng.lognormal(np.log(30 * 3600.0), 0.4, m)
        dep_t, out_t = _fit_pair(rng, dep_t, out_t, sign_t[ai], H)
        c = dict(account=acct[ai], device=dev[ai], ip=ip[ai], case=next_case + rcase[ai],
                 geo=rng.lognormal(np.log(300.0), 1.2, m), sess=rng.lognormal(np.log(70.0), 0.6, m))  # fmt: skip
        parts.append(part(m, "ghost_refund", t=dep_t, etype=ETYPE["deposit"], rail=RAIL["ach"], amount=amt,
                          cp=_ID_SCHOOL + pick(rng, school_cdf, m), cp_type=CPT["external"], category=_CAT_SCHOOL,
                          hop=1, **c))  # fmt: skip
        out_rail = np.where(rng.random(m) < 0.5, RAIL["wire"], RAIL["instant"])
        parts.append(part(m, "ghost_refund", t=out_t, etype=ETYPE["transfer"], rail=out_rail,
                          amount=amt * _MULE_FORWARD * rng.uniform(0.97, 1.03, m),
                          cp=_ID_MULE_DEST + rcase[ai] * 3 + rng.integers(0, 3, m), cp_type=CPT["external"],
                          hop=2, **c))  # fmt: skip
        next_acct += na
        next_case += sizes.size

    # ---- honest accounts ------------------------------------------------------------------------
    U = n_users
    uid = np.arange(U)
    s_t = sample_times(rng, U, cfg.horizon_days)
    student = rng.random(U) < _STUDENT_RATE
    campus = np.full(U, -1, np.int64)  # campus NAT IP of a student, -1 for none
    on_campus = student & (rng.random(U) < 0.5)
    campus[on_campus] = pop.n_res_ip + pick(rng, zipf_cdf(pop.n_super_ip, 1.0), int(on_campus.sum()))
    geo = rng.exponential(15.0, U)

    def at(ix, etype, t, **kw):
        k = ix.size
        dev, ip = legit_identity(rng, pop, ix)
        ip = np.where(campus[ix] >= 0, campus[ix], ip)
        return part(k, "legit", t=t, account=ix, device=dev, ip=ip, etype=etype,
                    rail=kw.pop("rail", RAIL["wallet"]), geo=geo[ix],
                    sess=rng.lognormal(np.log(90.0), 0.6, k), **kw)  # fmt: skip

    parts.append(at(uid, ETYPE["signup"], s_t))
    fund_t = _within(rng, s_t + rng.lognormal(np.log(DAY), 1.0, U), s_t, H)
    parts.append(at(uid, ETYPE["deposit"], fund_t, rail=RAIL["ach"], amount=rng.lognormal(np.log(500.0), 0.9, U),
                    cp=_ID_PAYER + rng.integers(0, _PAYER_POOL, U), cp_type=CPT["external"]))  # fmt: skip

    # students: school-labelled credits, sometimes within days of opening, and a second refund later
    st = np.flatnonzero(student)
    fresh = rng.random(st.size) < 0.30
    gap = np.where(fresh, rng.uniform(1.0, 20.0, st.size), rng.uniform(20.0, 150.0, st.size)) * DAY
    r1 = s_t[st] + gap
    ok = r1 < H - DAY
    st, r1 = st[ok], r1[ok]
    school = pick(rng, school_cdf, st.size)
    second = rng.random(st.size) < 0.40
    r2 = r1 + rng.uniform(100.0, 130.0, st.size) * DAY
    second &= r2 < H - DAY
    ref_acct = np.concatenate([st, st[second]])
    ref_t = np.concatenate([r1, r2[second]])
    ref_school = np.concatenate([school, school[second]])
    ref_amt = rng.lognormal(np.log(1800.0), 0.6, ref_acct.size)
    parts.append(at(ref_acct, ETYPE["deposit"], ref_t, rail=RAIL["ach"], amount=ref_amt,
                    cp=_ID_SCHOOL + ref_school, cp_type=CPT["external"], category=_CAT_SCHOOL))  # fmt: skip
    ri, _pp = expand(1 + rng.poisson(1.5, ref_acct.size))  # the refund is spent in a few pieces
    w = rng.random(ri.size) + 0.2
    share = w / np.bincount(ri, weights=w)[ri]
    p_t = ref_t[ri] + rng.lognormal(np.log(6 * DAY), 0.9, ri.size)
    keep = p_t < H - 60.0
    ri, share, p_t = ri[keep], share[keep], p_t[keep]
    as_transfer = rng.random(ri.size) < 0.6
    ti, pi = ri[as_transfer], ri[~as_transfer]
    t_rail = np.where(rng.random(ti.size) < 0.5, RAIL["instant"], RAIL["ach"])
    parts.append(at(ref_acct[ti], ETYPE["transfer"], p_t[as_transfer], rail=t_rail,
                    amount=ref_amt[ti] * share[as_transfer], cp=rng.integers(0, U, ti.size), cp_type=CPT["account"]))  # fmt: skip
    mer = _ID_MERCHANT + rng.integers(0, 2000, pi.size)
    parts.append(at(ref_acct[pi], ETYPE["purchase"], p_t[~as_transfer], rail=RAIL["card_cnp"],
                    amount=ref_amt[pi] * share[~as_transfer], cp=mer, cp_type=CPT["merchant"], category=mer % 8))  # fmt: skip

    # everyday activity fills the rest
    n_rest = n - sum(p["t"].size for p in parts)
    if n_rest < 0:
        raise ValueError("n_events too small for this scenario")
    act = np.minimum(pick(rng, pop.activity_cdf, n_rest), U - 1)
    when = _within(rng, s_t[act] + rng.exponential(20 * DAY, n_rest), s_t[act], H)
    kind = rng.choice(4, size=n_rest, p=[0.50, 0.20, 0.15, 0.15])
    for code in range(4):
        sel = np.flatnonzero(kind == code)
        ix, tt, k = act[sel], when[sel], sel.size
        if code == 0:
            mer = _ID_MERCHANT + rng.integers(0, 2000, k)
            parts.append(at(ix, ETYPE["purchase"], tt, rail=RAIL["card_cnp"],
                            amount=np.maximum(1.0, rng.lognormal(np.log(30.0), 0.9, k)), cp=mer,
                            cp_type=CPT["merchant"], category=mer % 8))  # fmt: skip
        elif code == 1:
            parts.append(at(ix, ETYPE["transfer"], tt, rail=np.where(rng.random(k) < 0.5, RAIL["instant"], RAIL["ach"]),
                            amount=np.maximum(1.0, rng.lognormal(np.log(120.0), 1.0, k)),
                            cp=rng.integers(0, U, k), cp_type=CPT["account"]))  # fmt: skip
        elif code == 2:
            parts.append(at(ix, ETYPE["deposit"], tt, rail=RAIL["ach"], amount=rng.lognormal(np.log(1200.0), 0.4, k),
                            cp=_ID_EMPLOYER + rng.integers(0, 800, k), cp_type=CPT["external"]))  # fmt: skip
        else:
            parts.append(at(ix, ETYPE["withdrawal"], tt, rail=RAIL["ach"],
                            amount=np.maximum(1.0, rng.lognormal(np.log(200.0), 0.9, k)),
                            cp=_ID_WITHDRAW + rng.integers(0, 3000, k), cp_type=CPT["external"]))  # fmt: skip
    return parts, np.zeros(n, bool)
