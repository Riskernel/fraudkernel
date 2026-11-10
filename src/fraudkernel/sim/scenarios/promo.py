"""Sign-up and promo abuse.

Every user has a ``signup``; most redeem a sign-up promo and some are referred by an existing user.

* ``promo_farm``: one operator opens many accounts on a handful of shared devices and IPs; each
  signs up, redeems the bonus within minutes, and cashes out to a shared destination.
* ``referral_ring``: accounts refer each other in a chain to collect referral bonuses; devices
  are distinct but the IPs come from a small proxy pool.

Defaults are illustrative (docs/design.md, section 3.4).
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
)  # fmt: skip
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.03
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
_BONUS = np.array([10.0, 15.0, 20.0, 25.0, 30.0])  # promo campaign bonus in dollars (illustrative)
_REF_BONUS = 20.0
_MIX_FARM = 0.6
_LEGIT_CASHOUT_RATE = 0.35  # share of honest redeemers who cash out (illustrative)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    n_legit_users = max(100, int((n - n_fraud) / 4.0))
    # fraud accounts get ids after the legitimate users
    pop = make_population(rng, n_legit_users, super_ip_rate=0.08)  # campuses and offices
    att_dev = pop.dev_attacker_base
    next_acct = n_legit_users
    next_case = 0
    parts = []

    # ---- device-farm operators ---------------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * _MIX_FARM) // 3, 40, 0.7, 5, 400)  # accounts per farm
    fcase, _ = expand(sizes)
    na = fcase.size
    if na:
        t0 = rng.uniform(0.02 * H, 0.9 * H, sizes.size)
        n_dev = np.maximum(1, sizes // 8)
        camp = rng.integers(0, len(_BONUS), sizes.size)
        acct = next_acct + np.arange(na)
        sign_t = t0[fcase] + rng.random(na) * 2 * 86400.0
        dev = att_dev + fcase * 16 + (rng.random(na) * n_dev[fcase]).astype(np.int64)
        ip = pop.ip_proxy_base + (fcase * 6 + rng.integers(0, 6, na)) % pop.n_proxy_ip
        common = dict(account=acct, device=dev, ip=ip, case=next_case + fcase,
                      geo=rng.lognormal(np.log(2000.0), 0.8, na))  # fmt: skip
        red_t = sign_t + rng.lognormal(np.log(300.0), 0.6, na)
        cash_t = red_t + rng.lognormal(np.log(2 * 3600.0), 0.8, na)
        bonus = _BONUS[camp[fcase]]
        dest = 5_000_000 + fcase * 3 + rng.integers(0, 3, na)  # shared cash-out destinations
        parts.append(part(na, "promo_farm", t=sign_t, etype=ETYPE["signup"], rail=RAIL["wallet"],
                          sess=rng.uniform(5, 30, na), hop=0, **common))  # fmt: skip
        parts.append(part(na, "promo_farm", t=red_t, etype=ETYPE["promo_redeem"], rail=RAIL["wallet"],
                          amount=bonus, cp=camp[fcase], cp_type=CPT["promo"],
                          sess=rng.uniform(5, 30, na), hop=1, **common))  # fmt: skip
        parts.append(part(na, "promo_farm", t=cash_t, etype=ETYPE["cashout"], rail=RAIL["ach"],
                          amount=bonus * rng.uniform(0.8, 1.0, na), cp=dest, cp_type=CPT["external"],
                          sess=rng.uniform(10, 60, na), hop=2, **common))  # fmt: skip
        next_acct += na
        next_case += sizes.size

    # ---- referral rings -------------------------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * (1 - _MIX_FARM)) // 4, 12, 0.6, 4, 80)
    rcase, rpos = expand(sizes)
    na = rcase.size
    if na:
        t0 = rng.uniform(0.02 * H, 0.9 * H, sizes.size)
        acct = next_acct + np.arange(na)
        referrer = np.where(rpos > 0, acct - 1, -1)
        sign_t = t0[rcase] + rpos * rng.lognormal(np.log(3 * 3600.0), 0.7, na)
        dev = att_dev + 1_000_000 + acct  # distinct devices (emulator per account)
        ip = pop.ip_proxy_base + (rcase * 5 + rng.integers(0, 5, na)) % pop.n_proxy_ip
        common = dict(account=acct, device=dev, ip=ip, case=next_case + rcase, hop=rpos,
                      geo=rng.lognormal(np.log(1500.0), 0.8, na))  # fmt: skip
        red_t = sign_t + rng.lognormal(np.log(600.0), 0.6, na)
        parts.append(part(na, "referral_ring", t=sign_t, etype=ETYPE["signup"], rail=RAIL["wallet"],
                          ref=referrer, sess=rng.uniform(5, 30, na), **common))  # fmt: skip
        parts.append(part(na, "referral_ring", t=red_t, etype=ETYPE["promo_redeem"], rail=RAIL["wallet"],
                          amount=_BONUS[1], cp=1, cp_type=CPT["promo"], sess=rng.uniform(5, 30, na),
                          **common))  # fmt: skip
        has_ref = rpos > 0
        m = has_ref.sum()
        rb = {k: (v[has_ref] if isinstance(v, np.ndarray) else v) for k, v in common.items()}
        rb["account"] = acct[has_ref] - 1  # the referrer collects the bonus
        parts.append(part(m, "referral_ring", t=sign_t[has_ref] + 60.0, etype=ETYPE["referral_bonus"],
                          rail=RAIL["wallet"], amount=_REF_BONUS, cp=1, cp_type=CPT["promo"],
                          ref=acct[has_ref], sess=0.0, **rb))  # fmt: skip
        cash_t = red_t + rng.lognormal(np.log(6 * 3600.0), 0.8, na)
        parts.append(part(na, "referral_ring", t=cash_t, etype=ETYPE["cashout"], rail=RAIL["ach"],
                          amount=_BONUS[1] + _REF_BONUS * rng.integers(0, 2, na),
                          cp=6_000_000 + rcase * 2, cp_type=CPT["external"],
                          sess=rng.uniform(10, 60, na), **common))  # fmt: skip
        next_acct += na
        next_case += sizes.size

    # ---- legitimate users -----------------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    U = n_legit_users
    uid = np.arange(U)
    s_t = sample_times(rng, U, cfg.horizon_days)
    redeem = rng.random(U) < 0.7
    referred = (rng.random(U) < 0.08) & (uid > 0)
    ref_id = np.where(referred, (rng.random(U) * uid).astype(np.int64), -1)  # an earlier user
    cash = redeem & (rng.random(U) < _LEGIT_CASHOUT_RATE)  # honest users withdraw their bonus too
    n_pur = nl - U - int(redeem.sum()) - int(referred.sum()) - int(cash.sum())
    if n_pur < 0:
        raise ValueError("n_events too small for this scenario")
    dev, ip = legit_identity(rng, pop, uid)
    base = dict(device=dev, ip=ip)
    geo = rng.exponential(15.0, U)

    def at(ix, etype, t, **kw):
        m = ix.size
        return part(m, "legit", t=t, account=ix, device=base["device"][ix], ip=base["ip"][ix],
                    etype=etype, rail=kw.pop("rail", RAIL["wallet"]),
                    geo=geo[ix], sess=rng.lognormal(np.log(90.0), 0.6, m), **kw)  # fmt: skip

    parts.append(at(uid, ETYPE["signup"], s_t, ref=ref_id))
    r = np.flatnonzero(redeem)
    camp = rng.integers(0, len(_BONUS), r.size)
    parts.append(at(r, ETYPE["promo_redeem"], s_t[r] + rng.lognormal(np.log(1800.0), 1.0, r.size),
                    amount=_BONUS[camp], cp=camp, cp_type=CPT["promo"]))  # fmt: skip
    cb = _BONUS[camp][cash[r]]
    c = np.flatnonzero(cash)
    parts.append(at(c, ETYPE["cashout"], s_t[c] + rng.lognormal(np.log(3 * 86400.0), 1.2, c.size),
                    amount=cb * rng.uniform(0.8, 1.0, c.size), rail=RAIL["ach"],
                    cp=7_000_000 + c, cp_type=CPT["external"]))  # fmt: skip
    q = np.flatnonzero(referred)
    parts.append(at(ref_id[q], ETYPE["referral_bonus"], s_t[q] + 120.0, amount=_REF_BONUS,
                    cp=0, cp_type=CPT["promo"], ref=q))  # fmt: skip
    act = np.minimum(pick(rng, pop.activity_cdf, n_pur), U - 1)
    pt = s_t[act] + rng.exponential(20 * 86400.0, n_pur)
    parts.append(at(act, ETYPE["purchase"], pt, amount=np.maximum(1.0, rng.lognormal(np.log(30.0), 0.9, n_pur)),
                    rail=RAIL["card_cnp"]))  # fmt: skip
    ff_eligible = np.zeros(n, bool)
    return parts, ff_eligible
