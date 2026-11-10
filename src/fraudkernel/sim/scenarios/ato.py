"""Account takeover with a payout-method change (a wallet / marketplace / betting style platform).

* ``credential_stuffing``: bursts of failed logins from one attacker device across many accounts.
  Almost never reported, so almost never labelled unless the legacy queue happens to review one.
* ``ato_takeover``: failed logins, a successful login from a new device behind a popular proxy,
  a payout-method change to an attacker-owned destination (reused across cases), then 1 to 3
  withdrawals within hours.

Defaults are illustrative (docs/design.md, section 3.3).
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

DEFAULT_FRAUD_RATE = 0.006
DEFAULT_FRIENDLY_FRAUD_RATE = 0.002  # "I never made that withdrawal" on a withdrawal they made
_MIX_CS = 0.40  # share of fraud events that are credential stuffing


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_acc = max(200, n // 30)
    pop = make_population(rng, n_acc)
    att_dev = pop.dev_attacker_base
    n_rings = max(2, n // 20_000)
    n_fraud = int(n * fraud_rate)
    pay_base = 2 * n_acc  # payout-method ids: n_acc..2n_acc-1 second legit method, then attackers
    n_att_payout = max(5, n // 5000)
    payout_cdf = zipf_cdf(n_att_payout, 1.1)

    def proxy_ip(k):
        return pop.ip_proxy_base + pick(rng, pop.proxy_cdf, k)

    parts = []
    # ---- credential stuffing campaigns ---------------------------------------------------
    sizes = fit_sizes(rng, int(n_fraud * _MIX_CS), 150, 0.8, 20, 800)
    case, _ = expand(sizes)
    k = case.size
    off = 0
    if k:
        t0 = rng.uniform(0.02 * H, 0.95 * H, sizes.size)
        ring = rng.integers(0, n_rings, sizes.size)
        parts.append(
            part(
                k, "credential_stuffing",
                t=t0[case] + rng.random(k) * 3600.0, account=rng.integers(0, n_acc, k),
                device=att_dev + ring[case] * 8 + rng.integers(0, 2, k), ip=proxy_ip(k),
                etype=ETYPE["login_failed"], rail=RAIL["wallet"],
                geo=rng.lognormal(np.log(3000.0), 0.7, k), sess=rng.uniform(0.5, 4, k),
                case=case,
            )
        )  # fmt: skip
        off = sizes.size

    # ---- takeovers ----------------------------------------------------------------------
    n_to = max(2, int(n_fraud * (1 - _MIX_CS)) // 6)
    victim = rng.integers(0, n_acc, n_to)
    t0 = rng.uniform(0.02 * H, 0.95 * H, n_to)
    ring = rng.integers(0, n_rings, n_to)
    dev = att_dev + ring * 8 + rng.integers(0, 2, n_to)
    ip = proxy_ip(n_to)
    dest = pay_base + pick(rng, payout_cdf, n_to)
    cid = off + np.arange(n_to)
    nf = rng.poisson(1.0, n_to).clip(0, 4)
    nw = rng.integers(1, 4, n_to)
    pc_t = t0 + rng.lognormal(np.log(8 * 60.0), 0.6, n_to)

    def evt(idx_case, etype, t, amount=0.0, cp=None, cp_type=CPT["none"], hop=0, sess=None, rail=RAIL["wallet"]):
        m = idx_case.size
        return part(
            m, "ato_takeover",
            t=t, account=victim[idx_case], device=dev[idx_case], ip=ip[idx_case],
            cp=-1 if cp is None else cp, cp_type=cp_type, etype=etype, rail=rail, amount=amount,
            geo=rng.lognormal(np.log(2500.0), 0.7, m),
            sess=rng.uniform(3, 25, m) if sess is None else sess, case=cid[idx_case], hop=hop,
        )  # fmt: skip

    fc, _ = expand(nf)
    parts.append(evt(fc, ETYPE["login_failed"], t0[fc] - rng.random(fc.size) * 600.0))
    allc = np.arange(n_to)
    parts.append(evt(allc, ETYPE["login"], t0, hop=1))
    parts.append(
        evt(allc, ETYPE["payout_change"], pc_t, cp=dest, cp_type=CPT["payout_method"], hop=2,
            sess=rng.uniform(20, 90, n_to))
    )  # fmt: skip
    wc, wpos = expand(nw)
    parts.append(
        evt(wc, ETYPE["withdrawal"],
            pc_t[wc] + (wpos + 1) * rng.lognormal(np.log(2 * 3600.0), 0.8, wc.size),
            amount=np.maximum(50.0, rng.lognormal(np.log(600.0), 0.7, wc.size)),  # pyright: ignore[reportArgumentType]
            cp=dest[wc], cp_type=CPT["payout_method"], hop=3 + wpos, rail=RAIL["ach"],  # pyright: ignore[reportArgumentType]
            sess=rng.uniform(10, 60, wc.size))
    )  # fmt: skip

    # ---- legitimate traffic -------------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    acct = pick(rng, pop.activity_cdf, nl)
    dv, ipp = legit_identity(rng, pop, acct)
    kind = rng.choice(5, nl, p=[0.50, 0.03, 0.26, 0.20, 0.01])  # login, login_failed, purchase, withdrawal, payout_change
    etype = np.array([ETYPE["login"], ETYPE["login_failed"], ETYPE["purchase"],
                      ETYPE["withdrawal"], ETYPE["payout_change"]], np.int8)[kind]  # fmt: skip
    amount = np.zeros(nl)
    amount[kind == 2] = rng.lognormal(np.log(25.0), 0.9, (kind == 2).sum())
    amount[kind == 3] = rng.lognormal(np.log(90.0), 0.9, (kind == 3).sum())
    rail = np.array([RAIL["wallet"], RAIL["wallet"], RAIL["card_cnp"], RAIL["ach"], RAIL["wallet"]],
                    np.int8)[kind]  # fmt: skip
    second = rng.random(nl) < 0.07
    method = np.where((kind == 4) | second, n_acc + acct, acct)
    has_cp = (kind == 3) | (kind == 4)
    geo = rng.exponential(15.0, nl)
    far = rng.random(nl) < 0.08
    geo[far] = rng.lognormal(np.log(300.0), 0.8, far.sum())
    legit = part(
        nl, "legit",
        t=sample_times(rng, nl, cfg.horizon_days), account=acct, device=dv, ip=ipp,
        cp=np.where(has_cp, method, -1), cp_type=np.where(has_cp, CPT["payout_method"], CPT["none"]),
        etype=etype, rail=rail, amount=np.maximum(0.0, amount), geo=geo,
        sess=rng.lognormal(np.log(120.0), 0.6, nl),
    )  # fmt: skip
    parts.append(legit)
    ff_eligible = np.concatenate([np.zeros(n_fr, bool), kind == 3])
    return parts, ff_eligible
