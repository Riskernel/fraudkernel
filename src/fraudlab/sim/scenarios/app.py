"""Instant payments and authorised-push-payment (APP) scams with mule chains.

An APP scam: the victim is tricked into sending the money themselves, so the payment looks
authorised. The money is then moved on through a chain of mule accounts and cashed out.

* ``app_scam_payment``: victim -> first mule, 1 to 3 payments, large, new payee, long session.
* ``mule_hop``: mule i -> mule i+1 ... -> external cash-out, minutes apart. Chain length 2 to 5.

Mules are reused across cases (Zipf), and mules run by one operator share devices and an IP.
Defaults are illustrative (docs/design.md, section 3.2).
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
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

DEFAULT_FRAUD_RATE = 0.005
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0  # victims authorise the payment; no first-party dispute modelled
MULE_HERDER_SIZE = 6  # mule accounts per operator (illustrative)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_cust = max(200, n // 15)
    n_fraud_target = int(n * fraud_rate)
    n_cases = max(2, n_fraud_target // 5)
    n_mule = max(12, n_cases * 2)
    n_acc = n_cust + n_mule  # mules are ordinary-looking accounts with background activity
    pop = make_population(rng, n_acc)
    att_dev = pop.dev_attacker_base
    herder = np.arange(n_mule) // MULE_HERDER_SIZE
    mule_dev = att_dev + herder
    mule_ip = pop.ip_proxy_base + herder % pop.n_proxy_ip
    ext_base = n_acc + 10_000_000  # external cash-out destinations (exchanges, ATMs, gift cards)

    parts = []
    # ---- scam cases -------------------------------------------------------------------
    n_pay = np.clip(1 + rng.poisson(0.6, n_cases), 1, 3)
    chain = rng.integers(2, 6, n_cases)  # number of mule accounts in the chain
    mules = np.zeros((n_cases, 5), np.int64)
    mules[:, 0] = pick(rng, zipf_cdf(n_mule, 1.0), n_cases)  # entry mules are reused heavily
    mules[:, 1:] = rng.integers(0, n_mule, (n_cases, 4))
    for j in range(1, 5):  # consecutive mules must differ
        same = mules[:, j] == mules[:, j - 1]
        mules[same, j] = (mules[same, j] + 1) % n_mule
    victim = rng.integers(0, n_cust, n_cases)
    t0 = rng.uniform(0.02 * H, 0.95 * H, n_cases)

    pcase, ppos = expand(n_pay)
    npay = pcase.size
    pay_t = t0[pcase] + ppos * rng.lognormal(np.log(3 * 3600.0), 0.8, npay)
    acct = victim[pcase]
    dev, ip = legit_identity(rng, pop, acct)
    amt = np.maximum(200.0, rng.lognormal(np.log(2500.0), 0.7, npay))
    pay = part(
        npay, "app_scam_payment",
        t=pay_t, account=acct, device=dev, ip=ip, cp=n_cust + mules[pcase, 0],
        cp_type=CPT["account"], etype=ETYPE["transfer"],
        rail=np.where(rng.random(npay) < 0.9, RAIL["instant"], RAIL["wire"]), amount=amt,
        geo=rng.exponential(15.0, npay), sess=rng.lognormal(np.log(900.0), 0.5, npay),
        case=pcase, hop=0,
    )  # fmt: skip
    parts.append(pay)

    total = np.zeros(n_cases)
    np.add.at(total, pcase, amt)
    last_pay = np.zeros(n_cases)
    np.maximum.at(last_pay, pcase, pay_t)
    hcase, hpos = expand(chain)  # hpos 0..L-1: mule hpos -> mule hpos+1 (last: -> external)
    nh = hcase.size
    lag = rng.lognormal(np.log(4 * 3600.0), 1.2, nh)  # mules hold funds for hours (illustrative)
    starts = np.cumsum(chain) - chain
    c = np.cumsum(lag)
    cum = c - np.repeat(c[starts] - lag[starts], chain)  # cumulative lag within each case
    src = mules[hcase, hpos]
    is_last = hpos == chain[hcase] - 1
    nxt = mules[hcase, np.minimum(hpos + 1, 4)]
    cp = np.where(is_last, ext_base + rng.integers(0, 40, nh), n_cust + nxt)
    parts.append(
        part(
            nh, "mule_hop",
            t=last_pay[hcase] + cum, account=n_cust + src, device=mule_dev[src],
            ip=mule_ip[src], cp=cp, cp_type=np.where(is_last, CPT["external"], CPT["account"]),
            etype=ETYPE["transfer"], rail=RAIL["instant"],
            amount=total[hcase] * (0.985 ** (hpos + 1)) * rng.uniform(0.97, 1.0, nh),
            geo=rng.lognormal(np.log(800.0), 0.8, nh), sess=rng.uniform(5, 40, nh),
            case=hcase, hop=hpos + 1,
        )  # fmt: skip
    )

    # ---- legitimate traffic -----------------------------------------------------------
    n_fr = sum(p["t"].size for p in parts)
    nl = n - n_fr
    acct = pick(rng, pop.activity_cdf, nl)
    dev, ip = legit_identity(rng, pop, acct)
    j = np.floor(rng.exponential(1.5, nl)).astype(np.int64)  # payee slot: small j = repeat payee
    payee = (acct * 2654435761 + j * 40503) % n_cust  # popular payees overlap across accounts
    rail = rng.choice([RAIL["instant"], RAIL["ach"], RAIL["wire"]], nl, p=[0.55, 0.35, 0.10])
    big = rng.random(nl) < 0.05  # rent, deposits, tuition: large legitimate transfers
    amount = np.where(big, rng.lognormal(np.log(1500.0), 0.7, nl), rng.lognormal(np.log(70.0), 1.2, nl))
    geo = rng.exponential(15.0, nl)
    parts.append(
        part(
            nl, "legit",
            t=sample_times(rng, nl, cfg.horizon_days), account=acct, device=dev, ip=ip,
            cp=payee, cp_type=CPT["account"], etype=ETYPE["transfer"], rail=rail,
            amount=np.maximum(1.0, amount), geo=geo, sess=rng.lognormal(np.log(150.0), 0.6, nl),
        )  # fmt: skip
    )
    return parts, np.zeros(n, bool)
