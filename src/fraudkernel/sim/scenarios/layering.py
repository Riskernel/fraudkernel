"""Wallet-to-wallet layering after a cold-wallet theft.

One theft per case. The shape follows the public account of the February 2025 Bybit theft and its laundering (REPORTED by
analytics firms, PUBLIC RECORD for the FBI notice); every number here is illustrative and only the order of steps is
taken from the record:

* ``heist_outflow`` (hop 0): a treasury account that normally sends large but routine transfers to a few repeat
  warm wallets sends one very large transfer to an address it has never used.
* ``layering_hop`` (hop 1): within two hours the receiving wallet splits the money into 20 to 50 tranches sent to new
  wallets (the reports say about 50 wallets in two hours). Tranches are kept below a cap (the reports say tranches under
  500 thousand dollars), so an amount rule sees nothing.
* later hops (2 to 4): each tranche is forwarded through one or two more fresh wallets (swaps, bridges, mixers), hours apart,
  then about two thirds are sent to a cash-out destination from a shared pool that honest customers also use; the rest
  stays put (the reports say a large share stayed stationary).

The labels arrive late: the public list of thief addresses came days after the theft. The label spec in
``sim/config.py`` uses a median of 5 days (illustrative; the FBI notice came 5 days after, INFERENCE from dates).

Honest traffic includes payroll-style batch payers that pay many repeat payees within an hour, so a burst of payments
from one account is not a verdict by itself.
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
)  # fmt: skip
from ..config import SimConfig
from .ramp import desk_history

DEFAULT_FRAUD_RATE = 0.006
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
FANOUT_MEDIAN, FANOUT_MIN, FANOUT_MAX = 30, 12, 50  # tranches per theft (illustrative; the reports say about 50)
TRANCHE_CAP = 500_000.0  # tranches stay under this (illustrative, from the reported 500 thousand dollar tranches)
CASHOUT_SHARE = 0.65  # tranches that reach a cash-out destination; the rest stay stationary (illustrative)
TREASURY_MEDIAN = 250_000.0  # a treasury's usual transfer (illustrative)
EVENTS_PER_CASE = 120  # about, for sizing the number of thefts


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_cust = max(200, n // 15)
    n_fraud_target = int(n * fraud_rate)
    n_case = max(2, n_fraud_target // EVENTS_PER_CASE)
    k = np.clip(rng.poisson(FANOUT_MEDIAN, n_case), FANOUT_MIN, FANOUT_MAX)
    lvl = rng.choice([0, 1, 2], size=int(k.sum()), p=[0.3, 0.4, 0.3])  # extra wallets after the first tranche wallet
    cash = rng.random(lvl.size) < CASHOUT_SHARE
    n_wallet = n_case + int((1 + lvl).sum())
    n_acc = n_cust + n_case + n_wallet  # customers, treasuries, then attacker wallets (ordinary-looking accounts)
    pop = make_population(rng, n_acc)
    ext_base = n_acc + 10_000_000  # shared cash-out pool (+0..39), also used by honest customers
    peer_base = n_acc + 3 * n_cust
    treas = n_cust + np.arange(n_case)
    w0 = n_cust + n_case + np.arange(n_case)  # first attacker wallet of each theft
    bw0 = n_cust + 2 * n_case + np.cumsum(1 + lvl) - (1 + lvl)  # first wallet of each branch
    op_dev = pop.dev_attacker_base + np.arange(n_case)  # one operator per theft: shared device and network
    op_ip = pop.ip_proxy_base + np.arange(n_case) % pop.n_proxy_ip
    parts = []

    # ---- the theft ----------------------------------------------------------------------
    t0 = rng.uniform(0.05 * H, 0.70 * H, n_case)
    total = np.clip(rng.lognormal(np.log(3.0e6), 0.5, n_case), 1.0e6, 8.0e6)
    parts.append(
        part(
            n_case,
            "heist_outflow",
            t=t0,
            account=treas,
            device=pop.home_dev[treas],
            ip=pop.home_ip[treas],
            cp=w0,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wallet"],
            amount=total,
            geo=rng.exponential(15.0, n_case),
            sess=rng.lognormal(np.log(400.0), 0.4, n_case),
            case=np.arange(n_case),
            hop=0,
        )  # fmt: skip
    )
    # ---- hop 1: split into tranches within two hours ------------------------------------
    bcase, bpos = expand(k)
    nb = bcase.size
    tranche = np.minimum(total[bcase] / k[bcase] * rng.uniform(0.7, 1.3, nb), TRANCHE_CAP * rng.uniform(0.5, 1.0, nb))
    t1 = t0[bcase] + 120.0 + rng.uniform(0.0, 7200.0, nb)
    parts.append(
        part(
            nb,
            "layering_hop",
            t=t1,
            account=w0[bcase],
            device=op_dev[bcase],
            ip=op_ip[bcase],
            cp=bw0,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wallet"],
            amount=tranche,
            geo=rng.lognormal(np.log(800.0), 0.8, nb),
            sess=rng.uniform(5, 40, nb),
            case=bcase,
            hop=1,
        )  # fmt: skip
    )
    # ---- hops 2 to 4: forward through fresh wallets, then cash out or stay put -----------
    nsteps = lvl + cash.astype(np.int64)
    sel = np.flatnonzero(nsteps > 0)
    sb, spos = expand(nsteps[sel])
    b = sel[sb]
    ns = b.size
    lag = rng.lognormal(np.log(5 * 3600.0), 1.0, ns)
    c = np.cumsum(lag)
    starts = np.cumsum(nsteps[sel]) - nsteps[sel]
    cum = c - np.repeat(c[starts] - lag[starts], nsteps[sel])
    is_last_cash = cash[b] & (spos == nsteps[b] - 1)
    nxt = np.where(is_last_cash, ext_base + rng.integers(0, 40, ns), bw0[b] + spos + 1)
    parts.append(
        part(
            ns,
            "layering_hop",
            t=t1[b] + cum,
            account=bw0[b] + spos,
            device=op_dev[bcase[b]],
            ip=op_ip[bcase[b]],
            cp=nxt,
            cp_type=np.where(is_last_cash, CPT["external"], CPT["account"]),
            etype=ETYPE["transfer"],
            rail=RAIL["wallet"],
            amount=tranche[b] * rng.uniform(0.985, 1.0, ns) ** (spos + 1),
            geo=rng.lognormal(np.log(800.0), 0.8, ns),
            sess=rng.uniform(5, 40, ns),
            case=bcase[b],
            hop=2 + spos,
        )  # fmt: skip
    )

    # ---- legitimate traffic -------------------------------------------------------------
    per_t = max(20, min(150, n // 1000))
    parts.append(desk_history(rng, pop, cfg, treas, per_t, peer_base, TREASURY_MEDIAN, RAIL["wallet"]))
    n_batch = max(3, n_cust // 100)  # payroll-style payers: bursts to repeat payees
    bsize = rng.integers(10, 31, n_batch * 3)
    gcase, gpos = expand(bsize)
    payer = np.repeat(rng.integers(0, n_cust, n_batch), 3)[gcase]
    bt0 = np.repeat(sample_times(rng, bsize.size, cfg.horizon_days), bsize)
    bdev, bip = legit_identity(rng, pop, payer)
    ng = gcase.size
    parts.append(
        part(
            ng,
            "legit",
            t=bt0 + gpos * rng.uniform(5.0, 120.0, ng),
            account=payer,
            device=bdev,
            ip=bip,
            cp=(payer * 2654435761 + (gpos % 25) * 40503) % n_cust,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wallet"],
            amount=np.maximum(5.0, rng.lognormal(np.log(120.0), 0.7, ng)),
            geo=rng.exponential(15.0, ng),
            sess=rng.lognormal(np.log(150.0), 0.6, ng),
        )  # fmt: skip
    )
    n_used = sum(p["t"].size for p in parts)
    nl = n - n_used
    if nl < n // 2:
        raise ValueError("fraud_rate is too high for this scenario at this size")
    acct = pick(rng, pop.activity_cdf, nl)
    acct = np.where(acct >= n_cust, rng.integers(0, n_cust, nl), acct)
    dev, ip = legit_identity(rng, pop, acct)
    j = np.floor(rng.exponential(1.5, nl)).astype(np.int64)
    payee = (acct * 2654435761 + j * 40503) % n_cust
    rail = rng.choice([RAIL["wallet"], RAIL["instant"], RAIL["ach"]], nl, p=[0.5, 0.3, 0.2])
    tail = rng.random(nl) < cfg.legit_new_payee_rate
    payee = np.where(tail, rng.integers(0, n_cust, nl), payee)
    to_ext = rng.random(nl) < cfg.legit_external_rate
    payee = np.where(to_ext, ext_base + rng.integers(0, 40, nl), payee)
    big = rng.random(nl) < 0.05
    amount = np.where(big, rng.lognormal(np.log(1500.0), 0.7, nl), rng.lognormal(np.log(70.0), 1.2, nl))
    parts.append(
        part(
            nl,
            "legit",
            t=sample_times(rng, nl, cfg.horizon_days),
            account=acct,
            device=dev,
            ip=ip,
            cp=payee,
            cp_type=np.where(to_ext, CPT["external"], CPT["account"]),
            etype=ETYPE["transfer"],
            rail=rail,
            amount=np.maximum(1.0, amount),
            geo=rng.exponential(15.0, nl),
            sess=rng.lognormal(np.log(150.0), 0.6, nl),
        )  # fmt: skip
    )
    return parts, np.zeros(n, bool)
