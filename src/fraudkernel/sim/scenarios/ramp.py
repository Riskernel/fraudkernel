"""Fiat on-ramp scams ("pig butchering") and a bank-insider bulk wire run.

Two typologies, both about money leaving a regulated account for a crypto exchange (illustrative defaults;
facts only as context, tagged PUBLIC RECORD):

* ``ramp_scam``: a customer with no crypto history is groomed by a stranger. The sequence follows the shape of the
  FinCEN alert FIN-2023-Alert005 red flags (PUBLIC RECORD): several small first transfers to an exchange ("trial
  transactions"), then larger wires that grow, then payments labelled as fees or taxes. Half the victims first receive a
  large deposit (home-equity money or a liquidated savings account, red flags 5 and 6). Some victims work from a device
  and network the account has never used (red flag 11).
* ``insider_wires``: a wire desk that normally sends modest wires to a few repeat correspondents sends 10 very large
  wires over 6 weeks to one new exchange. The count and the 6 weeks follow the Federal Reserve OIG report on Heartland
  Tri-State Bank (PUBLIC RECORD); the size range (1.4 to 10.3 million) is that report's range, and everything else (the
  desk's own history, the number of desks) is illustrative. The OIG found the wires passed the bank's dual-sign-off
  control, so this replay asks what a monitor watching the desk's own history would have seen.

Honest customers also buy crypto (some regularly from one exchange, some for the first time, in small amounts), and a few
honest customers send a large first-time wire to a new payee, so a new-exchange payment alone is not a verdict.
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

DEFAULT_FRAUD_RATE = 0.004
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
N_EXCHANGES = 30  # exchange counterparties shared by honest buyers, victims and the insider run
CRYPTO_USER_SHARE = 0.08  # customers who buy crypto on their own (illustrative)
CRYPTO_BUY_PROB = 0.15  # an honest crypto user's event that is a purchase at their usual exchange (illustrative)
FIRST_TIMER_PROB = 0.003  # a non-user's event that is a first small crypto purchase (illustrative)
REMOTE_ACCESS_SHARE = 0.30  # victims who act from a device and network never seen on the account (illustrative)
DESK_MEDIAN_WIRE = 60_000.0  # a wire desk's usual wire (illustrative)
INSIDER_WIRES = 10  # wires in one insider run (Fed OIG, PUBLIC RECORD)
INSIDER_DAYS = 42.0  # six weeks (Fed OIG, PUBLIC RECORD)
INSIDER_RANGE = (1.4e6, 10.3e6)  # smallest and largest wire (Fed OIG, PUBLIC RECORD)


def desk_history(
    rng: np.random.Generator, pop, cfg: SimConfig, desk_ids: np.ndarray, per_desk: int, peer_base: int, median: float, rail: int
):
    """Routine wires of the desks: modest amounts to about 20 repeat correspondents each (legitimate traffic)."""
    nd = desk_ids.size * per_desk
    acct = np.repeat(desk_ids, per_desk)
    j = np.repeat(np.arange(desk_ids.size), per_desk)
    dev, ip = legit_identity(rng, pop, acct)
    return part(
        nd, "legit",
        t=sample_times(rng, nd, cfg.horizon_days), account=acct, device=dev, ip=ip,
        cp=peer_base + j * 30 + rng.integers(0, 20, nd), cp_type=CPT["account"], etype=ETYPE["transfer"], rail=rail,
        amount=np.maximum(100.0, rng.lognormal(np.log(median), 0.9, nd)),
        geo=rng.exponential(15.0, nd), sess=rng.lognormal(np.log(300.0), 0.5, nd),
    )  # fmt: skip


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_cust = max(200, n // 15)
    n_fraud_target = int(n * fraud_rate)
    n_vic = max(3, int(n_fraud_target * 0.8) // 8)  # about 8 events per victim case
    n_desk = max(4, n // 20_000)
    n_ins = max(2, int(round(0.6 * n_desk)))
    n_acc = n_cust + n_desk
    pop = make_population(rng, n_acc)
    ext_base = n_acc + 10_000_000  # exchanges (+0..29), lenders (+100..119), other external payees (+200..239)
    peer_base = n_acc + 3 * n_cust
    crypto_user = rng.random(n_cust) < CRYPTO_USER_SHARE
    fav = rng.integers(0, N_EXCHANGES, n_cust)
    parts = []

    # ---- ramp scam victims --------------------------------------------------------------
    k_trial = np.clip(2 + rng.poisson(0.8, n_vic), 2, 4)
    n_big = np.clip(2 + rng.poisson(1.0, n_vic), 2, 5)
    n_fee = rng.integers(0, 3, n_vic)
    size = k_trial + n_big + n_fee
    case, pos = expand(size)
    nv = case.size
    non_users = np.flatnonzero(~crypto_user)
    victim = non_users[rng.integers(0, non_users.size, n_vic)]
    exch = rng.integers(0, N_EXCHANGES, n_vic)
    t0 = rng.uniform(0.02 * H, 0.70 * H, n_vic)
    kind = np.where(pos < k_trial[case], 0, np.where(pos < (k_trial + n_big)[case], 1, 2))  # trial, big, fee
    gap = np.where(kind == 0, rng.lognormal(np.log(1.5 * 86400), 0.6, nv), rng.lognormal(np.log(2.0 * 86400), 0.6, nv))
    gap = np.where(kind == 2, rng.lognormal(np.log(1.0 * 86400), 0.6, nv), gap)
    gap[pos == 0] = 0.0
    c = np.cumsum(gap)
    starts = np.cumsum(size) - size
    rel_t = c - np.repeat(c[starts], size)
    base_big = rng.lognormal(np.log(6000.0), 0.6, n_vic)  # first large wire (illustrative)
    j_big = np.maximum(pos - k_trial[case], 0)
    amt = np.where(
        kind == 0, rng.lognormal(np.log(150.0), 0.5, nv),
        np.where(kind == 1, base_big[case] * 1.4**j_big,
                 0.12 * base_big[case] * 1.4 ** (n_big[case] - 1) * rng.uniform(0.8, 1.2, nv)),
    )  # fmt: skip
    acct = victim[case]
    dev, ip = legit_identity(rng, pop, acct)
    remote = rng.random(n_vic) < REMOTE_ACCESS_SHARE
    dev = np.where(remote[case], 5 * 10**9 + case, dev)
    ip = np.where(remote[case], pop.ip_proxy_base + case % pop.n_proxy_ip, ip)
    wire = rng.random(nv) < 0.8
    rail = np.where(kind == 0, np.where(rng.random(nv) < 0.5, RAIL["ach"], RAIL["instant"]),
                    np.where(wire, RAIL["wire"], RAIL["ach"]))  # fmt: skip
    parts.append(
        part(
            nv,
            "ramp_scam",
            t=t0[case] + rel_t,
            account=acct,
            device=dev,
            ip=ip,
            cp=ext_base + exch[case],
            cp_type=CPT["external"],
            etype=ETYPE["transfer"],
            rail=rail,
            amount=np.maximum(20.0, amt),
            geo=rng.exponential(15.0, nv),
            sess=rng.lognormal(np.log(900.0), 0.5, nv),
            case=case,
            hop=pos,
        )  # fmt: skip
    )
    funded = np.flatnonzero(rng.random(n_vic) < 0.5)  # a large deposit shortly before the big wires
    if funded.size:
        first_big = t0[funded] + rel_t[starts[funded] + k_trial[funded]]
        tot_big = np.array([amt[(case == f) & (kind == 1)].sum() for f in funded])
        nf = funded.size
        parts.append(
            part(
                nf,
                "ramp_scam",
                t=np.maximum(first_big - rng.lognormal(np.log(86400.0), 0.5, nf), 60.0),
                account=victim[funded],
                device=dev[starts[funded]],
                ip=ip[starts[funded]],
                cp=ext_base + 100 + rng.integers(0, 20, nf),
                cp_type=CPT["external"],
                etype=ETYPE["deposit"],
                rail=RAIL["ach"],
                amount=tot_big * rng.uniform(0.9, 1.1, nf),
                geo=rng.exponential(15.0, nf),
                sess=rng.lognormal(np.log(300.0), 0.5, nf),
                case=funded,
                hop=0,
            )  # fmt: skip
        )

    # ---- bank-insider bulk wires --------------------------------------------------------
    desk_ids = n_cust + np.arange(n_desk)
    ins_desk = desk_ids[rng.permutation(n_desk)[:n_ins]]
    icase, ipos = expand(np.full(n_ins, INSIDER_WIRES))
    ni = icase.size
    it0 = rng.uniform(0.20 * H, 0.65 * H, n_ins)
    it = (
        it0[icase]
        + ipos / (INSIDER_WIRES - 1) * INSIDER_DAYS * 86400.0
        + np.where(ipos > 0, rng.uniform(-1, 1, ni) * 86400.0, 0.0)
    )
    iexch = rng.integers(0, N_EXCHANGES, n_ins)
    iamt = np.clip(rng.lognormal(np.log(4.0e6), 0.6, ni), *INSIDER_RANGE)
    iacct = ins_desk[icase]
    idev, iip = legit_identity(rng, pop, iacct)
    idev = pop.home_dev[iacct]
    parts.append(
        part(
            ni,
            "insider_wires",
            t=it,
            account=iacct,
            device=idev,
            ip=pop.home_ip[iacct],
            cp=ext_base + iexch[icase],
            cp_type=CPT["external"],
            etype=ETYPE["transfer"],
            rail=RAIL["wire"],
            amount=iamt,
            geo=rng.exponential(15.0, ni),
            sess=rng.lognormal(np.log(300.0), 0.5, ni),
            case=n_vic + icase,
            hop=ipos,
        )  # fmt: skip
    )

    # ---- legitimate traffic -------------------------------------------------------------
    per_desk = max(20, min(150, n // 1000))
    parts.append(desk_history(rng, pop, cfg, desk_ids, per_desk, peer_base, DESK_MEDIAN_WIRE, RAIL["wire"]))
    n_used = sum(p["t"].size for p in parts)
    nl = n - n_used
    if nl < n // 2:
        raise ValueError("fraud_rate is too high for this scenario at this size")
    acct = pick(rng, pop.activity_cdf, nl)
    acct = np.where(acct >= n_cust, rng.integers(0, n_cust, nl), acct)  # desks only carry their own wires
    dev, ip = legit_identity(rng, pop, acct)
    newdev = rng.random(nl) < cfg.legit_new_device_rate
    dev = np.where(newdev, 6 * 10**9 + np.arange(nl), dev)
    j = np.floor(rng.exponential(1.5, nl)).astype(np.int64)
    payee = (acct * 2654435761 + j * 40503) % n_cust
    rail = rng.choice([RAIL["instant"], RAIL["ach"], RAIL["wire"]], nl, p=[0.45, 0.45, 0.10])
    tail = rng.random(nl) < cfg.legit_new_payee_rate
    payee = np.where(tail, rng.integers(0, n_acc + 3 * n_cust, nl), payee)
    cp_type = np.full(nl, CPT["account"], np.int8)
    to_ext = rng.random(nl) < cfg.legit_external_rate  # cards, bill payers, ATMs
    payee = np.where(to_ext, ext_base + 200 + rng.integers(0, 40, nl), payee)
    cp_type = np.where(to_ext, CPT["external"], cp_type)
    big = rng.random(nl) < 0.05  # rent, deposits, tuition: large legitimate transfers
    amount = np.where(big, rng.lognormal(np.log(1500.0), 0.7, nl), rng.lognormal(np.log(70.0), 1.2, nl))
    # honest crypto purchases: regular buyers at their usual exchange; a few first-timers, small
    buy = crypto_user[acct] & (rng.random(nl) < CRYPTO_BUY_PROB)
    first = ~crypto_user[acct] & (rng.random(nl) < FIRST_TIMER_PROB)
    payee = np.where(buy, ext_base + fav[acct], np.where(first, ext_base + rng.integers(0, N_EXCHANGES, nl), payee))
    cp_type = np.where(buy | first, CPT["external"], cp_type)
    bigbuy = buy & (rng.random(nl) < 0.03)
    amount = np.where(buy, rng.lognormal(np.log(400.0), 0.9, nl) * np.where(bigbuy, 10.0, 1.0),
                      np.where(first, rng.lognormal(np.log(150.0), 0.8, nl), amount))  # fmt: skip
    parts.append(
        part(
            nl,
            "legit",
            t=sample_times(rng, nl, cfg.horizon_days),
            account=acct,
            device=dev,
            ip=ip,
            cp=payee,
            cp_type=cp_type,
            etype=ETYPE["transfer"],
            rail=np.where(buy & bigbuy, RAIL["wire"], rail),
            amount=np.maximum(1.0, amount),
            geo=rng.exponential(15.0, nl),
            sess=rng.lognormal(np.log(150.0), 0.6, nl),
        )  # fmt: skip
    )
    return parts, np.zeros(n, bool)
