"""Partner settlement: a payments company books volume for partners and the cash arrives days later, except for one kind.

A payments company processes card volume for partner businesses (resellers, merchants, third-party acquirers). Each
'payment' event is volume booked for a partner: 'amount' is the booked amount, 'account_id' is the partner and
'counterparty_id' is the partner's settlement bank account. Each 'deposit' event is cash that reached that bank account.

* honest partners: every booking is followed by a deposit of the same amount two to three days later (a lognormal lag
  capped at 4.5 days). A few percent settle late (6 to 14 days) and a small share never settle (reversed), so honest
  partners carry some gap too.
* phantom_partner (fraud): a partner that books volume of an honest size and rate for 60 to 180 days and never settles
  a cent. Its events look like any other partner's: same identity model, same amount distribution. Only the missing
  deposits tell it apart.

This is a SIMULATED stand-in for one control idea (match booked volume to cash received). It is not a model of any real
company, and nothing here says what a real signal looked like in any real case. Labels arrive months after the last
booking (config.DEFAULT_LABEL_SPECS), so use horizon_days=360. Every default below is illustrative.
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
    DAY,
    ETYPE,
    RAIL,
    fit_sizes,
    legit_identity,
    make_population,
    part,
    pick,
    sample_times,
    zipf_cdf,
)  # fmt: skip
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.01
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
N_PARTNERS = 500  # honest partners (illustrative)
PARTNER_ZIPF = 0.8  # honest volume is spread unevenly over partners (illustrative)
LAG_MEDIAN_DAYS, LAG_SIGMA, LAG_CAP_DAYS = 2.5, 0.25, 4.5  # normal settlement lag (illustrative)
SLOW_SHARE, SLOW_DAYS = 0.03, (6.0, 14.0)  # honest bookings that settle late (illustrative)
NEVER_SHARE = 0.005  # honest bookings that never settle, e.g. reversed (illustrative)
PHANTOM_MEDIAN, PHANTOM_SIGMA, PHANTOM_LO, PHANTOM_HI = 60.0, 0.5, 20, 300  # bookings per phantom partner (illustrative)
PHANTOM_DAYS = (60.0, 180.0)  # how long a phantom partner keeps booking (illustrative)
AMOUNT_MEDIAN, AMOUNT_SIGMA = 2_000.0, 0.9  # booked amount, the same for honest and phantom partners (illustrative)

_BANK_BASE = 10_000_000_000  # settlement bank accounts live in their own id range


def _amounts(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.clip(rng.lognormal(np.log(AMOUNT_MEDIAN), AMOUNT_SIGMA, n), 50.0, 100_000.0)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    sizes = fit_sizes(rng, int(n * fraud_rate), PHANTOM_MEDIAN, PHANTOM_SIGMA, PHANTOM_LO, PHANTOM_HI)
    n_ph = sizes.size
    nf = int(sizes.sum())
    nl = n - nf
    nb = (nl + int(NEVER_SHARE * (nl // 2))) // 2  # honest bookings
    nd = nl - nb  # deposits: one per booking except the ones that never settle, so bookings + deposits = nl exactly
    never = rng.choice(nb, nb - nd, replace=False)
    settles = np.ones(nb, bool)
    settles[never] = False
    n_acc = N_PARTNERS + n_ph
    pop = make_population(rng, n_acc)
    parts = []

    # ---- honest partners: booking, then a deposit of the same amount a few days later ---------------------
    book_t = sample_times(rng, nb, max(cfg.horizon_days - 15, 1))  # leave room for the deposits
    partner = pick(rng, zipf_cdf(N_PARTNERS, PARTNER_ZIPF), nb)
    amount = _amounts(rng, nb)
    lag = np.minimum(rng.lognormal(np.log(LAG_MEDIAN_DAYS), LAG_SIGMA, nb), LAG_CAP_DAYS)
    slow = rng.random(nb) < SLOW_SHARE
    lag[slow] = rng.uniform(*SLOW_DAYS, int(slow.sum()))
    bank = _BANK_BASE + partner
    dev, ip = legit_identity(rng, pop, partner)
    parts.append(
        part(
            nb,
            "legit",
            t=book_t,
            account=partner,
            device=dev,
            ip=ip,
            cp=bank,
            cp_type=CPT["account"],
            etype=ETYPE["payment"],
            rail=RAIL["ach"],
            amount=amount,
            geo=rng.exponential(15.0, nb),
            sess=rng.lognormal(np.log(30.0), 0.5, nb),
        )  # fmt: skip
    )
    k = np.flatnonzero(settles)
    dev_d, ip_d = legit_identity(rng, pop, partner[k])
    parts.append(
        part(
            k.size,
            "legit",
            t=book_t[k] + lag[k] * DAY,
            account=partner[k],
            device=dev_d,
            ip=ip_d,
            cp=bank[k],
            cp_type=CPT["account"],
            etype=ETYPE["deposit"],
            rail=RAIL["ach"],
            amount=amount[k],
            geo=rng.exponential(15.0, k.size),
            sess=rng.lognormal(np.log(30.0), 0.5, k.size),
        )  # fmt: skip
    )

    # ---- phantom partners: honest-looking bookings, no deposit ever -----------------------------------------
    if nf:
        op = np.repeat(np.arange(n_ph), sizes)
        dur = rng.uniform(*PHANTOM_DAYS, n_ph) * DAY
        start = rng.uniform(0.03 * H, np.maximum(H - dur - DAY, 0.04 * H))
        acct = N_PARTNERS + op
        dev_f, ip_f = legit_identity(rng, pop, acct)
        parts.append(
            part(
                nf,
                "phantom_partner",
                t=start[op] + rng.random(nf) * dur[op],
                account=acct,
                device=dev_f,
                ip=ip_f,
                cp=_BANK_BASE + acct,
                cp_type=CPT["account"],
                etype=ETYPE["payment"],
                rail=RAIL["ach"],
                amount=_amounts(rng, nf),
                geo=rng.exponential(15.0, nf),
                sess=rng.lognormal(np.log(30.0), 0.5, nf),
                case=op,
                hop=0,
            )  # fmt: skip
        )
    return parts, np.zeros(n, bool)
