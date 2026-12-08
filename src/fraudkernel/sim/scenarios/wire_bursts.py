"""Wire bursts to new beneficiaries: an impersonated-instruction transfer series and a compromised-terminal order burst.

Two typologies on one honest background of payment accounts. Every default is labelled "illustrative" (docs/design.md,
section 3.8); public facts about the two incidents are context for the shape only, never a source of the numbers here.

* ``impersonated_transfer`` (episode 005): a business account's authorised user, taken in by a fake instruction,
  sends a series of large wires to a handful of beneficiaries over about a week. The beneficiaries are new to the sender
  in this simulation (an assumption: the public record does not say whether the real payees were new). The payments carry
  valid credentials from the owner's own device, so no login or device signal helps.
* ``wire_order_burst`` (episode 006): a wire hub account that normally sends about one or two orders per working day
  sends dozens within about four hours, late on a Thursday, to one-off beneficiaries. The orders come from the hub's own
  terminal and are well formed. The reject-and-resend step of the real case is not modelled: each order appears once.

The honest background contains the traffic that makes these patterns hard: business accounts with a monthly batch-payment
day (a burst to repeat payees), hub accounts with steady order flow and a monthly batch day, and a share of honest wires
that are large and go to a first-time supplier. Fraud amounts, device, IP and session facts are blended with honest ones
by the shared overlap step like every other scenario, so amount alone does not give the burst away.
"""

from __future__ import annotations

import numpy as np

from ..common import CPT, ETYPE, RAIL, expand, fit_sizes, legit_identity, make_population, part, pick, sample_times
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.004  # share of events that are fraud (illustrative)
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0  # the payer authorises the payment; no later dispute is modelled
SHARE_005 = 0.45  # share of fraud events that belong to the impersonated-transfer typology (illustrative)
PAYMENTS_005 = (10, 20)  # payments per case, inclusive range (illustrative; the public record says 15 once)
BENEFICIARIES_005 = (3, 6)  # distinct beneficiaries per case, inclusive range (illustrative)
SPAN_005_DAYS = 7.0  # days the series runs (illustrative)
AMOUNT_005_MEDIAN = 12_000.0  # median payment in the series (illustrative)
ORDERS_006 = (30, 40)  # orders per burst, inclusive range (illustrative)
BURST_006_HOURS = 4.0  # hours the burst lasts (illustrative)
AMOUNT_006_MEDIAN = 60_000.0  # median burst order, about three times a hub's usual order (illustrative)
HUB_SHARE = 0.08  # share of honest events that are hub orders (illustrative)
HUB_ORDERS_PER_WORKDAY = 1.5  # a hub's usual flow, "fewer than two per working day" in shape (illustrative)
HUB_AMOUNT_MEDIAN = 20_000.0  # a hub's usual order (illustrative)
HUB_CORRESPONDENTS = 12  # repeat counterparties per hub (illustrative)
BIZ_SHARE = 0.06  # share of honest events that are business batch-payment events (illustrative)
BATCH_SIZE = (6, 12)  # payments in a batch day, inclusive range (illustrative)
BATCH_AMOUNT_MEDIAN = 4_000.0  # (illustrative)
FIRST_TIME_SUPPLIER_RATE = 0.04  # honest wires that are large and to a first-time payee (illustrative)
FIRST_TIME_SUPPLIER_MEDIAN = 8_000.0  # (illustrative)

_DAY = 86_400.0
_BEN_BASE, _HUB_CP_BASE, _BIZ_CP_BASE = 50_000_000, 30_000_000, 40_000_000  # id offsets that cannot collide


def _workday_times(rng: np.random.Generator, n: int, horizon_days: int) -> np.ndarray:
    """Seconds from the start on weekdays (the world starts on a Wednesday), 09:00 to 17:00 (illustrative)."""
    days = np.arange(horizon_days)
    days = days[~np.isin(days % 7, (3, 4))]
    return rng.choice(days, n) * _DAY + (9.0 + 8.0 * rng.random(n)) * 3600.0


def _first_thursday_afternoon(rng: np.random.Generator, n: int, horizon_days: int) -> np.ndarray:
    days = np.arange(horizon_days)
    days = days[(days % 7 == 1) & (days > 7) & (days < horizon_days - 3)]
    return rng.choice(days, n) * _DAY + (14.0 + 4.0 * rng.random(n)) * 3600.0


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H, hd = cfg.n_events, cfg.horizon_s, cfg.horizon_days
    n_cust = max(200, n // 15)
    work_days = hd * 5 / 7
    n_target = int(n * fraud_rate)
    n_hub_ev = int(HUB_SHARE * (n - n_target))
    n_hub = max(6, int(n_hub_ev / (HUB_ORDERS_PER_WORKDAY * work_days)))
    n_biz = max(10, int(0.06 * n_cust))
    n_acc = n_cust + n_hub + n_biz
    hub0, biz0 = n_cust, n_cust + n_hub
    pop = make_population(rng, n_acc)

    parts = []
    # ---- 005: impersonated-instruction transfers from a business account ------------------------------
    n_a = max(2, int(SHARE_005 * n_target) // 15)
    pay = rng.integers(PAYMENTS_005[0], PAYMENTS_005[1] + 1, n_a)
    n_ben = np.minimum(rng.integers(BENEFICIARIES_005[0], BENEFICIARIES_005[1] + 1, n_a), pay)
    victim = biz0 + rng.integers(0, n_biz, n_a)
    t0 = rng.uniform(0.05 * H, 0.95 * H - 9 * _DAY, n_a)
    ca, pos = expand(pay)
    m = ca.size
    t = t0[ca] + rng.random(m) * SPAN_005_DAYS * _DAY
    ben_slot = np.where(pos < n_ben[ca], pos, rng.integers(0, 1 << 30, m) % n_ben[ca])  # every beneficiary is used
    ben_off = np.cumsum(n_ben) - n_ben
    acct = victim[ca]
    dev, ip = legit_identity(rng, pop, acct)
    parts.append(
        part(
            m,
            "impersonated_transfer",
            t=t,
            account=acct,
            device=dev,
            ip=ip,
            cp=_BEN_BASE + ben_off[ca] + ben_slot,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wire"],
            amount=np.maximum(500.0, rng.lognormal(np.log(AMOUNT_005_MEDIAN), 0.5, m)),
            geo=rng.exponential(15.0, m),
            sess=rng.lognormal(np.log(600.0), 0.5, m),
            case=ca,
            hop=0,
        )  # fmt: skip
    )
    # ---- 006: an order burst from a hub terminal -------------------------------------------------------
    n_b = max(2, int((1 - SHARE_005) * n_target) // 35)
    orders = rng.integers(ORDERS_006[0], ORDERS_006[1] + 1, n_b)
    hubv = hub0 + rng.integers(0, n_hub, n_b)
    tb = _first_thursday_afternoon(rng, n_b, hd)
    cb, _ = expand(orders)
    mb = cb.size
    ben_b = _BEN_BASE + 10_000_000 + np.arange(mb)  # each order goes to its own one-off beneficiary
    dev, ip = legit_identity(rng, pop, hubv[cb])
    parts.append(
        part(
            mb,
            "wire_order_burst",
            t=tb[cb] + rng.random(mb) * BURST_006_HOURS * 3600.0,
            account=hubv[cb],
            device=dev,
            ip=ip,
            cp=ben_b,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wire"],
            amount=np.maximum(500.0, rng.lognormal(np.log(AMOUNT_006_MEDIAN), 0.5, mb)),
            geo=rng.exponential(15.0, mb),
            sess=rng.lognormal(np.log(60.0), 0.5, mb),
            case=n_a + cb,
            hop=0,
        )  # fmt: skip
    )

    # ---- honest background -------------------------------------------------------------------------------
    nl = n - sum(p["t"].size for p in parts)
    # hub accounts: steady order flow to a few repeat correspondents, plus one batch day a month
    hub_acct = hub0 + rng.integers(0, n_hub, n_hub_ev)
    slot = np.minimum(np.floor(rng.exponential(3.0, n_hub_ev)).astype(np.int64), HUB_CORRESPONDENTS - 1)
    dev, ip = legit_identity(rng, pop, hub_acct)
    parts.append(
        part(
            n_hub_ev,
            "legit",
            t=_workday_times(rng, n_hub_ev, hd),
            account=hub_acct,
            device=dev,
            ip=ip,
            cp=_HUB_CP_BASE + (hub_acct - hub0) * HUB_CORRESPONDENTS + slot,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=RAIL["wire"],
            amount=np.maximum(500.0, rng.lognormal(np.log(HUB_AMOUNT_MEDIAN), 0.7, n_hub_ev)),
            geo=rng.exponential(15.0, n_hub_ev),
            sess=rng.lognormal(np.log(60.0), 0.5, n_hub_ev),
        )  # fmt: skip
    )
    for lo, cnt, base, per, med, rail, sess_med in (
        (hub0, n_hub, _HUB_CP_BASE, HUB_CORRESPONDENTS, HUB_AMOUNT_MEDIAN, RAIL["wire"], 60.0),
        (biz0, n_biz, _BIZ_CP_BASE, 10, BATCH_AMOUNT_MEDIAN, RAIL["ach"], 240.0),
    ):
        total = int(BIZ_SHARE * nl) if lo == biz0 else int(0.01 * nl)  # batch events per group (illustrative)
        sizes = fit_sizes(rng, total, 9.0, 0.25, BATCH_SIZE[0], BATCH_SIZE[1])
        if sizes.size == 0:
            continue
        bc, _ = expand(sizes)
        owner = lo + rng.integers(0, cnt, sizes.size)
        day = rng.integers(0, hd - 1, sizes.size)
        k = bc.size
        acct = owner[bc]
        dev, ip = legit_identity(rng, pop, acct)
        parts.append(
            part(
                k,
                "legit",
                t=day[bc] * _DAY + (9.0 + rng.random(k) * 3.0) * 3600.0,
                account=acct,
                device=dev,
                ip=ip,
                cp=base + (acct - lo) * per + rng.integers(0, per, k),
                cp_type=CPT["account"],
                etype=ETYPE["transfer"],
                rail=rail,
                amount=np.maximum(50.0, rng.lognormal(np.log(med / (4.0 if lo == hub0 else 1.0)), 0.5, k)),
                geo=rng.exponential(15.0, k),
                sess=rng.lognormal(np.log(sess_med), 0.5, k),
            )  # fmt: skip
        )
    # ordinary honest transfers: repeat payees, one-off payees, and large first-time supplier wires
    nr = n - sum(p["t"].size for p in parts)
    acct = pick(rng, pop.activity_cdf, nr)
    dev, ip = legit_identity(rng, pop, acct)
    j = np.floor(rng.exponential(1.5, nr)).astype(np.int64)
    payee = (acct * 2654435761 + j * 40503) % n_acc
    tail = rng.random(nr) < cfg.legit_new_payee_rate
    payee = np.where(tail, rng.integers(0, n_acc * 6, nr), payee)
    rail = rng.choice([RAIL["instant"], RAIL["ach"], RAIL["wire"]], nr, p=[0.55, 0.35, 0.10])
    amount = np.where(rng.random(nr) < 0.05, rng.lognormal(np.log(1500.0), 0.7, nr), rng.lognormal(np.log(70.0), 1.2, nr))
    supplier = rng.random(nr) < FIRST_TIME_SUPPLIER_RATE
    payee = np.where(supplier, n_acc * 6 + rng.integers(0, n_acc * 6, nr), payee)
    rail = np.where(supplier, RAIL["wire"], rail)
    amount = np.where(supplier, rng.lognormal(np.log(FIRST_TIME_SUPPLIER_MEDIAN), 0.8, nr), amount)
    parts.append(
        part(
            nr,
            "legit",
            t=sample_times(rng, nr, hd),
            account=acct,
            device=dev,
            ip=ip,
            cp=payee,
            cp_type=CPT["account"],
            etype=ETYPE["transfer"],
            rail=rail,
            amount=np.maximum(1.0, amount),
            geo=rng.exponential(15.0, nr),
            sess=rng.lognormal(np.log(150.0), 0.6, nr),
        )  # fmt: skip
    )
    return parts, np.zeros(n, bool)
