"""Customer-list padding: a registry of sign-ups where one 3-day batch of rows was written by a script, not by customers.

Episode 003 (the founder who told an acquirer there were 4.25 million users). What the public record supports:

* the list handed to the validator was produced in about three days, so the fabricated rows share one narrow batch window.

What this scenario assumes beyond the record (INFERENCE, illustrative simulator choices, not public-record facts):

* the batch is flat across the clock and does not follow organic growth;
* the fabricated rows carry no session, no device and no IP (nobody opened a browser). Nothing in the record describes
  device, network or session data for these rows. This is the simulator's own choice, and it makes the fabricated rows
  separable on those columns by construction: honest rows never have a missing IP and never a zero session, so each of
  those columns alone is a near-perfect flag for the rows that kept it. A result that leans on them says how this world was
  built, not what a real table shows; the burst of sign-ups is the signal that does not depend on that choice.

What the scenario does not model: shared devices or IPs among the fabricated rows (each fabricated row is a lone account
with one event), and anything about the email, phone or one-time-code fields, which are not columns of this table.

Honest traffic: 'signup' rows that grow over time with a daily and weekly rhythm, plus 'login' events from the accounts that
stay active. A share of honest sign-ups never logs in again (dormancy), so "no later login" alone cannot separate the rows.

* padded_signup: one 'signup' event per fabricated account, session 0 s (assumed, see above), no device and no IP before
  the simulator's usual blending (see sim/realism.py: some operators' rows borrow honest sessions and devices), spread
  evenly over a 72-hour window.

All defaults below are illustrative, not measured. The padded share is far smaller than in the real case (the claim was about
fourteen times the real user count); a smaller share makes the pattern harder, not easier. Labels arrive 6 to 12 months late
(sim/config.py, typology padded_signup), because the real case was found about nine months after the deal closed.
"""

from __future__ import annotations

import numpy as np

from ..common import ETYPE, RAIL, legit_identity, make_population, part, sample_times
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.01  # padded rows as a share of all events (illustrative)
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
DORMANT_RATE = 0.35  # honest sign-ups that never log in again (illustrative)
MEAN_LOGINS = 4.0  # logins per active honest account (illustrative)
BATCH_START = 0.80  # batch begins this far into the horizon (illustrative)
BATCH_HOURS = 72.0  # "about three days" in the record
HONEST_NO_DEVICE = 0.02  # honest sign-ups without a device id (imports, old app builds; illustrative)
GROWTH = 0.75  # sign-up time ~ u**GROWTH: more sign-ups later, i.e. organic growth (illustrative)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_pad = int(n * fraud_rate)
    n_legit = n - n_pad
    n_acc = max(200, int(n_legit / (1.0 + (1.0 - DORMANT_RATE) * MEAN_LOGINS)))
    pop = make_population(rng, n_acc)
    n_login = n_legit - n_acc
    if n_login < 0:
        raise ValueError("n_events too small for this scenario")

    # ---- honest sign-ups: growth, a clock rhythm, never inside the last two days -----------------
    day = np.sort(rng.random(n_acc) ** GROWTH) * (cfg.horizon_days - 1)
    base = sample_times(rng, n_acc, cfg.horizon_days)  # diurnal and weekly shape
    s_t = np.clip(np.floor(day) * 86_400.0 + (base % 86_400.0), 0.0, H - 2 * 86_400.0)
    s_t = rng.permutation(s_t)
    dev, ip = legit_identity(rng, pop, np.arange(n_acc))
    dev = np.where(rng.random(n_acc) < HONEST_NO_DEVICE, -1, dev)
    parts = [
        part(
            n_acc,
            "legit",
            t=s_t,
            account=np.arange(n_acc),
            device=dev,
            ip=ip,
            etype=ETYPE["signup"],
            rail=RAIL["wallet"],
            sess=rng.lognormal(np.log(90.0), 0.6, n_acc),
        )  # fmt: skip
    ]

    # ---- honest logins: only the active accounts, after sign-up -------------------------------
    active = np.flatnonzero(rng.random(n_acc) >= DORMANT_RATE)
    w = rng.lognormal(0.0, 1.0, active.size)
    extra = np.minimum(np.searchsorted(np.cumsum(w / w.sum()), rng.random(n_login - active.size)), active.size - 1)
    who = np.concatenate([active, active[extra]])  # every active account logs in at least once
    lt = s_t[who] + rng.exponential(25 * 86_400.0, n_login)
    late = lt > H - 1.0
    lt[late] = s_t[who][late] + rng.random(int(late.sum())) * (H - 1.0 - s_t[who][late])
    ldev, lip = legit_identity(rng, pop, who)
    parts.append(
        part(
            n_login,
            "legit",
            t=lt,
            account=who,
            device=ldev,
            ip=lip,
            etype=ETYPE["login"],
            rail=RAIL["wallet"],
            sess=rng.lognormal(np.log(60.0), 0.6, n_login),
        )  # fmt: skip
    )

    # ---- the padded batch: lone accounts, flat over 72 hours, no session behind them ---------
    t0 = BATCH_START * H
    parts.append(
        part(
            n_pad,
            "padded_signup",
            t=t0 + rng.random(n_pad) * BATCH_HOURS * 3600.0,
            account=n_acc + np.arange(n_pad),
            device=-1,
            ip=-1,
            etype=ETYPE["signup"],
            rail=RAIL["wallet"],
            sess=0.0,
        )  # fmt: skip
    )
    return parts, np.zeros(n, bool)
