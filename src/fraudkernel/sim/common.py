"""Shared building blocks: vocabularies, time sampling, entity populations, event parts.

Everything here is vectorized numpy driven by one ``numpy.random.Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RAILS = ["card_cnp", "instant", "ach", "wire", "wallet"]
EVENT_TYPES = [
    "purchase", "transfer", "login", "login_failed", "payout_change", "withdrawal",
    "deposit", "signup", "promo_redeem", "referral_bonus", "cashout",
    "payment", "limit_increase", "refund", "driver_payout",
    "auth", "dispute", "chargeback", "reversal",
]  # fmt: skip
CP_TYPES = ["none", "merchant", "account", "external", "payout_method", "promo"]
TYPOLOGIES = [
    "legit", "card_testing", "card_cashout", "stolen_card", "app_scam_payment",
    "mule_hop", "credential_stuffing", "ato_takeover", "promo_farm", "referral_ring",
    "bust_out", "refund_service", "order_reset", "impersonated_transfer", "wire_order_burst",
    "declined_refund", "unauthorized_claim", "ramp_scam", "insider_wires", "heist_outflow", "layering_hop",
    "padded_signup",
    "ppp_application", "phantom_partner",
    "fake_id_account", "ghost_refund",
    "agent_refund_smurf", "agent_payout_hijack",
]  # fmt: skip

RAIL = {k: i for i, k in enumerate(RAILS)}
ETYPE = {k: i for i, k in enumerate(EVENT_TYPES)}
CPT = {k: i for i, k in enumerate(CP_TYPES)}
TYP = {k: i for i, k in enumerate(TYPOLOGIES)}

DAY = 86_400.0

# Illustrative diurnal and weekly shape (not measured). Peaks in the evening, trough at night.
_HOURLY = np.array(
    [1.0, 0.7, 0.5, 0.4, 0.4, 0.6, 1.0, 1.6, 2.2, 2.6, 2.8, 3.0,
     3.1, 3.0, 2.9, 3.0, 3.2, 3.5, 3.8, 3.9, 3.6, 3.0, 2.2, 1.5]
)  # fmt: skip
_HOURLY = _HOURLY / _HOURLY.sum()
_WEEKLY = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 1.25, 1.15])


def sample_times(rng: np.random.Generator, n: int, horizon_days: int) -> np.ndarray:
    """Event times in seconds from the start: weekly and diurnal seasonality."""
    w = np.resize(_WEEKLY, horizon_days)
    w = w / w.sum()
    day = rng.choice(horizon_days, size=n, p=w)
    hour = rng.choice(24, size=n, p=_HOURLY)
    return (day * 24 + hour) * 3600.0 + rng.random(n) * 3600.0


def expand(sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For case sizes [2,3] return (case index, position in case) = ([0,0,1,1,1], [0,1,0,1,2])."""
    sizes = np.asarray(sizes, dtype=np.int64)
    case = np.repeat(np.arange(sizes.size), sizes)
    starts = np.cumsum(sizes) - sizes
    pos = np.arange(case.size) - np.repeat(starts, sizes)
    return case, pos


def fit_sizes(rng: np.random.Generator, total: int, median: float, sigma: float, lo: int, hi: int) -> np.ndarray:
    """Heavy-tailed case sizes whose sum is at most ``total`` (last case may be trimmed)."""
    if total < lo:
        return np.zeros(0, dtype=np.int64)
    m = int(total / max(median, 1.0) * 2) + 2
    s = np.clip(np.rint(rng.lognormal(np.log(median), sigma, m)), lo, hi).astype(np.int64)
    c = np.cumsum(s)
    s = s[c <= total]
    rest = total - (int(s.sum()) if s.size else 0)
    if rest >= lo:
        s = np.append(s, rest)
    return s


def zipf_cdf(n: int, a: float = 1.1) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** a
    return np.cumsum(w / w.sum())


def pick(rng: np.random.Generator, cdf: np.ndarray, size: int) -> np.ndarray:
    return np.minimum(np.searchsorted(cdf, rng.random(size)), cdf.size - 1).astype(np.int64)


@dataclass
class Population:
    """Legitimate identities: accounts with home devices and IPs, plus shared super-nodes.

    Id layout: devices ``[0, n)`` primary, ``[n, 2n)`` secondary, then the shared-device pool;
    attackers get ids from ``dev_attacker_base``. IPs: residential, then carrier/office NAT
    super-nodes, then proxies used by attackers (also Zipf-popular, so also super-nodes).
    """

    n_accounts: int
    home_dev: np.ndarray
    alt_dev: np.ndarray
    home_ip: np.ndarray
    n_res_ip: int
    n_super_ip: int
    n_proxy_ip: int
    dev_attacker_base: int
    activity_cdf: np.ndarray
    proxy_cdf: np.ndarray

    @property
    def ip_super_base(self) -> int:
        return self.n_res_ip

    @property
    def ip_proxy_base(self) -> int:
        return self.n_res_ip + self.n_super_ip

    @property
    def n_ips(self) -> int:
        return self.n_res_ip + self.n_super_ip + self.n_proxy_ip


def make_population(
    rng: np.random.Generator,
    n_accounts: int,
    share_device_rate: float = 0.04,
    super_ip_rate: float = 0.06,
    n_proxy_ip: int | None = None,
    activity_sigma: float = 1.0,
) -> Population:
    n = n_accounts
    home_dev = np.arange(n, dtype=np.int64)
    # households and kiosks: a few accounts reuse another account's device
    sh = rng.random(n) < share_device_rate
    home_dev[sh] = home_dev[rng.integers(0, n, sh.sum())]
    # a small pool of public/shared devices with a Zipf tail (device super-nodes)
    n_pool = max(5, n // 400)
    pool = rng.random(n) < 0.004
    home_dev[pool] = 2 * n + pick(rng, zipf_cdf(n_pool, 1.0), int(pool.sum()))
    alt_dev = n + np.arange(n, dtype=np.int64)
    n_res = max(10, int(n * 0.7))
    n_super = max(5, n // 200)
    home_ip = rng.integers(0, n_res, n).astype(np.int64)
    sup = rng.random(n) < super_ip_rate
    home_ip[sup] = n_res + pick(rng, zipf_cdf(n_super, 1.0), int(sup.sum()))
    n_prox = n_proxy_ip or max(20, n // 100)
    w = rng.lognormal(0.0, activity_sigma, n)
    return Population(
        n, home_dev, alt_dev, home_ip, n_res, n_super, n_prox, 2 * n + n_pool,
        np.cumsum(w / w.sum()), zipf_cdf(n_prox, 1.05),
    )  # fmt: skip


def legit_identity(rng: np.random.Generator, pop: Population, acct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Device and IP used on a legitimate event of ``acct``: usually home, sometimes roaming."""
    n = acct.size
    dev = np.where(rng.random(n) < 0.2, pop.alt_dev[acct], pop.home_dev[acct])
    roam = rng.random(n) < 0.12
    ip = np.where(roam, rng.integers(0, pop.n_res_ip, n), pop.home_ip[acct])
    return dev, ip


def part(n: int, typology: str, **kw) -> dict[str, np.ndarray]:
    """One block of events with defaults filled in. Keys are the internal column names."""
    out = {
        "t": np.zeros(n), "account": np.zeros(n, np.int64), "device": np.zeros(n, np.int64),
        "ip": np.zeros(n, np.int64), "cp": np.full(n, -1, np.int64),
        "cp_type": np.zeros(n, np.int8), "etype": np.zeros(n, np.int8),
        "rail": np.zeros(n, np.int8), "amount": np.zeros(n), "geo": np.zeros(n, np.float32),
        "sess": np.zeros(n, np.float32), "category": np.full(n, -1, np.int8),
        "ref": np.full(n, -1, np.int64), "case": np.full(n, -1, np.int64),
        "hop": np.zeros(n, np.int32), "typ": np.full(n, TYP[typology], np.int8),
    }  # fmt: skip
    for k, v in kw.items():
        if k not in out:
            raise KeyError(k)
        arr = np.asarray(v)
        if arr.ndim == 0:
            arr = np.full(n, arr)
        if arr.shape[0] != n:
            raise ValueError(f"{k}: length {arr.shape[0]} != {n}")
        out[k] = arr.astype(out[k].dtype, copy=False)
    return out


def concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
