"""Episode scenario ``ai_agent_abuse``: automated sub-cap refund smurfing and hijacked instant payout funnels.

Models two agent-era payment attack patterns embedded in realistic fintech traffic:

* ``agent_refund_smurf``: compromised or prompt-injected autonomous support sessions issue rapid bursts of partial
  refunds sized just below typical automated approval caps ($35-$49) from shared automation devices/proxies.
* ``agent_payout_hijack``: compromised accounts perform a ``payout_change`` (``hop=0``) followed within minutes by
  rapid instant/wire payouts (``hop=1..2``) fanning into ring-shared external beneficiaries.

Honest look-alikes (legitimate merchant refund batches and ordinary delayed payout-method updates) overlap the signals
so no single raw column trivially separates fraud. All parameters are illustrative and framed strictly as synthetic
patterns to test detector resilience.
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
)
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.02
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
_SHARE_SMURF = 0.55
_ID_MERCHANT = 100_000
_ID_AGENT_DEST = 7_200_000
_ID_LEGIT_PAYEE = 6_200_000


def _clip_t(rng: np.random.Generator, t: np.ndarray, lo: np.ndarray, horizon: float) -> np.ndarray:
    cap = horizon - 60.0
    over = t > cap
    fixed = lo + rng.random(t.size) * np.maximum(cap - lo, 0.0)
    return np.where(over, fixed, t)


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    """Generate a deterministic synthetic event stream for ``ai_agent_abuse``."""
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    n_users = max(100, int((n - n_fraud) / 10.0))
    pop = make_population(rng, n_users, share_device_rate=0.05, super_ip_rate=0.08)
    att_dev = pop.dev_attacker_base
    parts: list[dict[str, np.ndarray]] = []
    next_case = 0

    # ---- 1. Automated sub-cap refund smurfing bursts ------------------------------------------
    n_smurf_target = int(n_fraud * _SHARE_SMURF)
    smurf_sizes = fit_sizes(rng, n_smurf_target, median=7.0, sigma=0.45, lo=4, hi=14)
    scase, spos = expand(smurf_sizes)
    ns = scase.size
    if ns:
        n_sc = smurf_sizes.size
        c_acct = rng.integers(0, n_users, n_sc)
        c_t0 = rng.uniform(0.05 * H, 0.90 * H, n_sc)
        c_dev = att_dev + (np.arange(n_sc) // 3)
        c_ip = pop.ip_proxy_base + (np.arange(n_sc) * 3 % pop.n_proxy_ip)
        c_mer = _ID_MERCHANT + rng.integers(0, 400, n_sc)

        t_smurf = _clip_t(rng, c_t0[scase] + spos * rng.uniform(25.0, 180.0, ns), c_t0[scase], H)
        amt_smurf = np.round(rng.uniform(32.0, 49.5, ns), 2)
        rail_smurf = np.where(rng.random(ns) < 0.65, RAIL["card_cnp"], RAIL["wallet"])
        parts.append(
            part(
                ns,
                "agent_refund_smurf",
                t=t_smurf,
                account=c_acct[scase],
                device=c_dev[scase],
                ip=c_ip[scase],
                cp=c_mer[scase],
                cp_type=CPT["merchant"],
                etype=ETYPE["refund"],
                rail=rail_smurf,
                amount=amt_smurf,
                geo=rng.lognormal(np.log(25.0), 1.0, ns),
                sess=rng.uniform(1.5, 18.0, ns),
                category=c_mer[scase] % 8,
                case=next_case + scase,
                hop=spos.astype(np.int32),
            )
        )
        next_case += n_sc

    # ---- 2. Hijacked payout-change -> rapid ring-shared payout funnel -------------------------
    n_hijack_target = max(0, n_fraud - ns)
    hijack_sizes = fit_sizes(rng, n_hijack_target, median=4.0, sigma=0.4, lo=3, hi=7)
    hcase, hpos = expand(hijack_sizes)
    nh = hcase.size
    if nh:
        n_hc = hijack_sizes.size
        h_acct = rng.integers(0, n_users, n_hc)
        h_t0 = rng.uniform(0.05 * H, 0.88 * H, n_hc)
        # Share devices and destinations across small clusters of 3-5 cases (mule rings).
        ring_idx = np.arange(n_hc) // 4
        h_dev = att_dev + 50_000 + ring_idx
        h_ip = pop.ip_proxy_base + ((ring_idx * 5 + rng.integers(0, 3, n_hc)) % pop.n_proxy_ip)
        h_dest = _ID_AGENT_DEST + ring_idx * 2 + rng.integers(0, 2, n_hc)

        is_change = hpos == 0
        t_h = _clip_t(
            rng,
            h_t0[hcase] + np.where(is_change, 0.0, hpos * rng.uniform(90.0, 900.0, nh)),
            h_t0[hcase],
            H,
        )
        amt_h = np.where(is_change, 0.0, np.round(rng.lognormal(np.log(650.0), 0.55, nh), 2))
        etype_h = np.where(
            is_change, ETYPE["payout_change"], np.where(rng.random(nh) < 0.7, ETYPE["transfer"], ETYPE["withdrawal"])
        )
        rail_h = np.where(is_change, RAIL["wallet"], np.where(rng.random(nh) < 0.65, RAIL["instant"], RAIL["wire"]))
        cpt_h = np.where(is_change, CPT["payout_method"], CPT["external"])
        parts.append(
            part(
                nh,
                "agent_payout_hijack",
                t=t_h,
                account=h_acct[hcase],
                device=h_dev[hcase],
                ip=h_ip[hcase],
                cp=h_dest[hcase],
                cp_type=cpt_h,
                etype=etype_h,
                rail=rail_h,
                amount=amt_h,
                geo=rng.lognormal(np.log(120.0), 1.1, nh),
                sess=rng.uniform(4.0, 45.0, nh),
                case=next_case + hcase,
                hop=hpos.astype(np.int32),
            )
        )
        next_case += n_hc

    # ---- 3. Legitimate traffic with realistic look-alikes -------------------------------------
    n_legit = n - sum(p["t"].size for p in parts)
    if n_legit <= 0:
        raise ValueError("n_events too small for ai_agent_abuse at this fraud_rate")

    acct = np.minimum(pick(rng, pop.activity_cdf, n_legit), n_users - 1)
    t_legit = sample_times(rng, n_legit, cfg.horizon_days)
    dev, ip = legit_identity(rng, pop, acct)
    geo = rng.exponential(18.0, n_legit)
    sess = rng.lognormal(np.log(75.0), 0.7, n_legit)

    # Mix of purchases (62%), honest refunds including sub-$50 returns (14%), transfers (16%), payouts/changes (8%).
    kind = rng.choice(4, size=n_legit, p=[0.62, 0.14, 0.16, 0.08])
    mer_cdf = zipf_cdf(1500, 1.05)

    for code in range(4):
        sel = np.flatnonzero(kind == code)
        k = sel.size
        if k == 0:
            continue
        common = dict(t=t_legit[sel], account=acct[sel], device=dev[sel], ip=ip[sel], geo=geo[sel], sess=sess[sel])
        if code == 0:
            mer = _ID_MERCHANT + pick(rng, mer_cdf, k)
            parts.append(
                part(
                    k,
                    "legit",
                    cp=mer,
                    cp_type=CPT["merchant"],
                    etype=ETYPE["purchase"],
                    rail=RAIL["card_cnp"],
                    amount=np.maximum(1.0, np.round(rng.lognormal(np.log(48.0), 0.9, k), 2)),
                    category=mer % 8,
                    **common,
                )
            )
        elif code == 1:
            mer = _ID_MERCHANT + pick(rng, mer_cdf, k)
            # Honest small & medium refunds overlap the $32-$49 range.
            parts.append(
                part(
                    k,
                    "legit",
                    cp=mer,
                    cp_type=CPT["merchant"],
                    etype=ETYPE["refund"],
                    rail=np.where(rng.random(k) < 0.7, RAIL["card_cnp"], RAIL["wallet"]),
                    amount=np.maximum(1.0, np.round(rng.lognormal(np.log(42.0), 0.75, k), 2)),
                    category=mer % 8,
                    **common,
                )
            )
        elif code == 2:
            parts.append(
                part(
                    k,
                    "legit",
                    cp=_ID_LEGIT_PAYEE + rng.integers(0, 4000, k),
                    cp_type=CPT["external"],
                    etype=ETYPE["transfer"],
                    rail=np.where(rng.random(k) < 0.5, RAIL["instant"], RAIL["ach"]),
                    amount=np.maximum(1.0, np.round(rng.lognormal(np.log(220.0), 0.95, k), 2)),
                    **common,
                )
            )
        else:
            is_pc = rng.random(k) < 0.25
            parts.append(
                part(
                    k,
                    "legit",
                    cp=_ID_LEGIT_PAYEE + rng.integers(0, 4000, k),
                    cp_type=np.where(is_pc, CPT["payout_method"], CPT["external"]),
                    etype=np.where(is_pc, ETYPE["payout_change"], ETYPE["withdrawal"]),
                    rail=np.where(is_pc, RAIL["wallet"], np.where(rng.random(k) < 0.3, RAIL["wire"], RAIL["ach"])),
                    amount=np.where(is_pc, 0.0, np.maximum(1.0, np.round(rng.lognormal(np.log(320.0), 0.85, k), 2))),
                    **common,
                )
            )

    return parts, np.zeros(n, dtype=bool)
