"""Overlap between legitimate and fraudulent traffic.

Scenario generators draw each typology on its own. Real traffic is messier: honest customers
travel, use a VPN, tap through a checkout in seconds, share a household device or a carrier
NAT address; and a good share of fraud is run through residential proxies and anti-detect
browsers so single signals look normal. This module blends the two populations *after* the
scenarios have drawn them. All rates are illustrative (docs/design.md, section 3.6). History: the blend was added after a first
score table, and the app_scam_mules parameters were changed after notebook 01 showed that
scenario perfectly separable; both made the data harder. Defaults are frozen for v0.1.
"""

from __future__ import annotations

import numpy as np

from .common import TYP, pick, zipf_cdf
from .config import SimConfig

_BIG = 10**9  # id offsets that cannot collide with scenario-assigned ids
_SHARED_DEV, _FRESH_DEV, _NAT_IP = 2 * _BIG, 3 * _BIG, 4 * _BIG
# fraud whose amount is already designed to look odd (tiny test charges, fixed bonuses) keeps it
_KEEP_AMOUNT = [TYP[k] for k in ("card_testing", "promo_farm", "referral_ring", "credential_stuffing",
                                 "bust_out", "refund_service", "order_reset", "declined_refund", "unauthorized_claim",
                                 "ramp_scam", "insider_wires", "heist_outflow", "layering_hop",
                                 "ppp_application", "phantom_partner", "fake_id_account", "ghost_refund")]  # fmt: skip
# (the last three: the economics of the scheme is the amount, and a refund must equal its purchase)


def blend(rng: np.random.Generator, d: dict[str, np.ndarray], cfg: SimConfig) -> None:
    """Mutate the concatenated event columns ``d`` in place."""
    legit = d["typ"] == TYP["legit"]
    li = np.flatnonzero(legit)
    fi = np.flatnonzero(~legit)
    n_l, n_f = li.size, fi.size
    if n_l == 0:
        return

    # ---- honest traffic that looks suspicious ----------------------------------------
    trav = li[rng.random(n_l) < cfg.legit_travel_rate]  # travellers, VPN users, roaming
    d["geo"][trav] = rng.lognormal(np.log(900.0), 1.0, trav.size)
    quick = li[rng.random(n_l) < cfg.legit_quick_session_rate]  # autofill, one-tap checkout
    d["sess"][quick] = rng.uniform(3.0, 25.0, quick.size)
    n_hh = max(5, n_l // 40)  # household, family and kiosk devices, Zipf-popular
    hh = li[rng.random(n_l) < cfg.legit_shared_device_rate]
    d["device"][hh] = _SHARED_DEV + pick(rng, zipf_cdf(n_hh, 0.8), hh.size)
    n_nat = max(5, n_l // 150)  # carrier-grade NAT and public wifi, Zipf-popular
    nat = li[rng.random(n_l) < cfg.legit_nat_ip_rate]
    d["ip"][nat] = _NAT_IP + pick(rng, zipf_cdf(n_nat, 0.9), nat.size)

    # ---- fraud that looks normal -------------------------------------------------------
    if n_f == 0:
        return
    # Skill is a property of the operator (the case), not of the single event: a careful
    # operator blends every signal at once, a sloppy one blends few.
    case = d["case"][fi]
    coin = rng.random(int(case.max(initial=-1)) + 1 + n_f)
    key = np.where(case >= 0, case, int(case.max(initial=-1)) + 1 + np.arange(n_f))
    skilled = coin[key] < cfg.fraud_skilled_rate
    p = np.where(skilled, cfg.fraud_blend_skilled, cfg.fraud_blend_sloppy)

    def borrow(col: str, rows: np.ndarray) -> None:
        d[col][rows] = d[col][li[rng.integers(0, n_l, rows.size)]]

    for col in ("geo", "sess"):  # residential proxies, matching timezone, patient operators
        borrow(col, fi[rng.random(n_f) < p])
    stealth = fi[rng.random(n_f) < p]  # anti-detect browser on a residential proxy
    d["device"][stealth] = _FRESH_DEV + stealth
    borrow("ip", stealth)
    amt = fi[(rng.random(n_f) < p) & ~np.isin(d["typ"][fi], _KEEP_AMOUNT)]
    borrow("amount", amt)  # scam victims and thieves who stay under the radar
