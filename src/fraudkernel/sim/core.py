"""Assemble a scenario's raw events into one labelled DataFrame."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import CP_TYPES, EVENT_TYPES, RAILS, TYP, TYPOLOGIES, concat
from .config import SimConfig
from .costs import loss_usd
from .labels import apply_label_process
from .realism import blend
from .scenarios import (
    agent_abuse,
    app,
    ato,
    bust_out,
    cnp,
    customer_list_padding,
    declined_refund,
    funnel,
    layering,
    ppp,
    promo,
    ramp,
    refund,
    settlement,
    unauthorized_claims,
    wire_bursts,
)

SCENARIOS = {
    "cnp_card_testing": ("Card-not-present fraud with card testing", cnp),
    "app_scam_mules": ("Instant payments, APP scams and mule chains", app),
    "ato_payout_change": ("Account takeover with a payout-method change", ato),
    "promo_abuse": ("Sign-up and promo abuse (device farms, referral rings)", promo),
    "credit_bust_out": ("Credit card bust-out (build up, raise the limit, run up, never repay)", bust_out),
    "refund_abuse": ("Refund abuse (refund-as-a-service, order-status reset loops)", refund),
}
# Episode scenarios: replays for the Missed Signals case notebooks, kept out of SCENARIOS (the six benchmark worlds, their
# guards and the benchmark stay frozen); `make` and `generate` accept these names too.
EPISODE_SCENARIOS = {
    "wire_bursts": (
        "Wire bursts to new beneficiaries (impersonated instructions, a compromised-terminal order burst)",
        wire_bursts,
    ),
    "declined_refund_cashout": ("Declined card payments credited as refunds, then cashed out at ATMs", declined_refund),
    "unauthorized_claims": (
        "Unauthorized P2P transfers, disputes, and chargebacks challenged without review",
        unauthorized_claims,
    ),
    "ramp_scam_wires": ("Fiat on-ramp scam (pig butchering) and a bank-insider bulk wire run", ramp),
    "wallet_layering": ("Cold-wallet theft split into tranches across fresh wallets", layering),
    "customer_list_padding": (
        "Customer-list padding (one batch of script-written sign-up rows among honest growth)",
        customer_list_padding,
    ),
    "ppp_fintech_lenders": ("Loan applications through a fintech lender: batches that share a disbursement bank account", ppp),
    "partner_settlement_gap": ("Partner volume booked, cash settled days later; phantom partners never settle", settlement),
    "funnel_accounts": ("Fake-ID funnel accounts and student-aid refund mules", funnel),
    "ai_agent_abuse": (
        "Automated sub-cap refund smurfing and hijacked instant payout funnels into ring-shared beneficiaries",
        agent_abuse,
    ),
}
LABEL_SOURCES = ["none", "review", "report"]


def list_scenarios(episodes: bool = False) -> dict[str, str]:
    """Scenario name -> one-line description; ``episodes=True`` also lists the episode scenarios."""
    reg = {**SCENARIOS, **EPISODE_SCENARIOS} if episodes else SCENARIOS
    return {k: v[0] for k, v in reg.items()}


def _times(start: str, seconds: np.ndarray) -> np.ndarray:
    base = np.datetime64(start, "ns")
    out = np.full(seconds.shape, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    m = ~np.isnan(seconds)
    out[m] = base + np.rint(seconds[m] * 1e9).astype("timedelta64[ns]")
    return out


def _legacy_score(rng: np.random.Generator, amount, geo, sess) -> np.ndarray:
    """A noisy hand-rule style risk score: big amount, far from home, rushed session."""
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
    return 0.5 * z(np.log1p(amount)) + 0.5 * z(np.log1p(geo)) - 0.3 * z(np.log1p(sess)) + 1.5 * rng.standard_normal(amount.size)


_ID_KEYS = ("account", "device", "ip", "cp", "ref")


def _permute_ids(d: dict[str, np.ndarray], seed: int) -> None:
    """Relabel every entity id with one seeded random bijection, in place.

    The scenario builders allocate ids block by block (legitimate accounts first, then attacker accounts,
    attacker devices from a low dense range, ...), so the raw id value alone separated fraud from legit. One joint
    mapping over the union of ids keeps every equality (a mule hop that pays an account, a referral that points at
    one) and removes the order, so no id range carries the label. ``-1`` stays "no such entity". It uses its own
    random stream, so the rest of the world is unchanged.
    """
    uniq = np.unique(np.concatenate([d[k][d[k] >= 0] for k in _ID_KEYS]))
    new = np.random.default_rng([seed, 9173]).permutation(uniq.size).astype(np.int64)
    for k in _ID_KEYS:
        a = d[k].copy()
        m = a >= 0
        a[m] = new[np.searchsorted(uniq, a[m])]
        d[k] = a


def generate(cfg: SimConfig) -> pd.DataFrame:
    registry = {**SCENARIOS, **EPISODE_SCENARIOS}
    if cfg.scenario not in registry:
        raise ValueError(f"unknown scenario {cfg.scenario!r}; choose from {sorted(registry)}")
    if cfg.n_events < 1000:
        raise ValueError("n_events must be at least 1000")
    mod = registry[cfg.scenario][1]
    rng = np.random.default_rng(cfg.seed)
    fr = mod.DEFAULT_FRAUD_RATE if cfg.fraud_rate is None else cfg.fraud_rate
    ffr = mod.DEFAULT_FRIENDLY_FRAUD_RATE if cfg.friendly_fraud_rate is None else cfg.friendly_fraud_rate
    parts, ff_eligible = mod.generate(rng, cfg, fr)
    d = concat(parts)
    blend(rng, d, cfg)
    d["t"] = np.clip(d["t"], 0.0, cfg.horizon_s - 1.0)
    order = np.argsort(d["t"], kind="stable")
    d = {k: v[order] for k, v in d.items()}
    ff_eligible = ff_eligible[order]
    n = d["t"].size
    assert n == cfg.n_events, (n, cfg.n_events)
    _permute_ids(d, cfg.seed)

    score = _legacy_score(rng, d["amount"], d["geo"].astype(float), d["sess"].astype(float))
    lab = apply_label_process(rng, d["t"], d["typ"], d["case"], d["hop"], score, ff_eligible, cfg, ffr)
    cat = lambda codes, cats: pd.Categorical.from_codes(codes, categories=cats)  # noqa: E731
    df = pd.DataFrame(
        {
            "event_id": np.arange(n, dtype=np.int64),
            "event_time": _times(cfg.start, d["t"]),
            "account_id": d["account"],
            "device_id": d["device"],
            "ip_id": d["ip"],
            "counterparty_id": d["cp"],
            "counterparty_type": cat(d["cp_type"], CP_TYPES),
            "event_type": cat(d["etype"], EVENT_TYPES),
            "rail": cat(d["rail"], RAILS),
            "amount": np.round(d["amount"], 2),
            "category": d["category"],
            "geo_km": np.round(d["geo"], 1),
            "session_sec": np.round(d["sess"], 1),
            "referrer_id": d["ref"],
            "case_id": d["case"],
            "hop": d["hop"],
            "typology": cat(d["typ"], TYPOLOGIES),
            "is_fraud": (d["typ"] != TYP["legit"]).astype(np.int8),
            "friendly_fraud": lab["friendly_fraud"],
            "legacy_score": np.round(score, 3),
            "reviewed": lab["reviewed"],
            "review_time": _times(cfg.start, lab["review_time"]),
            "observed_label": pd.array(lab["observed_label"], dtype="Int8"),
            "label_source": cat(lab["label_source"], LABEL_SOURCES),
            "label_time": _times(cfg.start, lab["label_time"]),
        }
    )
    df["loss_usd"] = loss_usd(df)
    df.attrs.update(
        scenario=cfg.scenario, seed=cfg.seed, n_events=cfg.n_events, start=cfg.start,
        horizon_days=cfg.horizon_days, label_maturity_days=cfg.label_maturity_days,
    )  # fmt: skip
    return df
