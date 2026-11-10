"""Simulation configuration. Every default is labelled "illustrative" unless a source is given.

See ``docs/design.md`` for the rationale behind each default.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any


@dataclass(frozen=True)
class LabelSpec:
    """How a fraud typology becomes a label. All values illustrative (docs/design.md, section 4)."""

    report_prob: float  # share of fraud that is ever reported / charged back
    median_days: float  # median delay from event (or case start) to the report
    sigma: float  # lognormal shape of the delay
    min_days: float
    max_days: float
    by_case: bool = False  # True: one report for the whole case (victim reports once)
    trace_lag_hours: float = 0.0  # extra per-hop lag for events found by tracing funds
    anchor_end: bool = False  # by_case only: delay counts from the case's LAST event, not its first


# Illustrative. Card networks give cardholders a dispute window of the order of months,
# so card chargebacks are modelled as arriving weeks after the event and capped at 120 days.
DEFAULT_LABEL_SPECS: dict[str, LabelSpec] = {
    "card_testing": LabelSpec(0.30, 25.0, 0.7, 2.0, 120.0),
    "card_cashout": LabelSpec(0.85, 25.0, 0.7, 2.0, 120.0),
    "stolen_card": LabelSpec(0.85, 25.0, 0.7, 2.0, 120.0),
    "app_scam_payment": LabelSpec(0.90, 2.0, 1.0, 0.04, 60.0, by_case=True),
    "mule_hop": LabelSpec(0.90, 2.0, 1.0, 0.04, 60.0, by_case=True, trace_lag_hours=6.0),
    "credential_stuffing": LabelSpec(0.03, 5.0, 1.0, 0.5, 60.0, by_case=True),
    "ato_takeover": LabelSpec(0.90, 3.0, 0.9, 0.1, 60.0, by_case=True),
    "promo_farm": LabelSpec(0.60, 14.0, 0.8, 3.0, 90.0, by_case=True),
    "referral_ring": LabelSpec(0.50, 21.0, 0.8, 3.0, 90.0, by_case=True),
    # Credit bust-out: the issuer sees non-payment, then a charge-off. U.S. cards are commonly charged off
    # after about 180 days past due, so the whole identity is labelled months after its last run-up charge
    # (illustrative; see sim/scenarios/bust_out.py).
    "bust_out": LabelSpec(0.85, 90.0, 0.4, 30.0, 270.0, by_case=True, anchor_end=True),
    # Refund abuse: found by a retailer review or an undercover test buy, weeks after the refund (illustrative).
    "refund_service": LabelSpec(0.70, 45.0, 0.8, 10.0, 150.0, by_case=True, anchor_end=True),
    "order_reset": LabelSpec(0.90, 20.0, 0.8, 3.0, 90.0, by_case=True),
}
# Friendly fraud: a real customer disputes a purchase they made. Same timing shape as chargebacks.
FRIENDLY_FRAUD_SPEC = LabelSpec(1.0, 30.0, 0.7, 5.0, 120.0)


@dataclass(frozen=True)
class SimConfig:
    scenario: str
    seed: int = 0
    n_events: int = 100_000
    horizon_days: int = 180
    start: str = "2025-01-01"
    fraud_rate: float | None = None  # share of events that are fraud; None = scenario default
    friendly_fraud_rate: float | None = None  # share of eligible legit events later disputed
    review_rate: float = 0.01  # legacy alert queue: top share of events by legacy score is reviewed
    audit_rate: float = 0.0025  # random audit sample, reviewed regardless of score
    review_delay_median_hours: float = 6.0
    label_maturity_days: float = 90.0
    # Legit/fraud overlap (illustrative, docs/design.md section 3.6): see sim/realism.py
    legit_travel_rate: float = 0.10  # honest events with a far-away geo (travel, VPN, roaming)
    legit_quick_session_rate: float = 0.25  # honest events with a seconds-long session (autofill)
    legit_shared_device_rate: float = 0.12  # honest events on a household or kiosk device
    legit_nat_ip_rate: float = 0.20  # honest events behind carrier NAT or public wifi
    fraud_skilled_rate: float = 0.40  # share of fraud operators (cases) that blend in on purpose
    fraud_blend_skilled: float = 0.80  # per signal, chance a skilled operator's event looks honest
    fraud_blend_sloppy: float = 0.10  # same, for everyone else
    mule_pool_factor: float = 8.0  # APP scams: mule accounts per case (illustrative)
    mule_life_days: float = 10.0  # APP scams: days a mule stays usable after recruitment (illustrative)
    legit_new_payee_rate: float = 0.25  # APP: honest transfers to a one-off or long-tail payee (illustrative)
    legit_external_rate: float = 0.04  # APP: honest transfers to exchanges, cards, ATMs (illustrative)
    legit_new_device_rate: float = 0.05  # APP: honest transfers from a never-seen device (illustrative)
    label_specs: dict[str, LabelSpec] = field(default_factory=lambda: dict(DEFAULT_LABEL_SPECS))

    @property
    def horizon_s(self) -> float:
        return self.horizon_days * 86_400.0

    def with_overrides(self, **kw: Any) -> SimConfig:
        """Copy with fields replaced; an unknown field name raises ``TypeError`` listing the valid ones."""
        names = {f.name for f in fields(self)}
        bad = set(kw) - names
        if bad:
            raise TypeError(f"unknown option(s) {sorted(bad)}; valid: {sorted(names)}")
        return replace(self, **kw)

    def as_dict(self) -> dict:
        """Plain-dict form of the config (label specs expanded), used in data cards."""
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "label_specs"}
        d["label_specs"] = {k: vars(v) for k, v in self.label_specs.items()}
        return d
