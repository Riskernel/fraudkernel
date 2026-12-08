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
    # Wire bursts (illustrative): the payer or the bank finds out within days; one report per case (sim/scenarios/wire_bursts.py).
    "impersonated_transfer": LabelSpec(0.90, 4.0, 0.7, 0.5, 60.0, by_case=True),
    "wire_order_burst": LabelSpec(0.95, 1.5, 0.5, 0.5, 30.0, by_case=True),
    # Declined-then-refunded cash-out: found by a cash reconciliation at a partner bank, weeks later (illustrative).
    "declined_refund": LabelSpec(0.95, 30.0, 0.5, 7.0, 120.0, by_case=True),
    # Takeover transfers: the victim's dispute names them within days; the label follows the claim (illustrative).
    "unauthorized_claim": LabelSpec(0.85, 10.0, 0.7, 2.0, 90.0, by_case=True),
    # On-ramp scam: the victim reports weeks after the last payment (illustrative).
    "ramp_scam": LabelSpec(0.75, 25.0, 0.7, 5.0, 120.0, by_case=True, anchor_end=True),
    # Insider wires: found by a person, not a system. The report puts 52 days between the first large wire and the
    # regulator notice (date arithmetic on the Fed OIG record); illustrative spread around that.
    "insider_wires": LabelSpec(1.0, 52.0, 0.2, 30.0, 90.0, by_case=True),
    # Theft and layering: thief addresses are published days later (the FBI notice came 5 days after, INFERENCE from
    # dates); later hops are listed a little later (illustrative). Both typologies of one case share one spec.
    "heist_outflow": LabelSpec(0.90, 5.0, 0.25, 3.0, 12.0, by_case=True),
    "layering_hop": LabelSpec(0.90, 5.0, 0.25, 3.0, 12.0, by_case=True, trace_lag_hours=6.0),
    # Padded customer list: found by a buyer's later test and an internal investigation, months after the deal (illustrative).
    "padded_signup": LabelSpec(0.85, 270.0, 0.2, 180.0, 360.0),
    # Loan applications from a fintech lender's pipeline: found by a later review or a public study, many months after
    # the application and for only part of the batch (illustrative; use horizon_days of 360 or more).
    "ppp_application": LabelSpec(0.60, 150.0, 0.5, 60.0, 400.0, by_case=True, anchor_end=True),
    # Partners that book volume and never settle: found by a later audit or report, long after the bookings (illustrative).
    "phantom_partner": LabelSpec(0.90, 120.0, 0.5, 30.0, 400.0, by_case=True, anchor_end=True),
    # Fake-ID accounts: found when a later review flags the account or the one it paid, weeks after opening (illustrative).
    "fake_id_account": LabelSpec(0.60, 30.0, 0.8, 5.0, 150.0, by_case=True, anchor_end=True),
    # Student-aid refund mules: found by an education-side referral, months after the first credit (illustrative).
    "ghost_refund": LabelSpec(0.50, 60.0, 0.8, 14.0, 240.0, by_case=True, anchor_end=True),
    # Automated agent-era abuse: sub-cap refund bursts and hijacked instant payout funnels (illustrative).
    "agent_refund_smurf": LabelSpec(0.80, 14.0, 0.7, 2.0, 90.0, by_case=True, anchor_end=True),
    "agent_payout_hijack": LabelSpec(0.92, 3.0, 0.8, 0.25, 45.0, by_case=True),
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
