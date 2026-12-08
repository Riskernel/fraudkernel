"""Cost model: dollars lost, review cost, customer friction, and queue capacity.

All dollar defaults are illustrative, not measured (docs/design.md, section 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# Share of a fraudulent amount that is actually lost when nothing stops it (illustrative):
# push payments are close to irrevocable, card chargebacks and ACH returns recover more.
LOSS_GIVEN_FRAUD = {"card_cnp": 0.9, "instant": 0.95, "ach": 0.6, "wire": 0.98, "wallet": 0.8}
# Legs that move money already lost (mule hops, promo cash-outs) carry no extra loss of their own.
_NO_LOSS_TYPOLOGY = {"mule_hop", "credential_stuffing", "layering_hop"}


# Typologies where money leaves on one kind of event only; every other event of the case carries no loss.
_LOSS_EVENT_TYPES = {
    "bust_out": {"purchase"},  # the run-up charges (stage 2, checked below), not the build-up spend
    "refund_service": {"refund"},  # the retailer pays out; the purchase itself is paid by the customer
    "order_reset": {"driver_payout"},  # payouts for deliveries that never happened
    "declined_refund": {"refund"},  # the firm's own cash credited for a payment that never settled
    "unauthorized_claim": {"transfer"},  # the transfers the victim did not make; disputes and reversals move no new money
    "ramp_scam": {"transfer"},  # the payments to the exchange; the funding deposit is the victim's own money arriving
    "fake_id_account": {"transfer"},  # the outflow; the funding credit is someone else's money arriving
    "ghost_refund": {"transfer"},  # the forwarded share; the school credit is the payer's loss, not the bank's outflow
}


def loss_usd(df: pd.DataFrame) -> np.ndarray:
    """Dollars lost on each event if it is fraud and nothing stops it."""
    lgd = df["rail"].astype(str).map(LOSS_GIVEN_FRAUD).astype(float).to_numpy()
    typ = df["typology"].astype(str)
    bearing = (df["is_fraud"].to_numpy() == 1) & ~typ.isin(_NO_LOSS_TYPOLOGY).to_numpy()
    bearing &= ~(typ.isin({"promo_farm", "referral_ring"}) & (df["event_type"].astype(str) == "cashout")).to_numpy()
    etype = df["event_type"].astype(str)
    for name, kinds in _LOSS_EVENT_TYPES.items():
        bearing &= ~((typ == name) & ~etype.isin(kinds)).to_numpy()
    bearing &= ~((typ == "bust_out") & (df["hop"].to_numpy() < 2))
    return np.round(np.where(bearing, df["amount"].to_numpy() * lgd, 0.0), 2)


@dataclass(frozen=True)
class CostModel:
    """What a fraud team pays. ``queue_capacity`` is the share of events analysts can review."""

    review_cost_usd: float = 5.0  # one analyst review (illustrative)
    friction_cost_usd: float = 3.0  # customer annoyance per wrongly alerted event (illustrative)
    queue_capacity: float = 0.01  # alert budget as a share of events (illustrative)
    rail_loss: dict = field(default_factory=lambda: dict(LOSS_GIVEN_FRAUD))

    def capacity(self, n_events: int) -> int:
        """Alerts the team can review among ``n_events`` events."""
        return int(self.queue_capacity * n_events)

    def evaluate(self, df: pd.DataFrame, alerts: ArrayLike) -> dict:
        """Dollar outcome of raising ``alerts`` (boolean mask) on ``df``; alerts stop the loss."""
        a = np.asarray(alerts, dtype=bool)
        fraud = df["is_fraud"].to_numpy() == 1
        loss = df["loss_usd"].to_numpy()
        saved, missed = float(loss[a & fraud].sum()), float(loss[~a & fraud].sum())
        fp = int((a & ~fraud).sum())
        review, friction = float(a.sum()) * self.review_cost_usd, fp * self.friction_cost_usd
        return {
            "alerts": int(a.sum()), "false_positives": fp, "loss_prevented": saved,
            "loss_missed": missed, "review_cost": review, "friction_cost": friction,
            "net_benefit": saved - review - friction,
        }  # fmt: skip
