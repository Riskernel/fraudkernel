"""Column roles of a simulated event table: what a model may read and what only the simulator knows.

* ``FEATURE_COLUMNS``: observable at decision time (ids, amounts, device and session facts, the legacy rule score).
* ``LABEL_PROCESS_COLUMNS``: outputs of the late, noisy labelling process. ``observed_label`` is usable only through
  :func:`fraudkernel.sim.labels_as_of`, which hides labels that had not arrived yet.
* ``TRUTH_COLUMNS``: known only because this is a simulation. Training on them leaks the label (``loss_usd > 0`` is
  non-zero only on fraud, ``case_id >= 0`` only on fraud). Use them to score a model, never to train one.
"""

from __future__ import annotations

FEATURE_COLUMNS: tuple[str, ...] = (
    "event_time", "account_id", "device_id", "ip_id", "counterparty_id", "counterparty_type", "event_type", "rail",
    "amount", "category", "geo_km", "session_sec", "referrer_id", "legacy_score",
)  # fmt: skip
LABEL_PROCESS_COLUMNS: tuple[str, ...] = ("observed_label", "label_source", "label_time", "reviewed", "review_time")
TRUTH_COLUMNS: tuple[str, ...] = ("is_fraud", "typology", "case_id", "hop", "friendly_fraud", "loss_usd")
IDENTIFIER_COLUMNS: tuple[str, ...] = ("event_id",)

ROLES: dict[str, tuple[str, ...]] = {
    "identifier": IDENTIFIER_COLUMNS,
    "feature": FEATURE_COLUMNS,
    "label_process": LABEL_PROCESS_COLUMNS,
    "truth": TRUTH_COLUMNS,
}
