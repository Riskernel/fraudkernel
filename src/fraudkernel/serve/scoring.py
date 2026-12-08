"""The scoring seam: one event in, one :class:`Score` out.

Two small interfaces keep the engine swappable. A :class:`Scorer` turns an :class:`Event` into a :class:`Score`; a
:class:`FeatureProvider` turns an event into the one-row feature frame the detector reads. The reference provider,
:class:`IncrementalFeatureProvider`, wraps the incremental feature engine: it keeps a small state per entity and computes
the same features as the batch table the model was fitted on, one event at a time, so cost does not grow with history.

Events are expected in time order. Time rules:

* An event earlier than the engine clock (a late event) is processed AT the clock and sees every event that arrived before
  it, ties at the clock included; it is counted in ``IncrementalFeatureProvider.n_clamped``. It is stored at the clock, not
  at its true time, so LATER on-time events of the same entity also differ from a batch run over the true times (their gap
  since the previous event is shorter, and the late event stays in their windows for as long as the clock gap).
* Events with exactly equal times do not see one another, the rule the batch table uses (a feature counts events strictly
  earlier), unless a late event of any entity arrives between them: it commits everything pending at the clock, so a later
  in-order tie does see the earlier ones. The service keeps at most 10,000 events pending at one instant (the feature engine
  itself has no cap); the event that brings the count to 10,000 commits them, so beyond that the later events at that
  instant see the earlier ones.
* An event more than ``max_future_skew_s`` (default 300 s) ahead of the wall clock is refused (:class:`EventTimeError`,
  HTTP 422) before it can move the engine clock, so one bad timestamp cannot push every other event into the past. There is
  no lower bound: a replay dated years ago is never refused. A time with no offset is read as UTC.
* A client that retries after an error gets its event's features back without the event entering history a second time
  (the last 256 events are remembered for this).

Feature state is held in memory: a restart is a cold start.

Nothing here imports a web framework.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS
from ..detectors import BaseDetector, ScoreView, TrainView
from ..detectors import get as get_detector
from ..explain import explain_detector
from ..features import FeatureSpec, IncrementalFeatureEngine, batch_features
from ..policy import PolicyBundle
from ..schema import Event, ReasonCode, Score
from ..schema.frames import events_to_frame

__all__ = ["DetectorScorer", "EventTimeError", "FeatureProvider", "IncrementalFeatureProvider", "Scorer", "fit_demo_scorer"]

_FORMAT = 2
_DEFAULT_FUTURE_SKEW_S = 300.0
_SERVE_MAX_PENDING = 10_000  # events at one instant that wait unseen in a service; the engine itself has no cap
_RETRY_MEMORY = 256  # events whose features are remembered so a retry after a later failure does not enter history twice


class EventTimeError(ValueError):
    """An event is dated too far ahead of the wall clock; scoring it would push the engine clock into the future."""


@runtime_checkable
class Scorer(Protocol):
    """Anything that scores one event. The HTTP service, the replay and the agent tools all go through this."""

    model_version: str
    suggested_threshold: float | None

    def score_event(self, event: Event) -> Score:
        """Score ``event`` (and remember it as history when the scorer keeps any)."""
        ...


@runtime_checkable
class FeatureProvider(Protocol):
    """Turns one event into the one-row feature frame a detector reads, in the detector's training column order."""

    def features_for(self, event: Event) -> pd.DataFrame:
        """The point-in-time feature row for ``event``; the event becomes history for later calls."""
        ...


class IncrementalFeatureProvider:
    """Reference provider: the incremental feature engine behind the :class:`FeatureProvider` interface.

    ``spec`` is the feature definition the model was fitted on. ``wall_clock`` is injectable for tests.
    """

    def __init__(
        self,
        spec: FeatureSpec,
        *,
        max_future_skew_s: float = _DEFAULT_FUTURE_SKEW_S,
        wall_clock: Callable[[], float] = time.time,
        max_pending: int | None = _SERVE_MAX_PENDING,
    ) -> None:
        self.spec = spec
        self.columns = tuple(spec.columns)
        self.max_future_skew_s = float(max_future_skew_s)
        self.wall_clock = wall_clock
        self.max_pending = max_pending
        self.engine = IncrementalFeatureEngine(spec, max_pending=max_pending)
        self.n_clamped = 0
        self.n_labels_observed = 0
        self._recent: OrderedDict[int, tuple[Event, pd.DataFrame]] = OrderedDict()

    def fresh(self) -> IncrementalFeatureProvider:
        """A provider with the same settings and an empty engine."""
        return IncrementalFeatureProvider(
            self.spec, max_future_skew_s=self.max_future_skew_s, wall_clock=self.wall_clock, max_pending=self.max_pending
        )

    def observe_label(
        self,
        event_id: int,
        label: int | str,
        label_time: Any,
        *,
        event: Event | Mapping[str, Any] | None = None,
    ) -> bool:
        """Feed a confirmed review verdict back into the incremental feature engine (point-in-time safe).

        Returns ``True`` when the label was recorded into the ``*_known_fraud`` feature state and ``False`` when the
        spec does not use label-feedback features, the label is legitimate (``0`` / ``"legit"``), or the event is no
        longer in engine memory and no ``event`` entity fallback was supplied.
        """
        if isinstance(label, str):
            norm = label.strip().lower()
            if norm == "fraud":
                numeric = 1
            elif norm == "legit":
                numeric = 0
            else:
                raise ValueError("label must be 'fraud', 'legit', 1, or 0")
        elif isinstance(label, bool):
            raise ValueError("label must be 'fraud', 'legit', 1, or 0")
        elif label in (0, 1):
            numeric = int(label)
        else:
            raise ValueError("label must be 'fraud', 'legit', 1, or 0")

        if not self.spec.use_labels or numeric != 1:
            return False

        entities: dict[str, Any] | None = None
        if event is not None:
            entities = {}
            for col in self.spec.entities:
                if isinstance(event, Mapping):
                    val = event.get(col)
                    if val is None and isinstance(event.get("extra"), Mapping):
                        val = event["extra"].get(col)
                else:
                    val = getattr(event, col, None)
                    if val is None:
                        extra = getattr(event, "extra", None)
                        if isinstance(extra, Mapping):
                            val = extra.get(col)
                entities[col] = val

        if isinstance(label_time, str):
            try:
                parsed_time: Any = pd.Timestamp(label_time)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid label_time: {label_time!r}") from exc
            if pd.isna(parsed_time):
                raise ValueError(f"invalid label_time: {label_time!r}")
        else:
            parsed_time = label_time
        try:
            self.engine.observe_label(event_id, 1, parsed_time, entities=entities)
        except KeyError:
            return False
        self.n_labels_observed += 1
        return True

    def features_for(self, event: Event) -> pd.DataFrame:
        """Features for ``event`` from the events seen so far, then record it (:class:`EventTimeError` if too far ahead).

        The same event again (a retry after a failure further down the service) returns the same row and records nothing.
        """
        hit = self._recent.get(event.event_id)
        if hit is not None and hit[0] == event:
            return hit[1].copy()
        t = self.engine.time_of(event)
        if t > self.wall_clock() + self.max_future_skew_s:
            raise EventTimeError(
                f"event_time is more than {self.max_future_skew_s:g} s ahead of the server clock "
                "(a time without an offset is read as UTC; send Z or +hh:mm)"
            )
        late = t < self.engine.latest_time
        row = self.engine.process(event, at=self.engine.latest_time if late else None, see_pending=late)
        if late:
            self.n_clamped += 1  # counted only once the event is recorded
        frame = pd.DataFrame([row], columns=list(self.columns)).astype("float64")
        self._recent[event.event_id] = (event, frame)
        if len(self._recent) > _RETRY_MEMORY:
            self._recent.popitem(last=False)
        return frame.copy()


class DetectorScorer:
    """A fitted :class:`BaseDetector` plus a :class:`FeatureProvider`.

    Reason codes come from the detector's own ``explain`` when it has one, otherwise from tree contributions via
    :func:`fraudkernel.explain.explain_detector` (LightGBM detectors). A detector with neither returns an empty list.
    """

    def __init__(
        self,
        detector: BaseDetector,
        provider: FeatureProvider,
        *,
        model_version: str | None = None,
        policy_version: str | None = None,
        policy: PolicyBundle | None = None,
        top_k: int = 3,
        suggested_threshold: float | None = None,
    ) -> None:
        self.detector = detector
        self.provider = provider
        self.policy = policy
        self.model_version = model_version or f"{detector.name}-{detector.version}"
        self.policy_version = policy_version if policy_version is not None else (policy.version if policy is not None else None)
        self.top_k = top_k
        self.suggested_threshold = suggested_threshold

    def score_event(self, event: Event) -> Score:
        """Score one event: features, then the detector, then reason codes when the detector can explain."""
        X = self.provider.features_for(event) if self.detector.requires.features else None
        base = self.detector.score_one(event, X)
        reasons = self._reasons(event, X)
        return base.model_copy(
            update={"reasons": reasons, "model_version": self.model_version, "policy_version": self.policy_version}
        )

    def _reasons(self, event: Event, X: pd.DataFrame | None) -> list[ReasonCode]:
        view = ScoreView(events=events_to_frame([event]), X=X)
        table = self.policy.reason_table() if self.policy is not None and self.policy.reason_codes else None
        try:
            out = self.detector.explain(view, self.top_k)
        except NotImplementedError:
            try:
                out = explain_detector(self.detector, view, self.top_k, table=table)
            except (NotImplementedError, ValueError):
                return []  # no tree model to explain (rule engine, scikit-learn fallback): the score stands without reasons
        return list(out[0]) if out else []

    def save(self, path: str | Path) -> Path:
        """Write the detector (LightGBM text and JSON, never pickle) and the serving settings to the directory ``path``."""
        if not isinstance(self.provider, IncrementalFeatureProvider):
            raise NotImplementedError("only the reference feature provider can be saved")
        d = Path(path)
        self.detector.save(d / "detector")
        meta = {
            "format": _FORMAT,
            "spec": self.provider.spec.model_dump(mode="json"),
            "columns": list(self.provider.columns),
            "max_future_skew_s": self.provider.max_future_skew_s,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "top_k": self.top_k,
            "suggested_threshold": self.suggested_threshold,
        }
        (d / "serve.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return d

    @staticmethod
    def load(path: str | Path) -> DetectorScorer:
        """Rebuild a scorer written by :meth:`save`. An older format, or a column the engine cannot compute, is refused."""
        d = Path(path)
        meta = json.loads((d / "serve.json").read_text(encoding="utf-8"))
        if meta.get("format") != _FORMAT:
            raise ValueError(
                f"serve.json has format {meta.get('format')!r}, this version reads format {_FORMAT}; refit and save again"
            )
        spec = FeatureSpec.model_validate(meta["spec"])
        unknown = [c for c in meta["columns"] if c not in spec.columns]
        if unknown:
            raise ValueError(
                f"the incremental engine cannot compute column(s) {unknown} (spec {spec.columns}); refusing to serve"
            )
        provider = IncrementalFeatureProvider(spec, max_future_skew_s=meta.get("max_future_skew_s", _DEFAULT_FUTURE_SKEW_S))
        provider.columns = tuple(meta["columns"])  # the detector's training column order
        return DetectorScorer(
            BaseDetector.load(d / "detector"),
            provider,
            model_version=meta["model_version"],
            policy_version=meta["policy_version"],
            top_k=meta["top_k"],
            suggested_threshold=meta["suggested_threshold"],
        )


def fit_demo_scorer(
    scenario: str = "cnp_card_testing",
    seed: int = 0,
    n_events: int = 20_000,
    *,
    detector: str = "gradient_boosting",
    flag_rate: float = 0.01,
    use_labels: bool = False,
    policy: PolicyBundle | None = None,
) -> DetectorScorer:
    """Fit a detector on a simulated world and wrap it for serving.

    Features come from :func:`~fraudkernel.features.batch_features` on the FULL world (an event's features never depend on
    whether its own label arrived); training then keeps the rows whose label had arrived by the end of the world
    (``labels_as_of``), never the truth columns. The serving engine computes the same columns one event at a time. The
    suggested alert threshold flags the top ``flag_rate`` of training scores; it is a starting point, not a tuned operating
    point. Pass ``use_labels=True`` to enable trailing ``*_known_fraud`` feedback features updated via
    :meth:`IncrementalFeatureProvider.observe_label`.
    """
    from .. import sim

    df = sim.make(scenario, seed=seed, n_events=n_events, view="observable")
    y = sim.labels_as_of(df, df["event_time"].max())
    keep = y.notna().to_numpy()
    full = df[["event_id", *FEATURE_COLUMNS]].reset_index(drop=True)
    feat_cols = ["event_id", *FEATURE_COLUMNS]
    if use_labels:
        feat_cols = [*feat_cols, *(c for c in ("observed_label", "label_time") if c in df.columns)]
    feat_source = df[feat_cols].reset_index(drop=True)
    spec = FeatureSpec.from_frame(feat_source, use_labels=use_labels)
    X_all = batch_features(feat_source, spec)
    frame = full.loc[keep].reset_index(drop=True)
    X = X_all.loc[keep].reset_index(drop=True)
    det = get_detector(detector)
    det.fit(
        TrainView(events=frame, labels=y[keep].to_numpy().astype(int), X=X, cutoff=float(frame["event_time"].max().timestamp()))
    )
    train_scores = np.asarray(det.score(ScoreView(events=frame, X=X)), dtype="float64")
    threshold = float(np.quantile(train_scores, 1.0 - flag_rate))
    return DetectorScorer(det, IncrementalFeatureProvider(spec), policy=policy, suggested_threshold=threshold)
