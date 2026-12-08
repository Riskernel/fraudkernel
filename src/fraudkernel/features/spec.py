"""One feature definition for both engines: the batch engine (training) and the incremental engine (live scoring).

A :class:`FeatureSpec` names the entities, windows and rails. :func:`batch_features` builds the table for a whole frame
with the point-in-time engine in :mod:`fraudkernel.features.pit`; :class:`fraudkernel.features.IncrementalFeatureEngine`
builds the same columns one event at a time. :func:`fraudkernel.features.check_parity` replays a frame through the
incremental engine and compares it with the batch table, a training and serving check.
"""

from __future__ import annotations

import itertools

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .pit import DEFAULT_WINDOWS, build_features
from .schema import DEFAULT_SCHEMA, Schema

__all__ = ["FeatureSpec", "batch_features"]


class FeatureSpec(BaseModel):
    """The feature definition both engines follow.

    ``entities`` are the id columns that get velocity, count and ratio features; ``windows`` maps a window name to seconds;
    ``rails`` are the rail names that get a one-hot column (any other rail is all zeros); ``use_labels`` adds the
    ``<entity>_known_fraud`` columns (fraud labels that arrived in the trailing 30 days); ``pair_features`` adds
    ``<entity>_distinct_<other>`` for every ordered pair of entities.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: tuple[str, ...]
    windows: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WINDOWS))
    rails: tuple[str, ...] = ()
    use_labels: bool = True
    pair_features: bool = True

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        *,
        schema: Schema = DEFAULT_SCHEMA,
        windows: dict[str, float] | None = None,
        use_labels: bool = True,
        pair_features: bool = True,
    ) -> FeatureSpec:
        """The spec that ``build_features(df)`` implies: entities are the frame's id columns, rails its distinct rails."""
        rails = tuple(sorted(df[schema.rail].dropna().astype("string").unique())) if schema.rail in df.columns else ()
        has_labels = schema.observed in df.columns and schema.label_time in df.columns
        return cls(
            entities=tuple(schema.entity_columns(df)),
            windows=dict(windows or DEFAULT_WINDOWS),
            rails=rails,
            use_labels=use_labels and has_labels,
            pair_features=pair_features,
        )

    @property
    def columns(self) -> list[str]:
        """Feature column names, in the order both engines return them."""
        cols = ["amount", "log_amount", "hour", *(f"rail_{r}" for r in self.rails)]
        for e in self.entities:
            cols += [f"{e}_n_prior", f"{e}_secs_since_prev", f"{e}_amt_ratio"]
            for w in self.windows:
                cols += [f"{e}_cnt_{w}", f"{e}_amt_{w}"]
            if self.use_labels:
                cols.append(f"{e}_known_fraud")
        if self.pair_features:
            cols += [f"{e}_distinct_{o}" for e, o in itertools.permutations(self.entities, 2)]
        return cols


def batch_features(df: pd.DataFrame, spec: FeatureSpec, *, schema: Schema = DEFAULT_SCHEMA) -> pd.DataFrame:
    """Point-in-time feature table for ``df`` with exactly the columns of ``spec.columns``, aligned to ``df.index``.

    A rail outside ``spec.rails`` (or a missing rail) is all zeros, the same as the incremental engine.
    """
    if spec.use_labels and not (schema.observed in df.columns and schema.label_time in df.columns):
        raise ValueError(f"the spec uses labels but the frame has no {schema.observed!r} and {schema.label_time!r} columns")
    X = build_features(
        df,
        entities=list(spec.entities),
        windows=dict(spec.windows),
        schema=schema,
        use_labels=spec.use_labels,
        pair_features=spec.pair_features,
        exclude_missing=True,
    )
    for r in spec.rails:
        col = f"rail_{r}"
        X[col] = X[col].fillna(0.0) if col in X.columns else 0.0
    return X.reindex(columns=spec.columns)
