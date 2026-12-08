"""Entity graph views of a simulated frame."""

from __future__ import annotations

import pandas as pd

_LINKS = {
    "device": ("account_id", "device_id"),
    "ip": ("account_id", "ip_id"),
    "counterparty": ("account_id", "counterparty_id"),
}


def entity_edges(df: pd.DataFrame, kind: str = "device") -> pd.DataFrame:
    """Unique (account, entity) edges with the number of events on each edge."""
    src, dst = _LINKS[kind]
    d = df[df[dst] >= 0] if kind == "counterparty" else df
    e = d.groupby([src, dst], observed=True).size().rename("n_events").reset_index()
    return e.rename(columns={src: "account", dst: kind})


def degree(df: pd.DataFrame, kind: str = "device") -> pd.Series:
    """Number of distinct accounts touching each device / ip / counterparty (super-nodes = large)."""
    e = entity_edges(df, kind)
    return e.groupby(kind).size().rename("n_accounts").sort_values(ascending=False)


def mule_chains(df: pd.DataFrame) -> pd.DataFrame:
    """Chain length (number of mule hops) per APP-scam case."""
    h = df[df["typology"] == "mule_hop"]
    return h.groupby("case_id").size().rename("chain_length").reset_index()
