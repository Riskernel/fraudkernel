"""Tests for local BYOF research loaders (Feedzai BAF and IEEE-CIS) without altering the commercial registry."""

from __future__ import annotations

import pandas as pd
import pytest

from fraudkernel import data
from fraudkernel.data.baf import LOCAL_LOADERS, load_baf, load_ieee_cis, load_local_research_dataset
from fraudkernel.data.errors import PathNotFound, SchemaMismatch, UnknownDataset
from fraudkernel.data.loaders import STANDARD_COLUMNS


def test_load_baf_csv_and_parquet(tmp_path):
    raw = pd.DataFrame(
        {
            "fraud_bool": [0, 1, 0, 1],
            "month": [2, 0, 1, 0],
            "proposed_credit_limit": [500.0, 1500.0, 200.0, 1000.0],
            "customer_age": [30, 50, 25, 40],
            "device_os": ["linux", "windows", "macintosh", "other"],
        }
    )
    csv_path = tmp_path / "Base.csv"
    pq_path = tmp_path / "Base.parquet"
    raw.to_csv(csv_path, index=False)
    raw.to_parquet(pq_path, index=False)

    df = load_baf(csv_path)
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == list(STANDARD_COLUMNS)
    assert df["event_time"].is_monotonic_increasing
    assert df["event_id"].tolist() == [0, 1, 2, 3]
    assert df["is_fraud"].sum() == 2
    assert "customer_age" in df.columns and "device_os" in df.columns
    assert df.attrs["dataset"] == "baf"

    df_pq = load_local_research_dataset("baf", pq_path, nrows=2)
    assert len(df_pq) == 2


def test_load_ieee_cis_with_optional_identity_join(tmp_path):
    tx = pd.DataFrame(
        {
            "TransactionID": [1001, 1002, 1003],
            "TransactionDT": [86400, 3600, 90000],
            "TransactionAmt": [49.99, 250.0, 12.5],
            "isFraud": [0, 1, 0],
            "card1": [4444, 5555, 4444],
            "P_emaildomain": ["gmail.com", "anon.net", None],
        }
    )
    ident = pd.DataFrame({"TransactionID": [1002], "DeviceType": ["mobile"]})
    tx_path = tmp_path / "train_transaction.csv"
    id_path = tmp_path / "train_identity.csv"
    tx.to_csv(tx_path, index=False)
    ident.to_csv(id_path, index=False)

    df = load_ieee_cis(tx_path, identity_path=id_path)
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == list(STANDARD_COLUMNS)
    assert df["event_time"].is_monotonic_increasing
    # TransactionID 1002 had smallest TransactionDT (3600) so it is sorted first.
    assert df.loc[0, "is_fraud"] == 1
    assert df.loc[0, "DeviceType"] == "mobile"
    # Same card1 maps to same account_id
    assert df.loc[1, "account_id"] == df.loc[2, "account_id"]
    assert df.loc[2, "counterparty_id"] == -1
    assert df.attrs["dataset"] == "ieee_cis"

    df2 = load_local_research_dataset("ieee_cis", tx_path)
    assert len(df2) == 3 and set(LOCAL_LOADERS) == {"baf", "ieee_cis"}


def test_commercial_registry_invariant_preserved_and_errors(tmp_path):
    # Commercial-only registry stays untouched!
    assert len(data.list_datasets()) == 6
    with pytest.raises(UnknownDataset):
        data.load("ieee_cis")
    with pytest.raises(PathNotFound):
        load_baf(tmp_path / "missing.csv")
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(bad_csv, index=False)
    with pytest.raises(SchemaMismatch):
        load_baf(bad_csv)
    with pytest.raises(SchemaMismatch):
        load_ieee_cis(bad_csv)
    with pytest.raises(SchemaMismatch):
        load_local_research_dataset("unknown_ds", bad_csv)

    # BAF without proposed_credit_limit & bad month; IEEE-CIS with addr1 fallback, bare fallback, and bad TransactionDT.
    baf_minimal = tmp_path / "baf_min.csv"
    pd.DataFrame({"fraud_bool": [0, 1], "month": [0, 1]}).to_csv(baf_minimal, index=False)
    b_min = load_baf(baf_minimal)
    assert (b_min["amount"] == 0.0).all()

    baf_bad_m = tmp_path / "baf_bad_m.csv"
    pd.DataFrame({"fraud_bool": [0], "month": ["not_a_num"]}).to_csv(baf_bad_m, index=False)
    with pytest.raises(SchemaMismatch, match="month"):
        load_baf(baf_bad_m)

    ieee_addr = tmp_path / "ieee_addr.csv"
    pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionDT": [10, 20],
            "TransactionAmt": [5.0, 6.0],
            "isFraud": [0, 1],
            "addr1": [100, None],
        }
    ).to_csv(ieee_addr, index=False)
    ia = load_ieee_cis(ieee_addr)
    assert ia.loc[0, "counterparty_type"] == "merchant" and ia.loc[1, "counterparty_id"] == -1

    ieee_bare = tmp_path / "ieee_bare.csv"
    pd.DataFrame({"TransactionID": [1, 2], "TransactionDT": [10, 20], "TransactionAmt": [5.0, 6.0], "isFraud": [0, 1]}).to_csv(
        ieee_bare, index=False
    )
    ib = load_ieee_cis(ieee_bare)
    assert (ib["counterparty_id"] == -1).all()

    ieee_bad_dt = tmp_path / "ieee_bad_dt.csv"
    pd.DataFrame({"TransactionID": [1], "TransactionDT": ["bad"], "TransactionAmt": [5.0], "isFraud": [0]}).to_csv(
        ieee_bad_dt, index=False
    )
    with pytest.raises(SchemaMismatch, match="TransactionDT"):
        load_ieee_cis(ieee_bad_dt)
