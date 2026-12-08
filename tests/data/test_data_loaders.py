"""Mapping correctness of each loader, through the public ``fraudkernel.data.load``. No network, no real data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraudkernel import data
from fraudkernel.data import loaders
from fraudkernel.data.errors import PathNotFound, SchemaMismatch, UnknownDataset

HEAD = list(data.STANDARD_COLUMNS)
_files: dict[str, Path] = {}  # filled per test by the autouse fixture at the bottom


def _std(df: pd.DataFrame) -> None:
    assert list(df.columns[:7]) == HEAD
    assert df["event_time"].is_monotonic_increasing
    assert df["event_id"].tolist() == list(range(len(df)))
    assert set(df["is_fraud"].unique()) <= {0, 1}
    assert "observed_label" not in df.columns
    assert str(df["amount"].dtype) == "float64"


def test_ulb_arff_maps_time_amount_and_label_and_keeps_source_columns():
    df = data.load("ulb", path=_files["ulb_arff"])
    _std(df)
    assert df["amount"].tolist() == [100.0, 12.5, 3.75]  # sorted by time: 0 s, 30 s, 7200 s
    assert df["is_fraud"].tolist() == [0, 0, 1]
    assert (df["event_time"].diff().dropna().dt.total_seconds().tolist()) == [30.0, 7170.0]
    assert df[["V1", "V2"]].iloc[0].tolist() == [-1.25, 0.75]  # source columns keep their own names
    assert "Time" in df.columns and "Class" not in df.columns and "Amount" not in df.columns
    assert (df["account_id"] == -1).all() and (df["counterparty_id"] == -1).all()
    assert (df["counterparty_type"] == "none").all()


def test_ulb_csv_and_arff_give_the_same_frame():
    a = data.load("ulb", path=_files["ulb_arff"]).drop(columns=["event_id"])
    b = data.load("ulb", path=_files["ulb_csv"]).drop(columns=["event_id"])
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)


def test_ulb_nrows_reads_only_the_first_rows_of_the_file():
    df = data.load("ulb", path=_files["ulb_arff"], nrows=2)
    assert len(df) == 2 and df["amount"].tolist() == [100.0, 12.5]


def test_ulb_arff_without_a_data_section_is_a_schema_mismatch(tmp_path):
    bad = tmp_path / "bad.arff"
    bad.write_text("@relation x\n@attribute Time numeric\n")
    with pytest.raises(SchemaMismatch, match="@data"):
        data.load("ulb", path=bad)


def test_ulb_file_missing_the_class_column_is_a_schema_mismatch(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Time,Amount\n1,2\n")
    with pytest.raises(SchemaMismatch, match="Class"):
        data.load("ulb", path=bad)


def test_paysim_shares_one_id_space_and_flags_merchants():
    df = data.load("paysim", path=_files["paysim"])
    _std(df)
    assert df["type"].tolist() == ["PAYMENT", "TRANSFER", "CASH_OUT"]  # step 1, 2, 3
    assert df["counterparty_type"].tolist() == ["merchant", "account", "account"]
    assert df["account_id"].iloc[0] == df["account_id"].iloc[1]  # C1 sent both the payment and the transfer
    assert df["counterparty_id"].iloc[1] == df["account_id"].iloc[2]  # C2 received, then sent
    assert df["is_fraud"].tolist() == [0, 1, 0]
    assert df["event_time"].diff().dropna().dt.total_seconds().tolist() == [3600.0, 3600.0]
    assert "isFlaggedFraud" in df.columns and "isFraud" not in df.columns


def test_sparkov_kaggle_csv_drops_the_index_column_and_codes_cards_and_merchants():
    df = data.load("sparkov", path=_files["sparkov"])
    _std(df)
    assert "Unnamed: 0" not in df.columns and "amt" not in df.columns
    assert df["amount"].tolist() == [4.97, 107.23, 250.0]
    assert df["account_id"].iloc[0] == df["account_id"].iloc[2] != df["account_id"].iloc[1]
    assert df["counterparty_id"].iloc[1] == df["counterparty_id"].iloc[2] != df["counterparty_id"].iloc[0]
    assert df["is_fraud"].tolist() == [0, 0, 1]
    assert (df["counterparty_type"] == "merchant").all()


def test_sparkov_generator_folder_joins_date_and_time_and_skips_profile_files():
    df = data.load("sparkov", path=_files["sparkov_gen"])
    _std(df)
    assert len(df) == 3  # customers.csv has no transactions and is skipped
    assert df["event_time"].iloc[0] == pd.Timestamp("2020-02-01 07:00:00")
    assert df["is_fraud"].tolist() == [1, 0, 0]


def test_sparkov_folder_nrows_stops_after_enough_rows():
    df = data.load("sparkov", path=_files["sparkov_gen"], nrows=2)
    assert len(df) == 2  # the second transaction file is never read


def test_sparkov_folder_without_transactions_is_a_schema_mismatch(tmp_path):
    (tmp_path / "customers.csv").write_text("ssn|cc_num\n1|2\n")
    with pytest.raises(SchemaMismatch, match="no transaction file"):
        data.load("sparkov", path=tmp_path)


def test_sparkov_without_required_columns_is_a_schema_mismatch(tmp_path):
    bad = tmp_path / "fraudTrain.csv"
    bad.write_text("trans_date_trans_time,cc_num\n2019-01-01 00:00:00,1\n")
    with pytest.raises(SchemaMismatch, match="merchant"):
        data.load("sparkov", path=bad)


def test_tabformer_parses_dates_money_and_yes_no_labels():
    df = data.load("tabformer", path=_files["tabformer"])
    _std(df)
    assert df["event_time"].iloc[0] == pd.Timestamp("2002-08-31 23:59")
    assert df["amount"].tolist() == [1200.5, 134.09, -5.0]  # thousands separator and a refund both parse
    assert df["is_fraud"].tolist() == [1, 0, 0]
    assert df["account_id"].tolist() == [0, 0, 1]
    assert df["counterparty_id"].iloc[0] == df["counterparty_id"].iloc[1]  # same merchant name


def test_amlworld_keys_accounts_by_bank_and_account_and_uses_amount_paid():
    df = data.load("amlworld", path=_files["amlworld"])
    _std(df)
    assert df["amount"].tolist() == [1200.25, 50.0, 3195403.0]  # 00:05, 00:10, 00:20
    assert df["is_fraud"].tolist() == [1, 0, 0]
    assert df["Amount Received"].tolist() == [1000.5, 50.0, 3195403.0]  # the other money column stays, as a number
    # 20:900A -> 10:800A, then 10:800B -> 20:900A, then 10:800A -> 10:800B: ids are shared across both ends
    assert df["counterparty_id"].iloc[0] == df["account_id"].iloc[2]
    assert df["account_id"].iloc[0] == df["counterparty_id"].iloc[1]
    assert (df["counterparty_type"] == "account").all()


def test_gen_fraud_graph_labels_ring_edges_dedups_and_drops_embeddings():
    df = data.load("gen_fraud_graph", path=_files["gfg"])
    _std(df)
    assert len(df) == 5 and df["tx_id"].is_unique  # t2 sits in both folders and appears once
    assert dict(zip(df["tx_id"], df["is_fraud"], strict=True)) == {"t2": 1, "r1": 1, "t1": 0, "t3": 0, "t4": 0}
    assert "embedding" not in df.columns and "amount" in df.columns
    assert df["amount"].max() == 900.0


def test_gen_fraud_graph_nrows_limits_ordinary_rows_but_keeps_every_ring_edge():
    df = data.load("gen_fraud_graph", path=_files["gfg"], nrows=1)
    assert sorted(df["tx_id"]) == ["r1", "t1", "t2"]  # first ordinary row t1, plus both ring edges (t2 is a ring edge)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        ("file", "folder"),
        ("empty", "transactions/ and fraud/"),
        ("nofraudfile", "no transactions_fraud file"),
    ],
)
def test_gen_fraud_graph_rejects_a_wrong_layout(tmp_path, make, message):
    target = tmp_path
    if make == "file":
        target = tmp_path / "f.csv"
        target.write_text("x\n1\n")
    elif make == "nofraudfile":
        (tmp_path / "transactions").mkdir()
        (tmp_path / "fraud").mkdir()
    with pytest.raises(SchemaMismatch, match=message):
        data.load("gen_fraud_graph", path=target)


def test_gen_fraud_graph_missing_columns_is_a_schema_mismatch(tmp_path):
    (tmp_path / "transactions").mkdir()
    (tmp_path / "fraud").mkdir()
    (tmp_path / "transactions" / "t.csv").write_text("tx_id,src_id\nt1,A\n")
    (tmp_path / "fraud" / "transactions_fraud_x.csv").write_text("tx_id\nr1\n")
    with pytest.raises(SchemaMismatch, match="dst_id"):
        data.load("gen_fraud_graph", path=tmp_path)


def test_read_many_with_no_files_is_a_schema_mismatch():
    with pytest.raises(SchemaMismatch):
        loaders._read_many([], None)


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("ulb", "ulb_arff"),
        ("paysim", "paysim"),
        ("sparkov", "sparkov"),
        ("tabformer", "tabformer"),
        ("amlworld", "amlworld"),
        ("gen_fraud_graph", "gfg"),
    ],
)
def test_attrs_record_dataset_licence_generated_flag_and_source_hash(name, key):
    df = data.load(name, path=_files[key])
    info = data.get_info(name)
    assert df.attrs["dataset"] == name
    assert df.attrs["licence"] == info.licence
    assert df.attrs["generated"] is info.generated
    assert len(df.attrs["source_sha256"]) == 64
    assert df.attrs["checksum_status"] in {"unpinned", "verified"}
    assert df.attrs["source_path"] == str(_files[key])


def test_load_unknown_dataset_and_missing_path_raise_the_documented_errors(tmp_path):
    with pytest.raises(UnknownDataset):
        data.load("ieee_cis")
    with pytest.raises(PathNotFound):
        data.load("paysim", path=tmp_path / "nope.csv")


def test_load_reads_the_cached_copy_when_no_path_is_given(files, tmp_path):
    cache = tmp_path / "cache"
    (cache / "paysim").mkdir(parents=True)
    (cache / "paysim" / "PS_20174392719_1491204439457_log.csv").write_text(files["paysim"].read_text())
    df = data.load("paysim", cache_dir=cache)
    assert len(df) == 3 and df.attrs["source_path"].startswith(str(cache))


def test_flag_understands_the_label_spellings_of_the_sources():
    s = pd.Series(["0", "1", "1.0", "'1'", "Yes", "No", "True", "False", " y "])
    assert loaders._flag(s).tolist() == [0, 1, 1, 1, 1, 0, 1, 0, 1]


@pytest.fixture(autouse=True)
def _bind_files(files):
    _files.clear()
    _files.update(files)
