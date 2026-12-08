"""CLI: `fraudkernel schema` and `fraudkernel detectors list`."""

from __future__ import annotations

import json

import pytest

from fraudkernel.cli import main
from fraudkernel.schema import json_schemas


def test_schema_json_lists_every_contract(capsys):
    assert main(["schema", "--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(json_schemas())


def test_schema_one_contract_json_and_summary(capsys):
    assert main(["schema", "Requirements", "--json"]) == 0
    assert "features" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["schema", "Requirements"]) == 0
    assert "features: boolean" in capsys.readouterr().out


def test_schema_unknown_name_exits_2(capsys):
    assert main(["schema", "Nope"]) == 2
    assert "unknown contract" in capsys.readouterr().err


def test_detectors_list_json_and_text(capsys):
    assert main(["detectors", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {"hand_rules", "gradient_boosting", "isolation_forest"} <= {r["name"] for r in rows}
    assert all({"name", "paradigm", "requires"} <= set(r) for r in rows)
    assert main(["detectors", "list"]) == 0
    assert "gradient_boosting_tuned" in capsys.readouterr().out


def test_existing_commands_still_dispatch(capsys):
    assert main([]) == 0
    assert main(["schema"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["detectors"])
