"""The registry: which datasets exist, their facts and the pinned hash."""

from __future__ import annotations

import json
import re

import pytest

from fraudkernel import data
from fraudkernel.data import registry
from fraudkernel.data.errors import UnknownDataset

NAMES = ["ulb", "paysim", "sparkov", "tabformer", "amlworld", "gen_fraud_graph"]
BANNED = ("ieee", "baf", "elliptic")  # non-commercial licences; never registered


def test_the_six_datasets_are_registered_in_order():
    assert [i.name for i in data.list_datasets()] == NAMES


def test_no_banned_dataset_is_registered_anywhere_in_the_registry():
    for info in data.list_datasets():
        text = json.dumps(
            [info.name, info.title, info.source_url, [f.name for f in info.files]]
        ).lower()  # a citation may name a journal
        for word in BANNED:
            assert re.search(rf"\b{word}\b", text) is None, (info.name, word)


@pytest.mark.parametrize("name", NAMES)
def test_every_entry_states_licence_citation_source_and_downloadable_instructions(name):
    info = data.get_info(name)
    assert info.licence and info.citation and info.title
    assert info.source_url.startswith("https://")
    text = info.manual_download.format(cache_dir="/c")
    assert text and "{" not in text  # every placeholder is filled
    for f in info.files:
        assert f.url is None or f.url.startswith("https://")
        assert f.sha256 is None or re.fullmatch(r"[0-9a-f]{64}", f.sha256)


@pytest.mark.parametrize("name", NAMES)
def test_to_dict_is_json_ready(name):
    d = data.get_info(name).to_dict()
    assert json.loads(json.dumps(d))["name"] == name
    assert isinstance(d["files"], list)


def test_real_versus_generated_and_login_flags():
    flags = {i.name: (i.generated, i.needs_login) for i in data.list_datasets()}
    assert flags == {
        "ulb": (False, False),
        "paysim": (True, True),
        "sparkov": (True, True),
        "tabformer": (True, False),
        "amlworld": (True, True),
        "gen_fraud_graph": (True, False),
    }


def test_only_ulb_has_a_direct_download_link_and_it_is_pinned():
    linked = {i.name for i in data.list_datasets() if any(f.url for f in i.files)}
    assert linked == {"ulb"}
    f = data.get_info("ulb").files[0]
    assert f.name == "creditcard_1597.arff"
    assert f.sha256 == "fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a"
    assert f.size == 150_829_308


def test_ulb_note_carries_the_48_hour_caveat_and_the_folder_dataset_has_no_files():
    assert "48 hours" in data.get_info("ulb").note
    gfg = data.get_info("gen_fraud_graph")
    assert gfg.layout == "directory" and gfg.files == ()


def test_unknown_name_lists_the_known_ones():
    with pytest.raises(UnknownDataset, match="paysim"):
        data.get_info("nope")
    assert registry.list_datasets() == data.list_datasets()
