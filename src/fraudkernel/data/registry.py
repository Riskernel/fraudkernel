"""The dataset registry: what each open dataset is, where it comes from, its licence and how to get it.

Only datasets whose licence allows commercial use are listed. Nothing here is downloaded at import time and no dataset
bytes live in this repository. A SHA-256 is pinned only where the file was downloaded and hashed (or the publisher states
the hash); every other file carries ``sha256=None`` and reports "unpinned".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from fraudkernel.data.errors import UnknownDataset

_KAGGLE_STEPS = (
    "1. Sign in to Kaggle (a free account is enough) and open {url}\n"
    "2. Download the dataset and unzip it.\n"
    "3. Run: fraudkernel data fetch {name} --path <the unzipped file>\n"
    "   or copy the file to {{cache_dir}}/{name}/{file} and run: fraudkernel data fetch {name}"
)


@dataclass(frozen=True)
class FileInfo:
    """One file of a dataset. ``url`` is a direct, login-free https link or None."""

    name: str
    sha256: str | None = None
    size: int | None = None
    url: str | None = None


@dataclass(frozen=True)
class DatasetInfo:
    """Static facts about one dataset. ``files[0]`` is the file the loader reads by default."""

    name: str
    title: str
    source_url: str
    licence: str
    citation: str
    generated: bool
    needs_login: bool
    files: tuple[FileInfo, ...]
    manual_download: str
    layout: Literal["file", "directory"] = "file"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dict (the ``manual_download`` text keeps its ``{cache_dir}`` placeholder)."""
        d = asdict(self)
        d["files"] = [asdict(f) for f in self.files]
        return d


ULB_ARFF = FileInfo(
    name="creditcard_1597.arff",
    # Pinned from a complete download of this URL on 2026-11-30 (no login): 150,829,308 bytes, 284,807 data rows
    # (284,315 of class 0 and 492 of class 1), the row count the publisher states.
    sha256="fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a",
    size=150_829_308,
    url="https://openml.org/data/v1/download/1673544/creditcard.arff",
)

_REGISTRY: dict[str, DatasetInfo] = {
    "ulb": DatasetInfo(
        name="ulb",
        title="ULB credit card fraud (European cardholders, two days)",
        source_url="https://www.openml.org/d/1597",
        licence="ODbL 1.0 (database) and DbCL 1.0 (contents), as stated on the Kaggle dataset page",
        citation=(
            "Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). Calibrating Probability with Undersampling "
            "for Unbalanced Classification. IEEE Symposium Series on Computational Intelligence."
        ),
        generated=False,
        needs_login=False,
        files=(
            ULB_ARFF,
            FileInfo(name="creditcard.csv"),
        ),
        manual_download=(
            "The OpenML copy downloads without a login. If you already have the Kaggle copy "
            "(https://www.kaggle.com/mlg-ulb/creditcardfraud), run: fraudkernel data fetch ulb --path <creditcard.csv>"
        ),
        note="Covers 48 hours, so it supports the 48-hour trap demonstration but not a ranked comparison.",
    ),
    "paysim": DatasetInfo(
        name="paysim",
        title="PaySim synthetic mobile-money transactions",
        source_url="https://www.kaggle.com/datasets/ealaxi/paysim1",
        licence="CC BY-SA 4.0 (as stated on the Kaggle dataset page)",
        citation=(
            "Lopez-Rojas, E. A., Elmir, A., Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud "
            "detection. 28th European Modeling and Simulation Symposium."
        ),
        generated=True,
        needs_login=True,
        files=(FileInfo(name="PS_20174392719_1491204439457_log.csv"),),
        manual_download=_KAGGLE_STEPS.format(
            url="https://www.kaggle.com/datasets/ealaxi/paysim1", name="paysim", file="PS_20174392719_1491204439457_log.csv"
        ),
    ),
    "sparkov": DatasetInfo(
        name="sparkov",
        title="Sparkov simulated credit card transactions",
        source_url="https://www.kaggle.com/datasets/kartik2112/fraud-detection",
        licence="CC0 1.0 (as stated on the Kaggle dataset page); the generator is on GitHub",
        citation="Harris, B. Sparkov Data Generation (software). https://github.com/namebrandon/Sparkov_Data_Generation",
        generated=True,
        needs_login=True,
        files=(FileInfo(name="fraudTrain.csv"), FileInfo(name="fraudTest.csv")),
        manual_download=_KAGGLE_STEPS.format(
            url="https://www.kaggle.com/datasets/kartik2112/fraud-detection", name="sparkov", file="fraudTrain.csv"
        )
        + "\n   You can also point --path at a folder written by the Sparkov generator.",
    ),
    "tabformer": DatasetInfo(
        name="tabformer",
        title="IBM TabFormer synthetic credit card transactions",
        source_url="https://github.com/IBM/TabFormer",
        licence="CDLA-Sharing-1.0 (as stated by the publisher)",
        citation=(
            "Padhi, I., et al. (2021). Tabular Transformers for Modeling Multivariate Time Series. ICASSP 2021. arXiv:2011.01843."
        ),
        generated=True,
        needs_login=False,
        files=(FileInfo(name="card_transaction.v1.csv"),),
        manual_download=(
            "The publisher shares the data through a web page, not a stable direct link, so it is not downloaded here.\n"
            "1. Open https://github.com/IBM/TabFormer and follow its link to the data (a Kaggle copy also exists: "
            "https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions, login needed).\n"
            "2. Unpack card_transaction.v1.csv (the file is large; use nrows when loading).\n"
            "3. Run: fraudkernel data fetch tabformer --path <card_transaction.v1.csv>\n"
            "   or copy it to {cache_dir}/tabformer/card_transaction.v1.csv"
        ),
    ),
    "amlworld": DatasetInfo(
        name="amlworld",
        title="AMLworld (IBM) synthetic anti-money-laundering transactions",
        source_url="https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
        licence="CDLA-Sharing-1.0 (as stated on the Kaggle dataset page)",
        citation=(
            "Altman, E., et al. (2023). Realistic Synthetic Financial Transactions for Anti-Money Laundering Models. "
            "NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.16424."
        ),
        generated=True,
        needs_login=True,
        files=(FileInfo(name="HI-Small_Trans.csv"),),
        manual_download=_KAGGLE_STEPS.format(
            url="https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
            name="amlworld",
            file="HI-Small_Trans.csv",
        )
        + "\n   The other *_Trans.csv files of the set (larger sizes) load the same way via --path.",
    ),
    "gen_fraud_graph": DatasetInfo(
        name="gen_fraud_graph",
        title="gen-fraud-graph synthetic account graph with laundering rings",
        source_url="https://github.com/SantanderAI/gen-fraud-graph",
        licence="Apache-2.0 (the generator; its output is synthetic)",
        citation="SantanderAI. gen-fraud-graph (software). https://github.com/SantanderAI/gen-fraud-graph",
        generated=True,
        needs_login=False,
        files=(),
        layout="directory",
        manual_download=(
            "There is no download: you run the generator yourself.\n"
            "1. git clone https://github.com/SantanderAI/gen-fraud-graph and install it from source.\n"
            "2. Run: gen-fraud-graph --scale 0.0001 --provider fake --output ./gfg_data\n"
            "3. Run: fraudkernel data fetch gen_fraud_graph --path ./gfg_data\n"
            "   or copy the output folder to {cache_dir}/gen_fraud_graph"
        ),
    ),
}


def list_datasets() -> list[DatasetInfo]:
    """Every registered dataset, in registry order."""
    return list(_REGISTRY.values())


def get_info(name: str) -> DatasetInfo:
    """The registry entry for ``name``; raises :class:`UnknownDataset`."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownDataset(f"unknown dataset {name!r}; known: {', '.join(_REGISTRY)}") from None
