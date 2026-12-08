"""Build the Hugging Face and Kaggle dataset packages locally. Never uploads anything.

Usage: python scripts/package_datasets.py [--out dist/datasets] [--cards DIR] [--n-events 100000] [--seed 0]

Writes, under ``--out``:
  huggingface/   README.md (dataset card with YAML header), data/<scenario>.parquet, MANIFEST.json
  kaggle/        dataset-metadata.json, <scenario>.parquet, MANIFEST.json

The dataset cards are read from ``--cards`` (default: ``$FRAUDKERNEL_DATASET_CARDS`` or ``dist/cards``):
``hf-dataset-card.md`` and ``kaggle-dataset-card.md``.
Their internal "Status:" line is dropped from the packaged copy. The Kaggle id is a placeholder until the
owner account is known.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import fraudkernel
from fraudkernel.sim import SCENARIOS, make

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CARDS = Path(os.environ.get("FRAUDKERNEL_DATASET_CARDS") or (ROOT / "dist" / "cards"))
KAGGLE_ID = "OWNER/fraudkernel-synthetic-fraud-events"  # placeholder: set the Kaggle username at upload time


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _strip_status(card: str) -> str:
    return "\n".join(ln for ln in card.splitlines() if not ln.startswith("Status:")).replace("\n\n\n", "\n\n") + "\n"


def _kaggle_field(card: str, name: str) -> str:
    m = re.search(rf"^\*\*{name}:\*\*\s*(.+)$", card, flags=re.M)
    if not m:
        raise SystemExit(f"kaggle card has no **{name}:** line")
    return m.group(1).strip()


def build(out: Path, cards: Path, n_events: int, seed: int) -> dict:
    hf, kg = out / "huggingface", out / "kaggle"
    for d in (hf, kg):
        if d.exists():
            shutil.rmtree(d)
    (hf / "data").mkdir(parents=True)
    kg.mkdir(parents=True)

    files = []
    for scenario in SCENARIOS:
        df = make(scenario, seed=seed, n_events=n_events)
        path = hf / "data" / f"{scenario}.parquet"
        df.to_parquet(path, index=False)
        shutil.copyfile(path, kg / path.name)
        files.append(
            {
                "file": path.name,
                "scenario": scenario,
                "rows": len(df),
                "fraud_rate": round(float(df["is_fraud"].mean()), 6),
                "columns": list(df.columns),
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "generator": f"fraudkernel.make(scenario, seed={seed}, n_events={n_events})",
        "fraudkernel_version": fraudkernel.__version__,
        "fraudkernel_commit": _commit(),
        "license": "CC-BY-4.0",
        "files": files,
    }
    for d in (hf, kg):
        (d / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    hf_card = _strip_status((cards / "hf-dataset-card.md").read_text())
    (hf / "README.md").write_text(hf_card)

    kg_card = (cards / "kaggle-dataset-card.md").read_text()
    title, subtitle = _kaggle_field(kg_card, "Title"), _kaggle_field(kg_card, "Subtitle")
    if not 6 <= len(title) <= 50:
        raise SystemExit(f"Kaggle title must be 6 to 50 characters, got {len(title)}")
    if not 20 <= len(subtitle) <= 80:
        raise SystemExit(f"Kaggle subtitle must be 20 to 80 characters, got {len(subtitle)}")
    body = kg_card.split("## About this dataset", 1)[1]
    keywords = [t.strip() for t in _kaggle_field(kg_card, "Tags").split(",")]
    meta = {
        "title": title,
        "subtitle": subtitle,
        "id": KAGGLE_ID,
        "licenses": [{"name": "CC-BY-4.0"}],
        "keywords": keywords,
        "description": "## About this dataset" + body.rstrip() + "\n",
        "resources": [{"path": f["file"], "description": f"{f['scenario']}: {SCENARIOS[f['scenario']][0]}"} for f in files],
    }
    (kg / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Hugging Face and Kaggle dataset packages locally (no upload).")
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "datasets")
    ap.add_argument("--cards", type=Path, default=DEFAULT_CARDS)
    ap.add_argument("--n-events", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = build(a.out, a.cards, a.n_events, a.seed)
    for f in m["files"]:
        print(f"{f['file']:28s} rows={f['rows']:>7d} fraud_rate={f['fraud_rate']:.4f} sha256={f['sha256'][:12]}")
    print(f"packages in {a.out} (fraudkernel {m['fraudkernel_version']}, commit {m['fraudkernel_commit']})")


if __name__ == "__main__":
    main()
