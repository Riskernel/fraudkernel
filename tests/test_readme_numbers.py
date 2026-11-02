"""Guard: the README headline alt text must match notebook 01's stored honest_time output."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"}


def _honest_columns():
    nb = json.loads((ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb").read_text())
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            text = "".join(out.get("text", [])) + "".join(out.get("data", {}).get("text/plain", []))
            if "recall_at_budget" not in text:
                continue
            rows = [ln.split() for ln in text.splitlines() if ln.split()[:1] and ln.split()[0] in SCENARIOS]
            # columns: scenario, auc honest, auc naive, recall honest, recall naive
            rows = rows[:4]  # first block of the wrapped table (auc, recall_at_budget)
            return [float(r[1]) for r in rows], [float(r[3]) for r in rows]
    raise AssertionError("notebook 01 headline table not found")


def test_readme_alt_text_matches_notebook():
    auc, rec = _honest_columns()
    assert len(auc) == 4 and len(rec) == 4
    match = re.search(r"!\[(Same model[^\]]*)\]\(docs/assets/headline\.gif\)", (ROOT / "README.md").read_text())
    assert match, "headline alt text not found"
    nums = [float(x) for x in re.findall(r"\d\.\d+", match.group(1))]
    assert nums == [round(min(auc), 2), round(max(auc), 2), round(min(rec), 2), round(max(rec), 2)]
