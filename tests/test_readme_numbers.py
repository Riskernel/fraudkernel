"""Guard: the README headline numbers must match notebook 01's stored output."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb"
SCENARIOS = {"app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"}


def _outputs_text():
    nb = json.loads(NOTEBOOK.read_text())
    texts = []
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            texts.append(
                "".join(out.get("text", []))
                + "".join(data.get("text/plain", []))
                + "".join(data.get("text/markdown", []))
            )
    return texts


def _headline_table():
    """First block of cell 6's wrapped table: {scenario: (auc honest, auc naive, recall honest, recall naive)}."""
    for text in _outputs_text():
        if "recall_at_budget" not in text:
            continue
        rows = [ln.split() for ln in text.splitlines() if ln.split()[:1] and ln.split()[0] in SCENARIOS]
        return {r[0]: tuple(float(v) for v in r[1:5]) for r in rows[:4]}
    raise AssertionError("notebook 01 headline table not found")


def _readme():
    return (ROOT / "README.md").read_text()


def test_readme_alt_text_matches_notebook():
    t = _headline_table()
    assert set(t) == SCENARIOS
    match = re.search(r"!\[(Same model[^\]]*)\]\(docs/assets/headline\.gif\)", _readme())
    assert match, "headline alt text not found"
    got = re.findall(r"\d\.\d+", match.group(1))
    app_auc_h, _, app_rec_h, _ = t["app_scam_mules"]
    _, _, cnp_rec_h, cnp_rec_n = t["cnp_card_testing"]
    want = [f"{v:.3f}" for v in (app_auc_h, app_rec_h, cnp_rec_h, cnp_rec_n)]
    assert got == want


def test_readme_caption_numbers_come_from_notebook():
    readme = _readme()
    start = readme.index("*Source: [notebook 01]")
    caption = readme[start : readme.index("*\n", start + 1)]
    t = _headline_table()
    app_auc_h, _, app_rec_h, _ = t["app_scam_mules"]
    cnp_auc_h, cnp_auc_n, cnp_rec_h, cnp_rec_n = t["cnp_card_testing"]
    for v in (app_auc_h, app_rec_h, cnp_auc_h, cnp_auc_n, cnp_rec_h, cnp_rec_n):
        assert f"{v:.3f}" in caption, f"{v:.3f} missing from caption"
    stored = "\n".join(_outputs_text())
    for num in re.findall(r"\d[\d,]*(?:\.\d+)?%?", caption):
        assert num in stored, f"caption number {num} not in notebook 01 stored output"
