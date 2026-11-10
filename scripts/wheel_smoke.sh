#!/usr/bin/env bash
# Build the wheel, install it in a fresh venv, and run the quickstart and `fraudlab audit` from it.
# Run from the repo root. Needs `python -m build` available (pip install build). Never uploads anything.
set -euo pipefail

ROOT="${FRAUDLAB_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT

cd "$ROOT"
rm -rf "$WORK/dist"
python -m build --wheel --outdir "$WORK/dist" .
python -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install --quiet "$WORK"/dist/fraudlab-*.whl

# From here on, run outside the source tree so the import cannot fall back to ./src.
cd "$WORK"
PY="$WORK/venv/bin/python"

echo "== quickstart"
"$PY" - <<'PYEOF'
import fraudlab
assert "site-packages" in fraudlab.__file__, fraudlab.__file__
events = fraudlab.make("cnp_card_testing", seed=0, n_events=20_000)
print(events.shape)
assert len(events) > 0
PYEOF

echo "== fraudlab audit"
"$PY" - <<'PYEOF'
import numpy as np
import fraudlab

e = fraudlab.make("cnp_card_testing", seed=0, n_events=20_000)
rng = np.random.default_rng(0)
out = e[["event_time", "label_time", "amount"]].copy()
out["is_fraud"] = e["is_fraud"].astype(int)
out["score"] = out["is_fraud"] * 0.8 + rng.random(len(out))  # a mediocre made-up score
out.to_csv("scores.csv", index=False)
PYEOF
"$WORK/venv/bin/fraudlab" --help | grep -E "simulate|audit|recipes" >/dev/null
"$WORK/venv/bin/fraudlab" audit scores.csv -o report.html
test -s report.html
grep -qi "<html" report.html
echo "wheel smoke test passed"
