# Sparkov proof and gate lessons

Internal log for fixers. Kept out of the public docs site by `exclude_docs: lessons/` in `mkdocs.yml`.

## 2026-11-10: Sparkov audit proof missing, full gate unconfirmed at 42fe522

**Defect signature.** The review kept finding that `results/sparkov_audit.html` and `.png` do not exist, and that no gate
receipt matched the head tree. Three fixer subagents in a row ended with an empty diff for the proof, and the re-run gate
was refused by `box-run` (exit 75, slots 3/3 busy, load 46 against a limit of 40).

**Proven root cause (instrument-first diagnosis, xhigh).**

1. The proof is not a code defect. `scripts/sparkov_proof.py` and its tests are ready for both the Kaggle layout and the
   generator's pipe-delimited folder layout. Every fixer cloned the Sparkov generator and tried to run `datagen.py`, and
   the auto-mode classifier denied the run each time as "[Code from External]" (6 denials across 3 fixers). The other
   source, the Kaggle CSV, needs a login: no `~/.kaggle` token exists and the API answers 404 without one. Only the main
   session may register settings, so the unblock is a scoped `autoMode.allow` entry added by the driver session, or a
   Kaggle token from Amir. A fixer subagent cannot close it. Mirrors on Hugging Face are re-uploads and break the rule
   "downloaded from source".
2. The generator reads dates with `strptime("%m-%d-%Y")` (`datagen_transaction.py:80`), so `01-01-2023 07-01-2023` works
   and `2023-01-01` fails in argparse.
3. `/tmp/fl-gate/gate.sh` ends with an echo loop and always exits 0, so `gate-receipt run` wrote PASS even when a step was
   refused. It also asked for five heavy `box-run` slots at once against three machine-wide slots, so under load all
   five waited 1200 s and were refused together. The older PASS receipt (key 7ad4177c281e) covers tree a06b02f, not
   42fe522. Running `pyright src` without `--pythonpath .venv/bin/python` gives about 35 false import errors.

**Check.** Run `~/.claude/bin/gate-receipt check gate` for the current tree before re-running anything, and
`ls results/sparkov_audit.html results/sparkov_audit.png`. If the proof files are missing, do not spawn another fixer:
the driver runs `/tmp/sparkov-venv/bin/python datagen.py -n 500 -seed 7 -config profiles/main_config.json 01-01-2023 07-01-2023 -o /tmp/sparkov-out3`
from `/tmp/sparkov-src`, once an `autoMode.allow` entry for that exact command is in place.
