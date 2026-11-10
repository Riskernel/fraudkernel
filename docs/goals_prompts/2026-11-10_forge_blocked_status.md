# forge-and-run blocked-run status (2026-11-10)

## 1. Blocked state and why

- State: `blocked_by_review`. The review is STALLED: identical findings survived a fix cycle. A human decision is needed.
- Repo: `/home/amir/Projects/fraudlab`. Baseline (preflight): `07802915204f4b6f53e6ca212b3055761ef76a6a`. Head: `da45dcfc1c2cabc68d5c4b57e7e1e03592f138ee`.
- Deploy: none. The repo is private (CLAUDE.md), has no deploy workflow (`.github/workflows` holds only gitleaks, lint, notebooks and tests), and its CLAUDE.md documents no live-verification method. So no live commit is recorded (`live_sha` is empty).
- Deploy interlock: `~/.claude/locks/review-blocked-fraudlab.json` marks this snapshot. Its Finish deploy removes it once a resumed run's review passes.

## 2. On local main but NOT deployed

Commits from `07802915204f4b6f53e6ca212b3055761ef76a6a..HEAD`, oldest first (20):

```
f5634f6 Add fraudlab.algogen: LLM client, cassettes, recipes R1 to R3, notebooks
722869d Add credit bust-out and refund abuse scenarios with a late-label anchor
026fbb8 Add fraudlab.viz shared chart style
164bf04 Add five case notebooks (016, 018, 020, 008/009, 004) on the shared chart style
8bd7c71 Skip viz and case-notebook tests when matplotlib is not installed
0f84251 Pin R3 scenario_prompt to the four scenarios the cassette was recorded with
bef7296 fraudlab audit, CLI (simulate/audit/recipes), eval windows/PR-AUC/calibration/bootstrap/queue, type hints and py.typed
6265b9a sparkov_proof: read generator output (pipe-delimited folder, split date and time columns) as well as Kaggle CSVs
3fb9e70 Numbers from one results JSON, seed-mean score table, README rewrite, brand guard, TRADEMARKS
ce72904 Add community files, CI matrix, wheel job, pyright and coverage config
388b3a2 Identity and docs: wordmark, social preview, shared tokens, full docs site with rendered notebooks and API reference
0cfd891 Merge main; brand-guard-safe tm in social preview; docs job installs llm and docs extras
a97527a Ignore and skip .cache so mkdocs-jupyter output no longer trips the brand guard
a6450ac Split SKIP_DIRS over several lines so ruff E501 passes
e4e582b Pin pymdown-extensions<12 in docs extra (mkdocstrings Highlight break)
992fc34 Merge branch 'worktree-wf_277af69d-c2c-9'
0cf5465 Drop duplicate [tool.pyright] table left by the audit-eval-cli merge
a06b02f Fix the integrated gate: brand guard, pyright on labels_as_of, pinned headline notebook
42fe522 Audit report takes its colours and fonts from the one palette; regenerate demo report
da45dcf Guard sparkov_proof against a half with no fraud; log the Sparkov proof and gate lessons
```

## 3. Open findings (verbatim from the review)

Intent gaps: none.

Spec gaps:

- Item 3 PROOF is missing. The brief says to run `fraudlab audit` on a Sparkov (CC0) file and save the HTML report plus a PNG screenshot. Neither `results/sparkov_audit.html` nor `results/sparkov_audit.png` exists, and no Sparkov audit output exists anywhere on disk (`/tmp/sparkov-out` and `/tmp/sparkov-out2` are empty). The repo's own `docs/lessons/sparkov-proof-lessons.md` (commit da45dcf) records that three fixers in a row ended with an empty diff, because the auto-mode classifier denied running the Sparkov generator's `datagen.py` 6 times and no Kaggle token exists. `results/audit_demo.html` and `.png` are simulator data, not Sparkov, so they do not satisfy the proof.

Blocking:

- `mkdocs.yml:6` (`copyright:`) plus 12 docs pages: the repo hard rule "every page links riskernel.com with the `?r=` referral token" is broken. I built the site with `mkdocs build --strict` at HEAD and grepped every page: 12 of 27 have no `riskernel.com/?r=gh-fraudlab` link. The 12 are scenarios, api, help_wanted_issues, glossary, quickstart, good_first_issues, roadmap, contributing, concepts, cases, design and evaluation. The site footer (the `copyright:` line) carries no Riskernel link, so any page whose body does not link it by hand fails. The README, the audit report, all 12 notebooks, index and algogen do carry the link.

Test gaps: none.

## 4. Resume path

next_action = `human_review_needed`. A fresh session should read this file instead of re-deriving the diagnosis from git. The Sparkov proof needs a Kaggle token or a permitted run of the generator (a human decision). The `?r=` link fix on the 12 pages is a small, mechanical change once that decision is made.
