#!/usr/bin/env bash
# Developer Certificate of Origin check: every non-merge commit in BASE..HEAD carries a Signed-off-by line whose email is
# the commit's author or committer email. Commits by bots (Dependabot and similar) are skipped.
# Usage: scripts/check_dco.sh BASE [HEAD]      (HEAD defaults to the current commit)
# Exit 0 when every commit is signed off, 1 otherwise (the unsigned commits are listed), 2 on bad usage.
set -euo pipefail
base="${1:-}"
head="${2:-HEAD}"
[ -n "$base" ] || { echo "usage: check_dco.sh BASE [HEAD]" >&2; exit 2; }

bad=0
checked=0
while IFS= read -r commit; do
  [ -n "$commit" ] || continue
  author_name="$(git log -1 --format='%an' "$commit")"
  case "$author_name" in *"[bot]") continue ;; esac
  author_email="$(git log -1 --format='%ae' "$commit" | tr '[:upper:]' '[:lower:]')"
  committer_email="$(git log -1 --format='%ce' "$commit" | tr '[:upper:]' '[:lower:]')"
  checked=$((checked + 1))
  ok=0
  while IFS= read -r email; do
    email="$(printf '%s' "$email" | tr '[:upper:]' '[:lower:]')"
    if [ "$email" = "$author_email" ] || [ "$email" = "$committer_email" ]; then ok=1; fi
  done < <(git log -1 --format='%B' "$commit" | sed -nE 's/^Signed-off-by: .+ <([^<>[:space:]]+@[^<>[:space:]]+)>[[:space:]]*$/\1/p')
  if [ "$ok" -eq 0 ]; then
    echo "missing or mismatched Signed-off-by: $(git log -1 --format='%h %s' "$commit")"
    bad=1
  fi
done < <(git rev-list --no-merges "$base..$head")

if [ "$bad" -eq 0 ]; then
  echo "DCO: PASS ($checked commits signed off)"
else
  echo "DCO: FAIL. Add the line with 'git commit --amend -s' (last commit) or 'git rebase --signoff $base' (a branch), then push again."
  exit 1
fi
