#!/usr/bin/env bash
# Usage: scripts/prepublish_check.sh [REV]   (default HEAD)
# Fails (exit 1) if the tree at REV or any commit reachable from it holds private
# data paths, images, API tokens or non-noreply emails. Matched tokens are never printed.
set -u
REV=${1:-HEAD}
git rev-parse --verify -q "$REV^{commit}" >/dev/null || { echo "prepublish: bad revision $REV" >&2; exit 2; }
bad=0
flag() { echo "PROBLEM: $*"; bad=1; }

# 1+2: every path in every reachable commit's tree (covers merge-only files; core.quotePath=false keeps non-ASCII names raw)
paths=$(git rev-list "$REV" | while read -r c; do git -c core.quotePath=false ls-tree -r --name-only "$c"; done | sort -u)
while IFS= read -r p; do
  [ -n "$p" ] && flag "private path in history: $p"
done < <(grep -E '^(data/(raw|gold|synth)/|preds/|models/|data/catalog\.csv$|data/splits\.json$)' <<<"$paths")
while IFS= read -r p; do
  [ -n "$p" ] && flag "image in history: $p"
done < <(grep -Ei '\.(jpe?g|png|webp)$' <<<"$paths")

commits=$(git rev-list "$REV")  # verified above, so this cannot fail
grep_all() { echo "$commits" | xargs -r -n 200 git grep -I "$@" 2>/dev/null; }

# 3: secrets, file and commit only (-l keeps the token out of the output)
while IFS= read -r hit; do
  flag "secret-like token in ${hit#*:} (commit ${hit%%:*})"
done < <(grep_all -l -E 'AIza[0-9A-Za-z_-]{35}|hf_[A-Za-z0-9]{30,}' | sort -u)

# 4: emails in files (font-licence contacts under assets/ are allowed) and in commit metadata
while IFS= read -r hit; do
  flag "email in file: ${hit}"
done < <(grep_all -o -E '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' \
  | grep -v -E ':assets/|@users\.noreply\.github\.com$' | sort -u)
while IFS= read -r e; do
  [ -n "$e" ] && flag "commit metadata email: $e"
done < <(git log "$REV" --format='%ae%n%ce' | sort -u | grep -v -E '@users\.noreply\.github\.com$')

[ "$bad" = 0 ] && echo "prepublish: ok"
exit "$bad"
