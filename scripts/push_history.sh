#!/usr/bin/env bash
# Push our history commit on top of whatever is on the branch now.
# If both sides changed the same round, ours (the newer forecast) is kept. A
# rebase that still fails is undone: one left half-way puts conflict markers
# in the state files, and every later pass then crashes (2026-12-30, 5 hours).
set -uo pipefail
for i in 1 2 3 4 5; do
  # in a rebase "theirs" is the commit being replayed, which is ours
  if git pull -q --rebase -X theirs; then
    git push -q && exit 0
  else
    git rebase --abort 2>/dev/null
  fi
  sleep $((i * ${RETRY_SLEEP:-5}))
done
exit 1
