#!/usr/bin/env bash
# Copy the skills in .agents/skills/ into .claude/skills/.
#
# `npx skills update` updates only .agents/skills/, but Claude Code reads
# .claude/skills/. Run this after every update so the two copies stay the same:
#
#   npx skills update && bash scripts/sync-skills.sh
#
# Each skill folder in .claude/skills/ is replaced whole, so files removed
# upstream go too. Skills that exist only in .claude/skills/ are left alone;
# delete a skill removed from .agents/skills/ by hand.
set -euo pipefail

cd "$(dirname "$0")/.."
src=.agents/skills
dst=.claude/skills

if [ ! -d "$src" ]; then
  echo "sync-skills: $src not found; run from the repo or install the skills first" >&2
  exit 1
fi

mkdir -p "$dst"
for skill in "$src"/*/; do
  name=$(basename "$skill")
  rm -rf "${dst:?}/$name"
  cp -R "$skill" "$dst/$name"
  echo "synced $name"
done
