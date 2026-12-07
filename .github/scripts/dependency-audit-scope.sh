#!/usr/bin/env bash
set -euo pipefail

# The first parent of GitHub's PR merge commit is the base tested by this run.
changes=$(mktemp)
trap 'rm -f "$changes"' EXIT
git diff --no-renames --name-only -z HEAD^1 HEAD > "$changes"

ecosystem=''
while IFS= read -r -d '' path; do
  case "$path" in
    pyproject.toml|uv.lock) kind=python ;;
    website/giano-weather-vision/package.json|website/giano-weather-vision/bun.lock) kind=website ;;
    *) ecosystem=all; break ;;
  esac
  if [[ -n "$ecosystem" && "$ecosystem" != "$kind" ]]; then
    ecosystem=all
    break
  fi
  ecosystem=$kind
done < "$changes"
echo "ecosystem=${ecosystem:-all}" >> "$GITHUB_OUTPUT"
