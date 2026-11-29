#!/usr/bin/env bash
# Install the Wenbi agent skills into the user skill directories used by
# Codex/Pi, OpenCode, and Oh My Pi (OMP).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
skills=(
  wenbi-lecture-to-document
  wenbi-bilingual-translation
  wenbi-batch-processing
)
targets=(
  "$HOME/.agents/skills"
  "${XDG_CONFIG_HOME:-$HOME/.config}/opencode/skills"
  "$HOME/.omp/agent/skills"
)

for target in "${targets[@]}"; do
  mkdir -p "$target"
  for skill in "${skills[@]}"; do
    mkdir -p "$target/$skill"
    cp -R "$repo_root/.github/skills/$skill/." "$target/$skill/"
  done
  printf 'Installed Wenbi skills in %s\n' "$target"
done
