#!/usr/bin/env bash
set -eu

commit_sha="$1"
install_cmd="$2"

image_revision=$(git rev-parse HEAD)
git checkout --quiet --force "$commit_sha^"
git clean -fdx --quiet
# Reinstall only if dependency files changed from the image.
if ! git diff --quiet "$image_revision" HEAD -- pyproject.toml setup.py setup.cfg \
    'requirements*.txt' 'requirements/**' 'uv.lock' 'poetry.lock'; then
    bash -ec "$install_cmd"
fi

git restore --source="$commit_sha" --staged --worktree -- tests/
rm -rf .git
chown -R agent:agent .
chown -R root:root tests
chmod -R a-w tests
chown root:root .
chmod 1777 .
