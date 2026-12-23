#!/usr/bin/env bash
# Use a disposable build context. No local Git configuration, untracked files or logs.
set -euo pipefail
cd "$(dirname "$0")/../.."
revision=$(git rev-parse HEAD)
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
checkout=$context/checkout
git init -q "$checkout"
git -C "$checkout" fetch -q --depth 1 --no-tags "$PWD" "$revision"
git -C "$checkout" checkout -q --detach FETCH_HEAD
git -C "$checkout" remote add origin https://github.com/mesozoic-labs/mesozoic-labs.git
docker build --build-arg "REVISION=$revision" -f "$checkout/deploy/batch/Dockerfile" "$@" "$context"
