#!/usr/bin/env bash
# Capture stdout as IMAGE_DIGEST. Authenticate Docker with Artifact Registry first.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PROJECT_ID:?Set PROJECT_ID to the destination project}"
region=${REGION:-us-central1}
if [[ ! $region =~ ^[a-z][a-z0-9-]*[0-9]$ || ! $PROJECT_ID =~ ^[a-z][a-z0-9-]*[a-z0-9]$ ]]; then
    echo "Invalid REGION or PROJECT_ID" >&2
    exit 1
fi
revision=$(git rev-parse HEAD)
image="$region-docker.pkg.dev/$PROJECT_ID/meso-train/trainer:$revision"
deploy/batch/build.sh --platform linux/amd64 --load -t "$image" >&2
deploy/batch/smoke.sh "$image" >&2

# Read the manifest digest returned by this push, even if another publisher retags the image.
digest=$(docker push "$image" | awk -v tag="$revision:" '
    { print >> "/dev/stderr" }
    $1 == tag && $2 == "digest:" { print $3 }
')
if [[ ! $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "Docker did not report one manifest digest" >&2
    exit 1
fi
printf '%s\n' "$digest"
