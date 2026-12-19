#!/usr/bin/env bash
# Run as the project administrator. Secret values are supplied separately.
set -euo pipefail
: "${PROJECT_ID:?Set PROJECT_ID to a billed Google Cloud project}"
region=${REGION:-us-central1}
account="meso-batch@${PROJECT_ID}.iam.gserviceaccount.com"
member="serviceAccount:$account"
marker=meso-batch-training

cloud() {
    gcloud "$@" --project="$PROJECT_ID" --quiet --verbosity=error
}

# Only a missing resource allows creation. Never grant a pre-existing namesake access.
exists() {
    local expected=$1 result
    shift
    if result=$(cloud "$@" 2>&1); then
        if [[ $result != "$expected" ]]; then
            echo "Refusing to reuse a resource without the expected ownership marker or type." >&2
            exit 1
        fi
        return 0
    fi
    if [[ $result == *NOT_FOUND* ]]; then return 1; fi
    echo "$result" >&2
    exit 1
}

cloud services enable batch.googleapis.com compute.googleapis.com artifactregistry.googleapis.com \
    logging.googleapis.com secretmanager.googleapis.com iam.googleapis.com cloudresourcemanager.googleapis.com \
    drive.googleapis.com picker.googleapis.com

exists "$marker" iam service-accounts describe "$account" --format='value(description)' ||
    cloud iam service-accounts create meso-batch --description="$marker"

exists "$marker"$'\t'DOCKER artifacts repositories describe meso-train --location="$region" \
    --format='value(description,format)' ||
    cloud artifacts repositories create meso-train --location="$region" --repository-format=docker --description="$marker"

exists "$marker" secrets describe meso-drive --format='value(labels.managed_by)' ||
    cloud secrets create meso-drive --replication-policy=automatic --labels="managed_by=$marker"

# Bind the worker only after all three resources have been checked.
for role in roles/batch.agentReporter roles/logging.logWriter; do
    cloud projects add-iam-policy-binding "$PROJECT_ID" --member="$member" --role="$role" --condition=None --format=none
done
cloud artifacts repositories add-iam-policy-binding meso-train --location="$region" \
    --member="$member" --role=roles/artifactregistry.reader --condition=None --format=none
cloud secrets add-iam-policy-binding meso-drive \
    --member="$member" --role=roles/secretmanager.secretAccessor --condition=None --format=none
