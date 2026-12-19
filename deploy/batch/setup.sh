#!/usr/bin/env bash
# Run as the project administrator. Secret values are supplied separately.
set -euo pipefail
: "${PROJECT_ID:?Set PROJECT_ID to a billed Google Cloud project}"
region=${REGION:-us-central1}
worker=meso-batch
bucket=
apis=(secretmanager.googleapis.com drive.googleapis.com picker.googleapis.com)
if [[ ${GCS_BUCKET+x} ]]; then
    if [[ ${SECRET_VERSION+x} ]]; then
        echo "Unset SECRET_VERSION when using GCS_BUCKET." >&2
        exit 1
    fi
    (cd "$(dirname "${BASH_SOURCE[0]}")/../.." &&
        python3 -c 'import sys; from deploy.batch.recipe import validate_bucket; validate_bucket(sys.argv[1])' "$GCS_BUCKET")
    worker=meso-gcs-batch
    apis=(storage.googleapis.com)
    bucket="gs://$GCS_BUCKET"
fi
account="$worker@${PROJECT_ID}.iam.gserviceaccount.com"
member="serviceAccount:$account"
marker=meso-batch-training
tmp=$(mktemp -d)
trap 'rm -f "$tmp/diagnostics" "$tmp/lifecycle.json"; rmdir "$tmp"' EXIT

cloud() {
    gcloud "$@" --project="$PROJECT_ID" --quiet --verbosity=error
}

# Only a missing resource allows creation. Never grant a pre-existing namesake access.
exists() {
    local expected=$1 result
    shift
    # Artifact Registry prints repository size and encryption to stderr even on success.
    if result=$(cloud "$@" 2>"$tmp/diagnostics"); then
        if [[ $result != "$expected" ]]; then
            echo "Refusing to reuse a resource without the expected ownership marker or type." >&2
            exit 1
        fi
        return 0
    fi
    result+=$(<"$tmp/diagnostics")
    if [[ $result == *NOT_FOUND* || $result == *"not found: 404."* || $result == *"HTTPError 404:"* ]]; then
        return 1
    fi
    echo "$result" >&2
    exit 1
}

cloud services enable batch.googleapis.com compute.googleapis.com artifactregistry.googleapis.com \
    logging.googleapis.com iam.googleapis.com cloudresourcemanager.googleapis.com "${apis[@]}"

exists "$marker" iam service-accounts describe "$account" --format='value(description)' ||
    cloud iam service-accounts create "$worker" --description="$marker"

exists "$marker"$'\t'DOCKER artifacts repositories describe meso-train --location="$region" \
    --format='value(description,format)' ||
    cloud artifacts repositories create meso-train --location="$region" --repository-format=docker --description="$marker"

if [[ -n $bucket ]]; then
    # Bucket names are global. Check the owner project as well as the label and privacy settings.
    prefix=mesozoic-labs/
    folder="$bucket/$prefix"
    number=$(cloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
    expected=$(printf '%s\t%s\t%s\tTrue\tenforced' "$marker" "$number" "$region")
    fields='labels.managed_by,projectNumber,location.lower()'
    fields+=',iamConfiguration.uniformBucketLevelAccess.enabled,iamConfiguration.publicAccessPrevention'
    if ! exists "$expected" storage buckets describe "$bucket" --raw --format="value($fields)"; then
        lifecycle="$tmp/lifecycle.json"
        printf '{"rule":[{"action":{"type":"Delete"},"condition":{"age":14,"matchesPrefix":["%srecovery/"]}}]}\n' \
            "$prefix" > "$lifecycle"
        cloud storage buckets create "$bucket" --location="$region" --labels="managed_by=$marker" \
            --uniform-bucket-level-access --public-access-prevention --lifecycle-file="$lifecycle"
    fi
    exists "$prefix" storage managed-folders describe "$folder" --raw --format='value(name)' ||
        cloud storage managed-folders create "$folder"
else
    exists "$marker" secrets describe meso-drive --format='value(labels.managed_by)' ||
        cloud secrets create meso-drive --replication-policy=automatic --labels="managed_by=$marker"
fi

# Bind the worker only after all resources have been checked.
for role in roles/batch.agentReporter roles/logging.logWriter; do
    cloud projects add-iam-policy-binding "$PROJECT_ID" --member="$member" --role="$role" --condition=None --format=none
done
cloud artifacts repositories add-iam-policy-binding meso-train --location="$region" \
    --member="$member" --role=roles/artifactregistry.reader --condition=None --format=none
if [[ -n $bucket ]]; then
    for role in roles/storage.objectCreator roles/storage.objectViewer; do
        cloud storage managed-folders add-iam-policy-binding "$folder" --member="$member" --role="$role" --format=none
    done
else
    cloud secrets add-iam-policy-binding meso-drive \
        --member="$member" --role=roles/secretmanager.secretAccessor --condition=None --format=none
fi
