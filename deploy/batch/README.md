# CPU training with Docker

From the repository root, use Git and Docker with BuildKit. The build takes
the current commit, including its clean Git history at depth one. Commit your
changes before building. The image runs as UID 10001 and uses CPU PyTorch
and OSMesa for headless replays.

```sh
deploy/batch/build.sh -t meso-train:local
deploy/batch/smoke.sh meso-train:local
docker volume create meso-logs
docker run --rm -v meso-logs:/app/logs meso-train:local \
  --species velociraptor_mongoliensis --embodiment anatomical \
  run --behavior hold --run-kind quick_test
```

The smoke test runs offline and checks the commit, training preflight and video
encoding. For a private package proxy, pass the build script
`--secret id=ca_bundle,src=/path/to/combined-ca-bundle.crt` to trust its CA
only while installing packages.

The named volume keeps the [managed CLI](../../docs/SB3_TRAINING.md) run
after the container exits. Omit `--run-kind quick_test` for full training.
A failed training gate returns a nonzero status and preserves its evidence.

## One-time Google Cloud setup

Use a billed project and an authenticated Google Cloud CLI. Set `PROJECT_ID`
in your shell and optionally `REGION` (default `us-central1`). Keep account
settings, downloaded credentials and job configuration outside the checkout.
Check CPU quota and billing alerts in the selected project. One worker needs
four regional CPUs, a boot disk and outbound HTTPS for Google APIs.

As a project administrator, run `deploy/batch/setup.sh`. It enables APIs,
creates a private Docker repository, an empty secret and a worker service
account. It refuses unmarked resources with colliding names. On an IAM
propagation error, wait and repeat the command. The worker can report to
Batch, write logs, pull images from this repository and read this secret.

Only trusted operators should submit images or jobs. A job can use the worker's
Drive access. The publisher needs Artifact Registry Writer on this repository.
The submitter needs Batch Job Editor and Service Account User on the worker
account, plus Logs Viewer to read logs. The authorizer needs permission to
describe the project and add versions of the secret.

## Authorize personal Drive

1. In the same project, configure Google Auth Platform with the
   [drive.file scope](https://developers.google.com/workspace/drive/api/guides/api-specific-auth).
   Create a **Desktop app** OAuth client and download its JSON outside the repo.
   Create a key restricted to the Google Picker API. External apps in Testing
   need a test user and their Drive refresh tokens expire after seven days.
   Move to production and reauthorize before unattended use.
2. In private My Drive, create a recovery folder outside the logs tree.
   Check that `mesozoic-labs/logs/<species>/anatomical/` contains folders
   named `ppo_quick_test` and `ppo`. Create only missing folders.
3. On the computer with your browser, use Python 3.12 from the repository root.

```sh
python -m pip install -r deploy/batch/requirements.txt
python -m deploy.batch.authorize --client "$OAUTH_CLIENT_FILE" velociraptor_mongoliensis
```

Enter the Picker key at the hidden prompt, consent to Drive access and select
the requested folders. Verify the species and tree in each path. The tool
checks a fresh token, writes and reads random bytes, moves that probe between
the selected folders and trashes only the probe. It streams the refresh
credentials and folder mapping to a new Secret Manager version. Save the
version number for submission. To expand coverage, repeat with **all** desired
species IDs separated by spaces, selecting the same recovery folder. Keep the
previous secret version enabled until its jobs have finished.

## Recovery and publication

Each worker runs the managed session for one anatomical PPO behavior. The
training directory stays local. Between training steps, a synchronous observer
checks for a new intact policy and normalization pair. It also saves the final
pair before reporting. Full runs use the shared checkpoint default. The
quick test requests 50,000 steps per trained stage and saves every 10,000
steps. Each stage starts its own checkpoint counter.

The worker uploads changed files under their content hashes in a private
per-run recovery folder. A checksummed inventory written last makes the
snapshot available for recovery. It keeps two generations. Allow for the save
interval plus the next progress update and upload time when estimating lost
work. If backup fails after retries, the worker stops and the last verified
inventory remains usable. Resume only from a trusted private folder on a fresh
VM with the same image, run ID, seed, species, behavior and run kind.

After the trainer seals a bundle, the worker verifies it and stages the entire
run, including reports and media, outside the notebook search path. It moves
the verified folder to the selected run tree, then trashes redundant recovery
objects. Drive trash counts toward quota. Check your available space before
launching concurrent jobs. A failed gate archives evidence and exits nonzero.
If the last transfer failed after sealing, resume can finish publication without
retraining. A task interrupted before its first verified save needs a new ID.

## Submit one Batch job

Use an authenticated operator shell with the same project and region as setup.
Set `SECRET_VERSION` to the number printed by the authorization step. Publishing
builds the current commit for Linux AMD64, runs the offline smoke test, then
pushes to the private registry. Save the digest and version outside the repo
for recovery.

```sh
export REGION=${REGION:-us-central1}
gcloud auth configure-docker "$REGION-docker.pkg.dev"
IMAGE_DIGEST=$(deploy/batch/publish.sh) && export IMAGE_DIGEST
python -m deploy.batch.launch velociraptor_mongoliensis --quick-test
```

Add `--submit` to start a billable task. Record the job ID printed by that
invocation. New previews generate their own IDs. Each job uses one standard
`e2-standard-4` in the default network, with a 36-hour task limit and zero
automatic retries. It needs outbound internet access. Check the Batch job's
**Logs** for the run ID, digest, verified steps, transfer size and time,
training outcome and archive confirmation.

```sh
gcloud batch jobs describe "$JOB_ID" --project "$PROJECT_ID" --location "$REGION" --format='value(status.state)'
python -m deploy.batch.launch --resume "$JOB_ID"
```

Resume checks the previous job in Google Cloud even in preview. Use the
most recent failed or cancelled job ID with the original digest and secret
version. Confirm a backup exists and no archive was published. Add `--submit`
to start a fresh VM. The next job ID is fixed so concurrent attempts to
replace the same job collide. Keep the job records until recovery is complete.
A failed gate with an archived run is a result and needs no replacement.

## Train locomotion and follow direction

Full runs train one behavior per job. Hold is the default. After each
prerequisite certifies and finishes archiving, use its **run ID** from the
Drive folder or worker logs. The Batch job ID includes an extra attempt
suffix and is only used for `--resume`. Preview each job before adding
`--submit`.

```sh
python -m deploy.batch.launch velociraptor_mongoliensis --behavior hold
python -m deploy.batch.launch velociraptor_mongoliensis --behavior locomote --trunk-from "$HOLD_RUN_ID"
python -m deploy.batch.launch velociraptor_mongoliensis --behavior follow_direction --trunk-from "$LOCOMOTE_RUN_ID"
```

`--behavior` and `--trunk-from` correspond to the notebook's `BEHAVIOR` and
`ADVANCED["trunk_from"]`. The manifest also accepts `follow`. Keep the
original Hold run available when using a Locomotion run that reused it.
Omitting the parent uses `auto`. The [shared trainer](../../docs/SB3_TRAINING.md)
selects a compatible chain from private Batch archives and any selected Colab
runs for this species. It checks the gate, policy, normalization and lineage
before reuse. Quick tests and screens cannot supply certification parents.
A missing certified prerequisite stops a full run. As in Colab, a quick
test can train missing prerequisites in order. Use `--trunk-from ""` with
`--quick-test` to exercise the chain from scratch. A failed gate stops it.

Resume uses the parent recorded in `trunk_run.json`, even if a new candidate
has appeared. It continues the interrupted stage and preserves the original
target. Publishing a sealed result again after a transfer failure needs no
parent download.

## Use a Colab run as a prerequisite

Selecting a folder with `drive.file` does not grant access to its existing
files. Export each required Colab run once and select its ZIP in Google
Picker. Only use runs you trained and trust. The worker reads the ZIP and
leaves the original run in place.

In a fresh [training notebook](../../notebooks/sb3_training.ipynb) on
`main`, run setup, mount My Drive and add this cell. Set the species and
replace the example ID with the original Hold folder name.

```bash
%%bash
set -eu
cd /content/mesozoic-labs
git sparse-checkout add deploy/batch
species=velociraptor_mongoliensis
hold=20260102_030405
base=/content/drive/MyDrive/mesozoic-labs
tree="$base/logs/$species/anatomical/ppo"
python -m deploy.batch.colab "$tree/$hold" --output-dir "$base/batch-imports/$species"
```

For Follow Direction, include the Locomotion folder as another argument
if it came from Colab. Include its separate Hold run if that also came from
Colab. A Batch archive is already available through the authorized folder.
The helper verifies each manifest and copies only sealed evidence, up to
8 GiB per ZIP. Wait for Drive to finish syncing.

On the authorization computer, repeat [Drive authorization](#authorize-personal-drive)
with the printed `--colab-run` arguments. Select each ZIP alongside the usual
folders. Include all species and exports needed by the new secret version.

```sh
species=velociraptor_mongoliensis
hold=20260102_030405
python -m deploy.batch.authorize --client "$OAUTH_CLIENT_FILE" "$species" --colab-run "$species/$hold"
```

Use the new `SECRET_VERSION` and an image built with this feature. Launch
as above with `--behavior locomote --trunk-from "$hold"` or use `auto`.
Keep the ZIPs private and unchanged through any resumes. Each version pins
their Drive IDs and SHA-256 checksums. Duplicate run IDs are ambiguous.

Pinning limits which Batch checkpoints are downloaded. To count sibling
seeds, full runs also fetch small Batch records and each selected Colab ZIP
for this species. Select only the exports you need. Refresh the Drive summary
for runs that finish later.

## Prove recovery before scaling

For offline checks use a Python 3.12 training environment with
`.[train,viz,test]`, the project constraints and the Batch requirements.
Run `python -m pytest deploy/batch/tests`. Set `MESO_RECOVERY_DRILL=1`
to include a real PPO interruption and resume through an in-memory Drive.
It interrupts Hold during a Follow Direction quick test, checks the recorded
20,000-step checkpoint hash and remaining budget, then verifies a 30,000-step
save. It skips the baseline covered by the image smoke test and stops before
the training gate.

For the live pilot, use one species and a private My Drive destination.

1. Submit a quick test. Wait for the second verified snapshot in the Batch
   logs. Cancel that job with
   `gcloud batch jobs cancel "$JOB_ID" --project "$PROJECT_ID" --location "$REGION"`.
   Wait for `CANCELLED`, then submit the resume command above.
2. Check the replacement logs for the same run ID, restored step, remaining
   budget and a later verified save. Look for one archived folder under
   `ppo_quick_test`. A retry of an interrupted archive reuses matching files.
   Conflicting files stop publication.
3. In the [Colab notebook](../../docs/SB3_TRAINING.md), set the original
   species, anatomical Hold, `MODE="view"` and `REPORT_DIR` to the archived
   run. Check the summary, charts and replays. Run the
   [bundle audit](../../docs/RESULT_BUNDLES.md) and refresh the Drive summary
   from the full tree. Check that a failed gate still appears as failed.
4. For a full baseline, omit `--quick-test` and start a fresh job. Change
   just the species for another baseline. Use `--seed` for replicates.
   Compare throughput, elapsed time, peak RAM, transfer times, storage and
   actual charges before running two jobs together. Seven concurrent workers
   require at least 28 regional vCPUs. Budget alerts do not stop jobs.
