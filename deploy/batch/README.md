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
A failed land training gate returns a nonzero status and preserves its evidence.
For swimming experiments, see [Run a swimmer](#run-a-swimmer).

## One-time Google Cloud setup

Use a billed project and an authenticated Google Cloud CLI. Set `PROJECT_ID`
in your shell and optionally `REGION` (default `us-central1`). Keep account
settings, downloaded credentials and job configuration outside the checkout.
Check CPU quota and billing alerts in the selected project. One worker needs
four regional CPUs, a boot disk and outbound HTTPS for Google APIs.

Choose one storage backend. Setup enables its APIs and creates a private
Docker repository and a worker account. It refuses unmarked resources with
colliding names. On an IAM propagation error, wait and repeat the command.
Only trusted operators should supply training files, images or jobs. Each
job has the worker's storage access and can load serialized policies.
The publisher needs Artifact Registry Writer on this repository.
The submitter needs Batch Job Editor and Service Account User on the worker
account, plus Logs Viewer to read logs.

### Cloud Storage

For unattended training, choose a globally unique name for a dedicated private
bucket. Use 3–63 lowercase letters, digits or hyphens. With `PROJECT_ID` set,
run as a project administrator from the repository root with Python 3.12.

```sh
unset SECRET_VERSION
export GCS_BUCKET=your-unique-bucket-name
deploy/batch/setup.sh
```

Setup checks the project, region, ownership label, uniform bucket access and
public access prevention on reuse. It grants the `meso-gcs-batch` worker
Object Viewer and Object Creator on the `mesozoic-labs/` managed folder.
Review any existing broader grants separately. The VM uses its service
account directly. No keys, Drive consent or secrets are needed.

### Authorize personal Drive

For Drive, unset `GCS_BUCKET` and run `deploy/batch/setup.sh` as a project
administrator. This sets up the `meso-batch` worker and an empty secret.
The authorizer needs permission to describe the project and add versions
of the secret.

1. In the same project, configure Google Auth Platform with the
   [drive.file scope](https://developers.google.com/workspace/drive/api/guides/api-specific-auth).
   Create a **Desktop app** OAuth client and download its JSON outside the repo.
   Create a key restricted to the Google Picker API. External apps in Testing
   need a test user and their Drive refresh tokens expire after seven days.
   Move to production and reauthorize before unattended use.
2. In private My Drive, create a recovery folder outside the logs tree.
   Check that `mesozoic-labs/logs/<species>/anatomical/` contains folders
   named `ppo_quick_test` and `ppo` for land species. For each swimmer create
   `mesozoic-labs/logs/marine/<species>/` with one folder per behavior
   (`hold`, `locomote`, `follow_direction`, `recover`). Create only missing folders.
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
training directory stays local. For land species, a synchronous observer
checks for a new intact policy and normalization pair. It also saves the final
pair before reporting. Each stage starts its own checkpoint counter.
The quick test requests 50,000 steps per trained stage and saves every
10,000 steps by default.

Use `--checkpoint-every 50000 --eval-freq 50000` in Batch or the managed CLI
to save and evaluate every 50,000 steps. In the notebook set
`CHECKPOINT_EVERY` and `EVAL_FREQ` to the same values. Land runs can use
independent intervals. Swimmers screen each save at the end of the PPO
update that crosses the threshold. For a fresh run at 50,000-step intervals,
the first such update ends at 51,200 steps. Leave both fields blank for the defaults.
Resuming a Batch job preserves its original intervals.

**Cloud Storage** mirrors the Colab run as individual files under
`gs://$GCS_BUCKET/mesozoic-labs/logs/<species>/anatomical/<tree>/<run_id>/`.
The tree is `ppo` for certification and `ppo_quick_test` for quick tests.
After reporting, each file uploads once in its original location, including
TensorBoard events, CSVs, videos and checkpoints. The worker verifies each
transfer and writes `publication/artifact_manifest.json` last. Only then can
other jobs discover the run. A retry reuses identical files and refuses conflicts.

During training, one compressed ZIP per save goes under
`mesozoic-labs/recovery/<species>/anatomical/<tree>/<run_id>/`.
Snapshots omit live TensorBoard events and retain earlier policy pairs for
reports, so they grow over time. One last ZIP preserves the finished files
before publication in case the VM stops mid-upload. If a recovery ZIP would
exceed 8 GiB compressed or expanded, the worker warns, keeps earlier backups
and tries again at the next save. An oversized finished run still uploads
file by file. If that transfer stops after writing files, use a fresh run ID.
On new buckets, only recovery objects become
eligible for deletion after 14 days. Soft delete can extend billed retention.
Setup leaves existing lifecycle rules unchanged.

Use `--final-only` for a short GCS job you can afford to restart. It skips
all recovery uploads. A lost VM or interrupted transfer requires a fresh run.

**Drive** uploads changed files by content hash and keeps two recovery
inventories. Publication moves the verified folder into the selected tree
and trashes redundant recovery objects. Drive trash counts toward quota.

On both backends a failed land gate preserves evidence and exits nonzero.
Complete runs must pass a fresh check of the report page, index and expected
media before publication, including on a sealed retry. A reporting failure
or backup transfer error stops the task. Resume from the last verified save,
or use a fresh run ID if the first save never completed.

## Count seeds after parallel runs

Each sealed run keeps the counts it saw during training. After a certification
run publishes, Batch checks the available sibling records again and writes
a separate JSON snapshot under `mesozoic-labs/replication/<species>/anatomical/ppo/`
in GCS or beside the run folders on Drive. Each stage counts distinct certified
training seeds of the same recipe. Failed gates and quick tests cannot add a seed.

The filename contains the number of runs scanned and a content hash. An older
worker can finish writing last. For a current GCS count, use an operator shell
with Application Default Credentials, the training dependencies and `GCS_BUCKET`.
Optionally list specific run IDs to limit the comparison to one experiment.

```sh
python -m deploy.batch.replication velociraptor_mongoliensis
python -m deploy.batch.replication velociraptor_mongoliensis "$RUN_A" "$RUN_B"
```

If the run was published but the recount failed, repeat the first command
with `--save` to save the full snapshot without rerunning training.

## Submit one Batch job

Use an authenticated operator shell with the same project and region as setup.
Keep `GCS_BUCKET` set for Cloud Storage. For Drive, export `SECRET_VERSION`
with the number printed by the authorization step. Publishing
builds the current commit for Linux AMD64, runs the offline smoke test, then
pushes to the private registry. Save the digest and storage settings outside the repo
for recovery.

```sh
export REGION=${REGION:-us-central1}
gcloud auth configure-docker "$REGION-docker.pkg.dev"
IMAGE_DIGEST=$(deploy/batch/publish.sh) && export IMAGE_DIGEST
python -m deploy.batch.launch velociraptor_mongoliensis --quick-test
```

Add `--submit` to start a billable task. Record the job ID printed by that
invocation. New previews generate their own IDs. Each job uses one standard
`e2-standard-4` in the default network with zero automatic retries. The task
limit is 36 hours, extended to 72 hours for
[packed seeds](#train-several-seeds-on-one-vm) and 96 hours for full swimmer
training. It needs outbound internet access. Check the Batch job's **Logs**
for the run ID, digest, verified steps, training outcome and publication
confirmation.

```sh
gcloud batch jobs describe "$JOB_ID" --project "$PROJECT_ID" --location "$REGION" --format='value(status.state)'
python -m deploy.batch.launch --resume "$JOB_ID"
```

Resume checks the previous job in Google Cloud even in preview. Use the
most recent failed or cancelled job ID with the original digest and bucket
or Drive secret version. Confirm a backup exists and no manifest was published.
Add `--submit`
to start a fresh VM. The next job ID is fixed so concurrent attempts to
replace the same job collide. Keep the job records until recovery is complete.
A failed gate with an archived run is a result and needs no replacement.

## Train several seeds on one VM

A worker trains on about one CPU, so one `e2-standard-4` can hold two or three
seeds of the same land recipe for the price of one VM. This is optional and
needs Cloud Storage. Without `--seeds`, each job still trains a single seed.

```sh
python -m deploy.batch.launch velociraptor_mongoliensis --seeds 42 43 44
python -m deploy.batch.launch velociraptor_mongoliensis --seeds 42 43 44 --submit
```

Every seed is a separate worker process with the same recipe as its own job.
It has its own logs, recovery points, gate and run ID: the job's run ID plus
`-s<seed>`. The preview lists them. Use these IDs for `--trunk-from`.
Log lines start with `[seed N]`. A failed or crashed seed leaves the others
running. The job ends with one line per seed and succeeds only if all pass.

`--resume` works on the whole job. Seeds with a published result are kept,
including failed gates. Unfinished seeds continue from their last verified
save, or start over if they had none. If every remaining seed failed its gate,
there is nothing to resume.

The three seeds count as replicates in the same way as separate jobs. See
[Count seeds after parallel runs](#count-seeds-after-parallel-runs).

Losing the VM interrupts all of its seeds. The vCPUs may also share physical
cores, so each seed can run slower than it would alone. The time limit is
72 hours to allow for that. Compare the steps per second and peak memory of a
packed `--quick-test` with a single one before starting full runs. Swimmer
screens have no pass or fail and cannot be packed.

## Run a swimmer

Both swimmers use the [same session as the notebook and CLI](../../examples/shared/SWIMMING.md).
Preview a short Hold run for each species. Add `--submit` to launch.

```sh
python -m deploy.batch.launch nanaimoteuthis_haggarti --total-timesteps 32768
python -m deploy.batch.launch keuppia_levante --total-timesteps 32768
```

Omit the budget for the species' full Hold recipe (11 million steps).
`--behavior locomote`, `follow_direction` and `recover` each default to 5,120
steps and can start from scratch. All four behaviors accept `--seed`,
`--checkpoint-every`, `--eval-seeds "9001 8006"`, `--eval-workers` and
`--record-forces` or `--no-record-forces`. Use `--total-timesteps 5120` for
one PPO update. The staged `--quick-test` and `--trunk-from` controls are
for land species.

To reuse a trusted Batch policy from the same species and storage backend,
give its path relative to `logs/marine/<species>/`. Zero steps evaluate
the policy alone. A positive budget adds training steps. Hold can also
initialize another behavior. The same task and plant checks run on the VM.
Use `--allow-plant-change` only for a deliberate comparison.

```sh
python -m deploy.batch.launch keuppia_levante --total-timesteps 0 \
  --checkpoint-path "hold/$RUN_ID/hold.zip"
python -m deploy.batch.launch keuppia_levante --behavior recover \
  --checkpoint-path "hold/$RUN_ID/checkpoints/hold-20480.zip"
```

During training each observed periodic backup contains just the latest
completed PPO archive. `--resume` continues from it with the remaining
budget. As in the notebook, the new segment reports its own training and
screens. `batch.json` records the original settings and completed steps
before recovery. `--checkpoint-every 0` disables intermediate saves and
screens. A sealed retry republishes the finished run without training.

Results go to `mesozoic-labs/logs/marine/<species>/<behavior>/<run_id>/`.
Read `reports/summary.md` for the leading policy and `screen.json` for
the final policy. Hold ranks 10-second trials and checks the selected policy
for 20 seconds in `reports/hold_gate_probe_endurance.txt`.
GCS publishes `reports/summary.json` last. A successful
job means the experiment and publication finished. Swimmer screens do
not certify land stages or enter certification counts.

At the default interval of 16,384 steps, full Hold produces 671 intermediate
screens plus the final one. Jobs at or above the full Hold budget request a
100 GiB balanced boot disk and a 96-hour limit. Check throughput, storage
growth and reporting time in a short run before committing to the full
budget. The 8 GiB GCS recovery limit also applies to finished swimmer runs.

## Train land Recover, Locomotion and Follow Direction

Full runs train one behavior per job. Hold is the default. After each
prerequisite certifies and finishes archiving, use its **run ID** from the
run folder or worker logs. The Batch job ID includes an extra attempt
suffix and is only used for `--resume`. Preview each job before adding
`--submit`.

```sh
python -m deploy.batch.launch velociraptor_mongoliensis --behavior hold
python -m deploy.batch.launch velociraptor_mongoliensis --behavior recover --trunk-from "$HOLD_RUN_ID"
python -m deploy.batch.launch velociraptor_mongoliensis --behavior locomote --trunk-from "$HOLD_RUN_ID"
python -m deploy.batch.launch velociraptor_mongoliensis --behavior follow_direction --trunk-from "$LOCOMOTE_RUN_ID"
```

Recover and Locomotion both start from a certified Hold. For Recover,
the managed trainer fixes the posture limits and tests the home pose
and a constant brace against the same pushes before training. A replacement
worker restores the same Hold, frozen comparison and any measured
`config/recovery_reference.json.gz` from the Recover stage. The original
Hold archive stays intact.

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

Export each trusted Colab prerequisite once. The worker reads the ZIP and
leaves the original run in place. Keep each run ID unique across imports
and Batch results.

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
Colab. Published Batch runs are already available on the same backend.
The helper verifies each manifest and copies only sealed evidence, up to
8 GiB per ZIP. Wait for Drive to finish syncing.

**Cloud Storage** users can copy each export from an authenticated shell
with access to the ZIP and permission to create objects. Set `EXPORT_DIR`
to the directory containing the ZIP.

```sh
species=velociraptor_mongoliensis
hold=20260102_030405
gcloud storage cp --no-clobber "$EXPORT_DIR/$hold.zip" \
  "gs://$GCS_BUCKET/mesozoic-labs/imports/$species/anatomical/ppo/$hold.zip"
```

**Drive** users should repeat [Drive authorization](#authorize-personal-drive)
with the printed `--colab-run` arguments. Select each ZIP alongside the usual
folders. Include all species and exports needed by the new secret version.

```sh
species=velociraptor_mongoliensis
hold=20260102_030405
python -m deploy.batch.authorize --client "$OAUTH_CLIENT_FILE" "$species" --colab-run "$species/$hold"
```

Use the new `SECRET_VERSION` for Drive. Each version pins the exports'
Drive IDs and SHA-256 checksums.

On either backend, use `--trunk-from "$hold"` with `--behavior recover`
or `--behavior locomote` to select this run. Use `auto` for automatic
selection. Keep the ZIPs private and unchanged through any resumes.
Pinning limits which Batch checkpoints are downloaded. To count sibling
seeds, full runs also fetch small Batch records and each available Colab ZIP
for this species. Import only the exports you need.

## Test interrupted job recovery before scaling

For offline checks use a Python 3.12 training environment with
`.[train,viz,test]`, the project constraints and the Batch requirements.
Run `python -m pytest deploy/batch/tests`. Set `MESO_RECOVERY_DRILL=1`
to exercise real PPO interruption and resume with in-memory Drive and GCS.
It interrupts Hold during a Follow Direction quick test, checks the recorded
20,000-step checkpoint hash and remaining budget, then verifies a 30,000-step
save. It skips the baseline covered by the image smoke test and stops before
the training gate.

For a live pilot, use one species and the default recovery settings.

1. Submit a quick test. Wait for the second verified snapshot in the Batch
   logs. Cancel that job with
   `gcloud batch jobs cancel "$JOB_ID" --project "$PROJECT_ID" --location "$REGION"`.
   Wait for `CANCELLED`, then submit the resume command above.
2. Check the replacement logs for the same run ID, restored step, remaining
   budget and a later verified save. Look for one archived folder under
   `ppo_quick_test`. A retry of an interrupted archive reuses matching files.
   Conflicting files stop publication.
3. For GCS, copy the complete run directory into the corresponding local or
   Drive logs tree first. In the [Colab notebook](../../docs/SB3_TRAINING.md), set the original
   species, anatomical Hold, `MODE="view"` and `REPORT_DIR` to the archived
   run. Check the summary, charts and replays. Run the
   [bundle audit](../../docs/RESULT_BUNDLES.md) and refresh the Drive summary
   from the full tree. Check that a failed gate still appears as failed.
4. For a full baseline, omit `--quick-test` and start a fresh job. Change
   just the species for another baseline. Use `--seed` for replicates.
   Compare throughput, elapsed time, peak RAM, transfer times, storage and
   actual charges before running two jobs together or packing seeds. Seven
   concurrent workers require at least 28 regional vCPUs. Budget alerts do
   not stop jobs.
