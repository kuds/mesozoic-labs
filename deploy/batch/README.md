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

Each worker runs the managed session for a single anatomical PPO Hold. The
training directory stays local. Between training steps, a synchronous observer
checks for a new intact policy and normalization pair. It also saves the final
pair before reporting. Full runs use the shared checkpoint default. The
50,000-step quick test saves every 10,000 steps to exercise recovery.

The worker uploads changed files under their content hashes in a private
per-run recovery folder. A checksummed inventory written last makes the
snapshot available for recovery. It keeps two generations. Allow for the save
interval plus the next progress update and upload time when estimating lost
work. If backup fails after retries, the worker stops and the last verified
inventory remains usable. Resume only from a trusted private folder on a fresh
VM with the same image, run ID, seed, species and run kind.

After the trainer seals a bundle, the worker verifies it and stages the entire
run, including reports and media, outside the notebook search path. It moves
the verified folder to the selected run tree, then trashes redundant recovery
objects. Drive trash counts toward quota. Check your available space before
launching concurrent jobs. A failed gate archives evidence and exits nonzero.
If the last transfer failed after sealing, resume can finish publication without
retraining. A task interrupted before its first verified save needs a new ID.
