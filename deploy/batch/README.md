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
