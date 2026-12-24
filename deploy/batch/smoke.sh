#!/bin/sh
# Test the image offline. All generated files disappear with the container.
set -eu
revision=$(git rev-parse HEAD)
docker run --rm --network=none -i --entrypoint python "${1:?usage: smoke.sh IMAGE}" - "$revision" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

import mediapy as media
import torch
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import load_provenance
from environments.shared.species_registry import env_class

assert os.getuid() != 0
assert torch.version.cuda is None
for module in ("worker", "pack"):
    subprocess.run([sys.executable, "-m", f"deploy.batch.{module}", "--help"], check=True, stdout=subprocess.DEVNULL)
model = ModelId("velociraptor_mongoliensis", "anatomical")
subprocess.run([
    sys.executable, "-m", "environments.shared.train", "--species", model.species,
    "--embodiment", model.embodiment, "run", "--mode", "preflight", "--run-id", "smoke",
], check=True)
record = load_provenance(model.path(Path("logs")) / "ppo" / "smoke")
assert record["repository_commit"] == sys.argv[1]
assert record["repository_dirty"] is False

with env_class(model)(render_mode="rgb_array") as env:
    env.reset(seed=42)
    frame = env.render()
media.write_video("/tmp/smoke.mp4", [frame], fps=25)
assert media.read_video("/tmp/smoke.mp4").shape == (1, *frame.shape)
PY
