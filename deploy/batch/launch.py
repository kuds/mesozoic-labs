"""Plan or submit one anatomical PPO stage. Deployment values come from the operator's shell."""

import argparse
import json
import os
import re
import secrets
import subprocess
from dataclasses import dataclass

from environments.shared.species_names import species_ids
from notebook_support.sb3.session import TrainingConfig

from .recipe import normalize


@dataclass(frozen=True)
class Deployment:
    project: str
    region: str
    digest: str
    version: str

    def __post_init__(self):
        if not re.fullmatch("[a-z][a-z0-9-]{4,28}[a-z0-9]", self.project):
            raise ValueError("Set PROJECT_ID to a project ID")
        if not re.fullmatch("[a-z]+-[a-z]+[0-9]+", self.region):
            raise ValueError("Set REGION to a Compute Engine region")
        if not re.fullmatch("sha256:[0-9a-f]{64}", self.digest):
            raise ValueError("Set IMAGE_DIGEST to the published image digest")
        if not re.fullmatch("[1-9][0-9]*", self.version):
            raise ValueError("Set SECRET_VERSION to the authorized version number")

    @property
    def image(self):
        return f"{self.region}-docker.pkg.dev/{self.project}/meso-train/trainer@{self.digest}"

    @property
    def secret(self):
        return f"projects/{self.project}/secrets/meso-drive/versions/{self.version}"

    def gcloud(self, action, job_id, *args, data=None):
        return subprocess.check_output(
            [
                "gcloud",
                "batch",
                "jobs",
                action,
                job_id,
                "--location",
                self.region,
                "--project",
                self.project,
                "--format=json",
                *args,
            ],
            text=True,
            input=data,
        )


def job(deploy, species, seed, kind, run_id, *, behavior=None, trunk_from=None, resume=False):
    if species not in species_ids() or kind not in {"quick_test", "certify"} or not 0 <= seed < 2**32 - 1000:
        raise ValueError("Invalid species, seed or run kind")
    behavior, trunk_from = normalize(species, behavior, trunk_from)
    if behavior != "hold" and kind == "certify" and not trunk_from:
        raise ValueError("Certification needs a prerequisite run ID or auto")
    command = [
        "-m",
        "deploy.batch.worker",
        "--species",
        species,
        "--seed",
        str(seed),
        "--kind",
        kind,
        "--run-id",
        run_id,
        "--image",
        deploy.digest,
    ]
    # Keep the original command for Hold so a replacement can use its pinned image.
    if behavior != TrainingConfig.behavior:
        command.extend(["--behavior", behavior, "--trunk-from", trunk_from])
    if resume:
        command.append("--resume")
    task = {
        "runnables": [{"container": {"imageUri": deploy.image, "entrypoint": "python", "commands": command}}],
        "environment": {"secretVariables": {"MESO_DRIVE": deploy.secret}},
        "computeResource": {"cpuMilli": "4000", "memoryMib": "14000"},
        "maxRetryCount": 0,
        "maxRunDuration": "129600s",
    }
    return {
        "taskGroups": [{"taskCount": "1", "parallelism": "1", "taskSpec": task}],
        "allocationPolicy": {
            "instances": [
                {
                    "blockProjectSshKeys": True,
                    "policy": {"machineType": "e2-standard-4", "provisioningModel": "STANDARD"},
                }
            ],
            "serviceAccount": {"email": f"meso-batch@{deploy.project}.iam.gserviceaccount.com"},
        },
        "labels": {"species": species, "behavior": behavior, "seed": str(seed), "kind": kind, "run": run_id},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def _commands(spec):
    return spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]


def _trunk(spec):
    # Parent run IDs may exceed the length or character limits of Batch labels.
    command = _commands(spec)
    return command[command.index("--trunk-from") + 1] if "--trunk-from" in command else None


def replacement(deploy, previous):
    # A deterministic next ID lets Batch reject two replacements of the same job.
    if not re.fullmatch(r"meso-[0-9a-f]{20}-[0-9]{1,6}", previous):
        raise ValueError("Use the Batch job ID returned by this launcher")
    run_id, attempt = previous.rsplit("-", 1)
    old = json.loads(deploy.gcloud("describe", previous))
    if old["status"]["state"] not in {"FAILED", "CANCELLED"}:
        raise ValueError("Resume only a failed or cancelled job")
    labels = old["labels"]
    task = old["taskGroups"][0]["taskSpec"]
    secret = task["environment"]["secretVariables"]["MESO_DRIVE"]
    container = task["runnables"][0]["container"]
    if labels["run"] != run_id or container["imageUri"] != deploy.image or secret != deploy.secret:
        raise ValueError("Use the original deployment and secret version")
    spec = job(
        deploy,
        labels["species"],
        int(labels["seed"]),
        labels["kind"],
        run_id,
        behavior=labels.get("behavior"),
        trunk_from=_trunk(old),
        resume=True,
    )
    expected = _commands(spec)
    if container["commands"] not in (expected, expected[:-1]):
        raise ValueError("Previous worker command does not match its recipe")
    return f"{run_id}-{int(attempt) + 1}", spec


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("species", choices=species_ids(), nargs="?")
    parser.add_argument("--behavior", help="hold (default), locomote or follow_direction (follow)")
    parser.add_argument("--trunk-from", help="Prerequisite run ID or auto (default for later stages)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--resume", metavar="JOB_ID")
    parser.add_argument("--submit", action="store_true", help="Submit to Batch. Otherwise only print the plan.")
    args = parser.parse_args()
    controls = (args.species, args.seed, args.behavior, args.trunk_from)
    if args.resume and (args.quick_test or any(value is not None for value in controls)):
        parser.error("Resume uses the settings of the original job")
    if not args.resume and not args.species:
        parser.error("Select a species or use --resume")
    try:
        deploy = Deployment(
            os.environ["PROJECT_ID"],
            os.getenv("REGION", "us-central1"),
            os.environ["IMAGE_DIGEST"],
            os.environ["SECRET_VERSION"],
        )
        if args.resume:
            job_id, spec = replacement(deploy, args.resume)
        else:
            run_id = "meso-" + secrets.token_hex(10)
            job_id = run_id + "-0"
            seed = TrainingConfig.seed if args.seed is None else args.seed
            spec = job(
                deploy,
                args.species,
                seed,
                "quick_test" if args.quick_test else "certify",
                run_id,
                behavior=args.behavior,
                trunk_from=args.trunk_from,
            )
    except (IndexError, KeyError, ValueError) as exc:
        parser.error(f"Missing or invalid deployment setting or job metadata: {exc}")
    labels = spec["labels"]
    print(f"Job {job_id} · {labels['species']} · {labels['behavior']} · {labels['kind']} · seed {labels['seed']}")
    if (trunk := _trunk(spec)) is not None:
        print(f"Prerequisite run: {trunk or 'reuse disabled'}")
    if args.submit:
        deploy.gcloud("submit", job_id, "--config=-", data=json.dumps(spec))
        print("Submitted. Check the job status before resuming.")
    else:
        print("Preview only. One e2-standard-4, 36-hour limit, automatic retries off. Add --submit to launch.")


if __name__ == "__main__":
    main()
