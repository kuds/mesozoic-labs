"""Plan or submit one anatomical PPO behavior. Deployment values come from the operator's shell."""

import argparse
import json
import os
import re
import secrets
import subprocess
from dataclasses import dataclass

from environments.shared import swimmer_config
from environments.shared.constants import PUBLICATION_PANEL_EPISODES
from environments.shared.seed_plan import paired_panel_seeds, validate_panel_seeds
from notebook_support.sb3 import marine_training
from notebook_support.sb3.cli import add_behavior_argument, add_interval_arguments, add_swimmer_arguments
from notebook_support.sb3.session import TrainingConfig

from .recipe import SWIMMER_OPTIONS, batch_species, normalize, pack_runs, screen_config, staged_config, validate_bucket


@dataclass(frozen=True)
class Deployment:
    project: str
    region: str
    digest: str
    version: str | None = None
    bucket: str | None = None

    def __post_init__(self):
        if not re.fullmatch("[a-z][a-z0-9-]{4,28}[a-z0-9]", self.project):
            raise ValueError("Set PROJECT_ID to a project ID")
        if not re.fullmatch("[a-z]+-[a-z]+[0-9]+", self.region):
            raise ValueError("Set REGION to a Compute Engine region")
        if not re.fullmatch("sha256:[0-9a-f]{64}", self.digest):
            raise ValueError("Set IMAGE_DIGEST to the published image digest")
        if (self.bucket is None) == (self.version is None):
            raise ValueError("Set exactly one of GCS_BUCKET or SECRET_VERSION")
        if self.bucket is not None:
            validate_bucket(self.bucket)
        elif not re.fullmatch("[1-9][0-9]*", self.version or ""):
            raise ValueError("Set SECRET_VERSION to the authorized version number")

    @property
    def image(self):
        return f"{self.region}-docker.pkg.dev/{self.project}/meso-train/trainer@{self.digest}"

    @property
    def secret(self):
        return f"projects/{self.project}/secrets/meso-drive/versions/{self.version}"

    @property
    def environment(self):
        if self.bucket:
            return {"variables": {"GCS_BUCKET": self.bucket}}
        return {"secretVariables": {"MESO_DRIVE": self.secret}}

    @property
    def service_account(self):
        name = "meso-gcs-batch" if self.bucket else "meso-batch"
        account: dict[str, object] = {"email": f"{name}@{self.project}.iam.gserviceaccount.com"}
        if self.bucket:
            account["scopes"] = ["https://www.googleapis.com/auth/cloud-platform"]
        return account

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


def job(
    deploy,
    species,
    seed,
    kind,
    run_id,
    *,
    behavior=None,
    trunk_from=None,
    resume=False,
    final_only=False,
    swimmer_options=None,
    checkpoint_every=None,
    eval_freq=None,
):
    """Build one job. A sequence of seeds trains side by side on the same VM."""
    packed = not isinstance(seed, int)
    seeds = list(seed) if packed else [seed]
    swimmer = species in marine_training.SPECIES
    if swimmer and kind != "screen":
        raise ValueError("Swimmers use screens. For a quick test pass --total-timesteps 5120.")
    if not swimmer and (swimmer_options is not None or kind not in {"quick_test", "certify"}):
        raise ValueError("Screen options apply only to swimmers")
    if species not in batch_species() or any(not 0 <= value < 2**32 - 1000 for value in seeds):
        raise ValueError("Invalid species, seed or run kind")
    if packed:
        pack_runs(run_id, seeds)
        if swimmer:
            raise ValueError("Swimmer screens have no pass or fail. Submit their seeds separately.")
        if not deploy.bucket:
            raise ValueError("--seeds requires Cloud Storage")
    behavior, trunk_from = normalize(species, behavior, trunk_from, kind=kind)
    command = [
        "-m",
        "deploy.batch.pack" if packed else "deploy.batch.worker",
        "--species",
        species,
        "--seeds" if packed else "--seed",
        *map(str, seeds),
        "--kind",
        kind,
        "--run-id",
        run_id,
        "--image",
        deploy.digest,
    ]
    # Keep the original command for Hold so a replacement can use its pinned image.
    policy = {"machineType": "e2-standard-4", "provisioningModel": "STANDARD"}
    # Packed seeds can share physical cores. Allow each to run at half its usual speed.
    hours = 72 if packed else 36
    if swimmer:
        options = dict(swimmer_options or {})
        for key, value in (("checkpoint_every", checkpoint_every), ("eval_freq", eval_freq)):
            if value is not None:
                if key in options:
                    raise ValueError(f"Duplicate setting for {key}")
                options[key] = value
        config = screen_config(species, seed, behavior, options)
        command.extend(["--behavior", behavior, "--swimmer-options", json.dumps(options, sort_keys=True)])
        # Long swimming runs retain high-resolution traces and screen every saved PPO policy.
        if marine_training.timestep_budget(config) >= swimmer_config.hold_timesteps(species):
            hours = 96
            policy["bootDisk"] = {"type": "pd-balanced", "sizeGb": "100"}
    else:
        config = staged_config(species, kind, checkpoint_every, eval_freq)
        # Every certifying land chain includes Hold. Workers additionally check any larger command panels.
        if not config.quick_test:
            panels = paired_panel_seeds(PUBLICATION_PANEL_EPISODES)
            for value in seeds:
                validate_panel_seeds(value, config.n_envs, *panels, recovery=behavior == "recover")
        if behavior != TrainingConfig.behavior:
            command.extend(["--behavior", behavior, "--trunk-from", trunk_from])
        if checkpoint_every is not None and str(checkpoint_every).strip():
            command.extend(["--checkpoint-every", str(config.checkpoint_interval)])
        if config.eval_freq is not None:
            command.extend(["--eval-freq", str(config.eval_freq)])
    if final_only:
        if not deploy.bucket or resume:
            raise ValueError("--final-only requires a new Cloud Storage job")
        command.append("--final-only")
    if resume:
        command.append("--resume")
    task = {
        "runnables": [{"container": {"imageUri": deploy.image, "entrypoint": "python", "commands": command}}],
        "environment": deploy.environment,
        "computeResource": {"cpuMilli": "4000", "memoryMib": "14000"},
        "maxRetryCount": 0,
        "maxRunDuration": f"{hours * 3600}s",
    }
    return {
        "taskGroups": [{"taskCount": "1", "parallelism": "1", "taskSpec": task}],
        "allocationPolicy": {
            "instances": [{"blockProjectSshKeys": True, "policy": policy}],
            "serviceAccount": deploy.service_account,
        },
        "labels": {
            "species": species,
            "behavior": behavior,
            "seed": "-".join(map(str, seeds)),
            "kind": kind,
            "run": run_id,
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def _seed(labels):
    """Read back the single seed or the packed group from a job's label."""
    seeds = [int(value) for value in labels["seed"].split("-")]
    return seeds if len(seeds) > 1 else seeds[0]


def _commands(spec):
    return spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]


def _swimmer_options(spec):
    value = _option(spec, "--swimmer-options")
    return json.loads(value) if value is not None else None


def _option(spec, flag):
    command = _commands(spec)
    return command[command.index(flag) + 1] if flag in command else None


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
    container = task["runnables"][0]["container"]
    if "--final-only" in container["commands"]:
        raise ValueError("A final-only job has no recovery checkpoints")
    if (
        labels["run"] != run_id
        or container["imageUri"] != deploy.image
        or task["environment"] != deploy.environment
        or old["allocationPolicy"]["serviceAccount"]["email"] != deploy.service_account["email"]
    ):
        raise ValueError("Use the original deployment and bucket or Drive secret version")
    spec = job(
        deploy,
        labels["species"],
        _seed(labels),
        labels["kind"],
        run_id,
        behavior=labels.get("behavior"),
        trunk_from=_option(old, "--trunk-from"),
        swimmer_options=_swimmer_options(old),
        checkpoint_every=_option(old, "--checkpoint-every"),
        eval_freq=_option(old, "--eval-freq"),
        resume=True,
    )
    expected = _commands(spec)
    if container["entrypoint"] != "python" or container["commands"] not in (expected, expected[:-1]):
        raise ValueError("Previous worker command does not match its recipe")
    return f"{run_id}-{int(attempt) + 1}", spec


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("species", choices=batch_species(), nargs="?")
    add_behavior_argument(parser)
    parser.add_argument("--trunk-from", help="Prerequisite run ID or auto (default for later stages)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument(
        "--seeds", type=int, nargs="+", help="Train two or three land seeds side by side on one VM (Cloud Storage only)"
    )
    parser.add_argument("--quick-test", action="store_true", help="Short land curriculum")
    parser.add_argument("--total-timesteps", help="Swimmer training budget or zero to screen a checkpoint")
    add_interval_arguments(parser)
    parser.add_argument("--checkpoint-path", help="Published swimmer checkpoint relative to marine/<species>/")
    add_swimmer_arguments(parser)
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Upload only the finished run to GCS. Interrupted runs cannot resume.",
    )
    parser.add_argument("--resume", metavar="JOB_ID")
    parser.add_argument("--submit", action="store_true", help="Submit to Batch. Otherwise only print the plan.")
    args = parser.parse_args()
    options = {k: v for k, v in vars(args).items() if k in SWIMMER_OPTIONS and v is not None}
    controls = (args.species, args.seed, args.seeds, args.behavior, args.trunk_from, options or None)
    if args.resume and (args.quick_test or args.final_only or any(value is not None for value in controls)):
        parser.error("Resume uses the settings of the original job")
    if not args.resume and not args.species:
        parser.error("Select a species or use --resume")
    try:
        deploy = Deployment(
            os.environ["PROJECT_ID"],
            os.getenv("REGION", "us-central1"),
            os.environ["IMAGE_DIGEST"],
            version=os.getenv("SECRET_VERSION"),
            bucket=os.getenv("GCS_BUCKET"),
        )
        if args.resume:
            job_id, spec = replacement(deploy, args.resume)
        else:
            run_id = "meso-" + secrets.token_hex(10)
            job_id = run_id + "-0"
            seed = args.seeds or (TrainingConfig.seed if args.seed is None else args.seed)
            checkpoint_every = options.pop("checkpoint_every", None)
            eval_freq = options.pop("eval_freq", None)
            spec = job(
                deploy,
                args.species,
                seed,
                "quick_test" if args.quick_test else "screen" if args.species in marine_training.SPECIES else "certify",
                run_id,
                behavior=args.behavior,
                trunk_from=args.trunk_from,
                final_only=args.final_only,
                swimmer_options=options or None,
                checkpoint_every=checkpoint_every,
                eval_freq=eval_freq,
            )
    except (IndexError, KeyError, ValueError) as exc:
        parser.error(f"Missing or invalid deployment setting or job metadata: {exc}")
    labels = spec["labels"]
    seed = _seed(labels)
    packed = not isinstance(seed, int)
    title = f"seeds {' '.join(map(str, seed))}" if packed else f"seed {seed}"
    print(f"Job {job_id} · {labels['species']} · {labels['behavior']} · {labels['kind']} · {title}")
    if packed:
        print("Side by side on one VM · run IDs " + " ".join(pack_runs(labels["run"], seed).values()))
    task = spec["taskGroups"][0]["taskSpec"]
    hours = int(task["maxRunDuration"][:-1]) // 3600
    if labels["kind"] == "screen":
        config = screen_config(labels["species"], seed, labels["behavior"], _swimmer_options(spec))
        print(
            f"Experimental swimmer screen · {marine_training.timestep_budget(config):,} additional steps · "
            f"checkpoint interval {config.checkpoint_interval:,} · evaluation seeds {config.eval_seeds}"
        )
        if hours > 36:
            print("Long swimmer run · 100 GiB boot disk")
    else:
        config = staged_config(
            labels["species"], labels["kind"], _option(spec, "--checkpoint-every"), _option(spec, "--eval-freq")
        )
        evaluation = f"{config.eval_freq:,}" if config.eval_freq else "stage default"
        print(f"Checkpoint interval {config.checkpoint_interval:,} · evaluation interval {evaluation}")
    backend = "Cloud Storage" if deploy.bucket else "Google Drive"
    uploads = "final files only (no resume)" if args.final_only else "recovery checkpoints and final files"
    print(f"{backend} · {uploads}")
    if (trunk := _option(spec, "--trunk-from")) is not None:
        print(f"Prerequisite run: {trunk or 'reuse disabled'}")
    if args.submit:
        deploy.gcloud("submit", job_id, "--config=-", data=json.dumps(spec))
        print("Submitted. Check the job status in Batch.")
    else:
        print(f"Preview only. One e2-standard-4, {hours}-hour limit, automatic retries off. Add --submit to launch.")


if __name__ == "__main__":
    main()
