"""Authorize an operator's My Drive once and test the worker credentials."""

import argparse
import json
import os
import re
import secrets
import subprocess
from getpass import getpass
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaInMemoryUpload

from notebook_support.sb3 import marine_training

from .picker import ZIP_TYPES, choose_items
from .recipe import MAX_ARCHIVE_BYTES, batch_species, destination, valid_run_name

SCOPES = ["https://www.googleapis.com/auth/drive.file"]
FOLDER = "application/vnd.google-apps.folder"


def connect(config):
    # Only the refresh credential goes to the worker. Always test a fresh access token.
    creds = Credentials(None, token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES, **config["oauth"])
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds, cache_discovery=False).files()


def _private_item(files, file_id, label, extra_fields):
    fields = f"name,mimeType,trashed,ownedByMe,shared,driveId,{extra_fields}"
    item = files.get(fileId=file_id, fields=fields).execute(num_retries=4)
    if (
        item.get("driveId")
        or item.get("ownedByMe") is not True
        or item.get("shared") is not False
        or item.get("trashed") is not False
    ):
        raise ValueError(f"Choose a private item in your own My Drive for {label}")
    return item


def check_folder(files, folder_id, label):
    folder = _private_item(files, folder_id, label, "capabilities(canAddChildren)")
    if folder["mimeType"] != FOLDER or not folder["capabilities"]["canAddChildren"]:
        raise ValueError(f"A writable folder is required for {label}")
    if label != "recovery" and folder["name"] != Path(label).name:
        raise ValueError(f"Choose the matching run tree for {label}")


def check_colab_file(files, file_id, run_id):
    name = f"{run_id}.zip"
    item = _private_item(files, file_id, name, "size,sha256Checksum")
    digest = item.get("sha256Checksum") or ""
    if (
        item.get("name") != name
        or item.get("mimeType") not in ZIP_TYPES
        or not 0 < int(item.get("size") or 0) <= MAX_ARCHIVE_BYTES
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError(f"Choose the verified Colab export named {name}")
    return digest


def verify(files, targets):
    for label, folder_id in targets.items():
        check_folder(files, folder_id, label)
    # Test server-side moves using only a new disposable object.
    payload = secrets.token_bytes(32)
    current = targets["recovery"]
    probe = files.create(
        body={"name": "meso-probe-" + secrets.token_hex(8), "parents": [current]},
        media_body=MediaInMemoryUpload(payload),
        fields="id",
    ).execute()["id"]
    try:
        if files.get_media(fileId=probe).execute() != payload:
            raise ValueError("Drive probe did not round-trip")
        for folder in targets.values():
            if folder != current:
                files.update(fileId=probe, addParents=folder, removeParents=current, body={}).execute()
                current = folder
    finally:
        files.update(fileId=probe, body={"trashed": True}).execute()


def _selection(creds, key, app_id, species, exports):
    names = ["recovery"]
    for name in dict.fromkeys(species):
        if name in marine_training.SPECIES:
            names.extend(destination(name, "screen", behavior) for behavior in marine_training.BEHAVIORS)
        else:
            names.extend(destination(name, kind) for kind in ("quick_test", "certify"))
    selected = choose_items(creds.token, key, app_id, [*names, *exports])
    targets = {name: selected[name] for name in names}
    config = {
        "targets": targets,
        "oauth": {
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token,
        },
    }
    files = connect(config)
    if exports:
        runs = {}
        for label, (tree, run_id) in exports.items():
            file_id = selected[label]
            digest = check_colab_file(files, file_id, run_id)
            runs.setdefault(targets[tree], {})[run_id] = {"id": file_id, "sha256": digest}
        config["colab_runs"] = runs
    verify(files, targets)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=batch_species(), nargs="+")
    parser.add_argument("--client", required=True, type=Path, help="Desktop OAuth JSON outside the checkout")
    parser.add_argument(
        "--colab-run",
        action="append",
        default=[],
        metavar="SPECIES/RUN_ID",
        help="Select this Colab prerequisite ZIP in Drive. Repeat for each run.",
    )
    args = parser.parse_args()
    exports = {}
    for spec in args.colab_run:
        species, _, run_id = spec.partition("/")
        label = f"{spec}.zip"
        if (
            species in marine_training.SPECIES
            or species not in args.species
            or not valid_run_name(run_id)
            or label in exports
        ):
            parser.error("Use distinct --colab-run SPECIES/RUN_ID values for the selected species")
        exports[label] = (destination(species, "certify"), run_id)
    project = os.environ["PROJECT_ID"]
    if args.client.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Keep the OAuth client outside the repository")
    app_id = subprocess.check_output(
        ["gcloud", "projects", "describe", project, "--format=value(projectNumber)"], text=True
    ).strip()
    client = json.loads(args.client.read_text())
    if client["installed"]["project_id"] != project:
        parser.error("The OAuth client must belong to PROJECT_ID")
    flow = InstalledAppFlow.from_client_config(client, SCOPES, autogenerate_code_verifier=True)
    key = getpass("Restricted Google Picker API key: ")
    creds = flow.run_local_server(
        host="127.0.0.1",
        port=0,
        prompt="consent",
        timeout_seconds=300,
        authorization_prompt_message="Complete Drive consent in the browser.",
    )
    if not creds.refresh_token or (creds.granted_scopes and set(creds.granted_scopes) != set(SCOPES)):
        raise ValueError("Expected offline drive.file access")
    config = _selection(creds, key, app_id, args.species, exports)
    subprocess.run(
        ["gcloud", "secrets", "versions", "add", "meso-drive", "--project", project, "--data-file=-"],
        input=json.dumps(config).encode(),
        check=True,
    )


if __name__ == "__main__":
    main()
