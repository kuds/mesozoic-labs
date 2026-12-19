"""Authorize an operator's My Drive once and test the worker credentials."""

import argparse
import json
import os
import secrets
import subprocess
from getpass import getpass
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaInMemoryUpload

from environments.shared.run_tree import run_tree_name
from environments.shared.species_names import require_model_id, species_ids

from .picker import choose_folders

SCOPES = ["https://www.googleapis.com/auth/drive.file"]
FOLDER = "application/vnd.google-apps.folder"


def destination(species: str, kind: str) -> str:
    model = require_model_id(species, "anatomical")
    return (model.path(Path()) / run_tree_name("ppo", run_kind=kind)).as_posix()


def connect(config):
    # Only the refresh credential goes to the worker. Always test a fresh access token.
    creds = Credentials(None, token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES, **config["oauth"])
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds, cache_discovery=False).files()


def check_folder(files, folder_id, label):
    fields = "name,mimeType,trashed,ownedByMe,shared,driveId,capabilities(canAddChildren)"
    folder = files.get(fileId=folder_id, fields=fields).execute(num_retries=4)
    if folder.get("driveId") or not folder.get("ownedByMe") or folder.get("shared") is not False:
        raise ValueError(f"Choose a private folder in your own My Drive for {label}")
    if folder["trashed"] or folder["mimeType"] != FOLDER or not folder["capabilities"]["canAddChildren"]:
        raise ValueError(f"A writable folder is required for {label}")
    if label != "recovery" and folder["name"] != Path(label).name:
        raise ValueError(f"Choose the matching run tree for {label}")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=species_ids(), nargs="+")
    parser.add_argument("--client", required=True, type=Path, help="Desktop OAuth JSON outside the checkout")
    args = parser.parse_args()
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
    names = ["recovery"] + [destination(s, k) for s in dict.fromkeys(args.species) for k in ("quick_test", "certify")]
    targets = choose_folders(creds.token, key, app_id, names)
    config = {
        "targets": targets,
        "oauth": {
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token,
        },
    }
    verify(connect(config), targets)
    subprocess.run(
        ["gcloud", "secrets", "versions", "add", "meso-drive", "--project", project, "--data-file=-"],
        input=json.dumps(config).encode(),
        check=True,
    )


if __name__ == "__main__":
    main()
