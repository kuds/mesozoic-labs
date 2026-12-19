"""Grant drive.file access to folders and optional Colab exports from a short-lived local page."""

import json
import re
import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

ZIP_TYPES = ("application/zip", "application/x-zip-compressed", "application/octet-stream")
_HOST = "127.0.0.1:8765"
_PAGE = """<!doctype html>
<meta charset="utf-8"><title>Mesozoic Labs · Drive access</title>
<style>body{font:16px system-ui;margin:3rem}button{display:block;padding:.5rem;margin:.5rem 0}</style>
<h1>Choose items in My Drive</h1>
<p>Check each species and name. Use a separate private recovery folder outside the logs tree.</p>
<main></main><button id="save" disabled>Use selected items</button>
<p id="status">Loading Google Picker…</p>
<script src="https://apis.google.com/js/api.js"></script>
<script>
const [token, key, app, targets, zipTypes] = __CONFIG__;
const selected = new Map(), save = document.querySelector('#save'), note = document.querySelector('#status');
gapi.load('picker', () => {
  note.textContent = '';
  for (const path of targets) {
    const button = document.createElement('button');
    document.querySelector('main').append(button);
    button.textContent = path;
    button.onclick = () => {
      const archive = path.endsWith('.zip');
      const view = new google.picker.DocsView().setIncludeFolders(true).setSelectFolderEnabled(!archive)
        .setMimeTypes(archive ? zipTypes : 'application/vnd.google-apps.folder');
      new google.picker.PickerBuilder().setAppId(app).setDeveloperKey(key).setOAuthToken(token)
        .setTitle('Choose ' + path).addView(view).setCallback(event => {
          if (event.action !== google.picker.Action.PICKED) return;
          const item = event.docs[0];
          if (path !== 'recovery' && item.name !== path.split('/').pop()) {
            note.textContent = 'Select ' + path.split('/').pop();
            return;
          }
          selected.set(path, item.id);
          button.textContent = path + ' ✓';
          const duplicate = new Set(selected.values()).size !== selected.size;
          note.textContent = duplicate ? 'Choose a different item for each selection.' : '';
          save.disabled = duplicate || selected.size !== targets.length;
        }).build().setVisible(true);
    };
  }
});
save.onclick = async () => {
  save.disabled = true;
  try {
    const response = await fetch(location.pathname, {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify(Object.fromEntries(selected))});
    if (response.ok) {
      document.body.textContent = 'Selection received. Close this tab and check the terminal.';
      return;
    }
  } catch {}
  note.textContent = 'Could not save the selection. Check the terminal.';
  save.disabled = false;
};
</script>"""


def _handler(path: str, page: bytes, targets: list[str], selected: dict[str, str]):
    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass  # Keep the random URL and all request data out of logs.

        def allowed(self, *, post=False):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") == _HOST and self.path == path:
                if origin == f"http://{_HOST}" or (not post and origin is None):
                    return True
            self.send_error(403)
            return False

        def do_GET(self):
            if not self.allowed():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            if not self.allowed(post=True):
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 16384:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or data.keys() != set(targets):
                    raise ValueError
                if not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in data.values()):
                    raise ValueError
                if len(set(data.values())) != len(targets):
                    raise ValueError
            except ValueError:
                self.send_error(400)
                return
            selected.update(data)
            self.send_response(204)
            self.end_headers()

    return Handler


def choose_items(access_token: str, api_key: str, app_id: str, targets: list[str]) -> dict[str, str]:
    if not targets or not all(targets) or len(set(targets)) != len(targets):
        raise ValueError("Expected distinct Drive targets")
    path = "/" + secrets.token_urlsafe(32)
    config = json.dumps([access_token, api_key, app_id, targets, ",".join(ZIP_TYPES)]).replace("<", r"\u003c")
    page = _PAGE.replace("__CONFIG__", config).encode()
    selected: dict[str, str] = {}
    with HTTPServer(("127.0.0.1", 8765), _handler(path, page, targets, selected)) as server:
        if not webbrowser.open(f"http://{_HOST}{path}"):
            raise RuntimeError("Run authorization locally on a computer with a web browser")
        deadline = time.monotonic() + 600
        while not selected:
            server.timeout = deadline - time.monotonic()
            if server.timeout <= 0:
                raise TimeoutError("Drive selection expired. Run authorization again.")
            server.handle_request()
    return selected
