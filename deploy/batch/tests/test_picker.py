"""Exercise the Picker HTTP handler without credentials, a browser or a socket."""

import io
import json
from types import SimpleNamespace

import pytest

from deploy.batch import picker


def request(
    method="POST",
    data=None,
    *,
    host=picker._HOST,
    origin=f"http://{picker._HOST}",
    path="/choose",
    targets=("recovery", "test"),
):
    body = json.dumps(data).encode()
    headers = f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
    if origin:
        headers += f"Origin: {origin}\r\n"
    stream = io.BytesIO((headers + f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
    out = io.BytesIO()
    sock = SimpleNamespace(settimeout=lambda _: None, makefile=lambda *_: stream, sendall=out.write)
    selected = {}
    handler = picker._handler("/choose", b"page", list(targets), selected)
    handler(sock, ("127.0.0.1", 0), None)
    return out.getvalue(), selected


def test_form_and_selection(capsys):
    page, _ = request("GET", origin=None)
    assert b"no-store" in page and b"no-referrer" in page and page.endswith(b"page")
    data = {"recovery": "a-1", "test": "b_2"}
    response, selected = request(data=data)
    assert b"204 No Content" in response and selected == data
    assert not capsys.readouterr().err


def test_only_requested_colab_exports_are_accepted():
    data = {"recovery": "backup", "test": "full", "species/hold.zip": "export"}
    response, selected = request(data=data)
    assert b"400 Bad Request" in response and not selected
    response, selected = request(data=data, targets=data)
    assert b"204 No Content" in response and selected == data


@pytest.mark.parametrize(
    "kwargs", [{"host": "evil.test"}, {"origin": "https://evil.test"}, {"origin": None}, {"path": "/"}]
)
def test_reject_foreign_requests(kwargs):
    response, selected = request(**kwargs)
    assert b"403 Forbidden" in response and not selected


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"test": "a"},
        {"test": "b", "recovery": "b"},
        {"test": "", "recovery": "c"},
        {"test": "a/b", "recovery": "c"},
    ],
)
def test_reject_bad_folders(data):
    response, selected = request(data=data)
    assert b"400 Bad Request" in response and not selected
