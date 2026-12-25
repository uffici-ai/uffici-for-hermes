"""The model mock starts without asking a resolver who it is (#3771).

Python's `HTTPServer` looks the bind address's name up when it binds. On a machine whose
resolver does not answer, that held every start of the mock for 35 seconds.
"""

from __future__ import annotations

import importlib.util
import socket
import threading
import urllib.request
from pathlib import Path
from types import ModuleType

import pytest

MOCK = Path(__file__).resolve().parents[1] / "dev" / "model_mock" / "server.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("model_mock_server", MOCK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_mock_binds_and_answers_without_a_name_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_args: object) -> str:
        raise AssertionError("the mock looked a name up")

    monkeypatch.setattr(socket, "getfqdn", refuse)
    server = _load().make_server(0)
    try:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert server.server_address[0] == "0.0.0.0"  # noqa: S104 - the compose pod needs it
        url = f"http://127.0.0.1:{server.server_port}/healthz"
        assert urllib.request.urlopen(url, timeout=5).status == 200
    finally:
        server.shutdown()
        server.server_close()
