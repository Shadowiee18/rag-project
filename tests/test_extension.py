"""The Chrome extension (extension/) talks to one server, fixed in panel.js: students never choose it, and it may reach
no other site. It sends the invite code with every request, so that server is https; plain http only to the API on
this computer, where the code never leaves it. The extension is not run by these tests: they read its manifest and
panel files."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "extension"
MANIFEST = json.loads((EXTENSION / "manifest.json").read_text(encoding="utf-8"))
PANEL = (EXTENSION / "panel.js").read_text(encoding="utf-8")
PAGE = (EXTENSION / "panel.html").read_text(encoding="utf-8")
API = re.search(r'^const API = "(.+)";', PANEL, re.M)[1]


def test_it_talks_https_to_its_one_server():
    assert API.startswith("https://") and f"{API}/*" in MANIFEST["host_permissions"]
    assert "${API}/ask/stream" in PANEL and "${API}/invite-code" in PANEL and "${API}/profile" in PANEL


def test_it_may_reach_no_other_site():
    """No optional permissions to ask for at run time, no wildcard host: besides its server, only plain http to the
    API on this computer (for development, by changing API in panel.js)."""
    assert "optional_host_permissions" not in MANIFEST and "chrome.permissions" not in PANEL
    assert set(MANIFEST["host_permissions"]) == {f"{API}/*", "http://localhost:8000/*"}


def test_students_are_never_asked_for_a_server_address():
    """The settings hold the study year and sign-out only; an address saved by an older version is removed."""
    assert "set-api" not in PAGE and "set-api" not in PANEL and "Server address" not in PAGE
    assert "settings.api" not in PANEL
    assert 'chrome.storage.local.remove(["client", "api"])' in PANEL
