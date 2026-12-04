"""The Chrome extension (extension/) sends the invite code with every request, so it talks https to any server; plain
http only to the API on this computer, where the code never leaves it. The extension is not run by these tests: they
read its manifest and panel.js."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))
PANEL = (ROOT / "extension" / "panel.js").read_text(encoding="utf-8")
HOSTS = MANIFEST["host_permissions"] + MANIFEST["optional_host_permissions"]


def test_it_may_ask_for_any_https_server_and_no_http_one():
    """Another server address is allowed once the student agrees (Chrome asks, for that address only): https only."""
    assert MANIFEST["optional_host_permissions"] == ["https://*/*"]
    for host in HOSTS:
        assert host.startswith("https://") or re.fullmatch(r"http://(localhost|127\.0\.0\.1):\d+/\*", host), host


def test_its_default_server_is_https():
    """The API on this computer over https (docker compose's 127.0.0.1:8443), which it may call without asking."""
    default = re.search(r'^const DEFAULT_API = "(.+)";', PANEL, re.M)[1]
    assert default.startswith("https://") and f"{default}/*" in MANIFEST["host_permissions"]


def test_it_refuses_a_plain_http_server_address_except_this_computer():
    """The address under ⚙: any other http address is refused before it is saved, with what to enter instead. The
    plain-http addresses it allows are exactly the ones the manifest lets it call without asking."""
    local = json.loads(re.search(r"^const LOCAL_HTTP = (\[.+\]);", PANEL, re.M)[1])
    assert {f"{origin}/*" for origin in local} == {h for h in MANIFEST["host_permissions"] if h.startswith("http://")}
    assert 'url.protocol !== "https:" && !LOCAL_HTTP.includes(origin)' in PANEL
    assert "Enter a server address that starts with https://" in PANEL
