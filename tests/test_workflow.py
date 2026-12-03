"""The CI workflow's actions and images are pinned: a tag can be moved to other code, a commit or digest cannot."""

import re
from pathlib import Path

WORKFLOW = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


def test_every_action_is_pinned_by_commit():
    uses = re.findall(r"uses: (\S+)", WORKFLOW)
    assert uses and all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses), uses


def test_every_service_image_is_pinned_by_digest():
    images = re.findall(r"image: (\S+)", WORKFLOW)
    assert images and all(re.search(r"@sha256:[0-9a-f]{64}$", i) for i in images), images
