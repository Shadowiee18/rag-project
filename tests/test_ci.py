"""The CI workflow (a config check: the build itself runs on GitHub, and locally with `docker build .`)."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml"


def test_ci_builds_the_docker_image_and_checks_it_without_pushing():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["docker"]["steps"]
    build = next(step for step in steps if step.get("uses", "").startswith("docker/build-push-action@"))
    assert build["with"]["context"] == "." and build["with"]["load"] is True and build["with"]["push"] is False
    image = build["with"]["tags"]
    checks = [step["run"] for step in steps if image in step.get("run", "")]
    assert any("import ragapp.api" in run for run in checks)  # the code imports inside the built image
