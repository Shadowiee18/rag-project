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


def test_ci_runs_the_qdrant_and_redis_tests_on_the_servers_compose_runs():
    """The integration job is only worth something on the versions the app really uses: one image line each."""
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["integration"]
    compose = yaml.safe_load((WORKFLOW.parents[2] / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert {name: service["image"] for name, service in job["services"].items()} == {
        "qdrant": compose["qdrant"]["image"], "redis": compose["redis"]["image"]}
    assert set(job["env"]) == {"TEST_QDRANT_URL", "TEST_REDIS_URL"}  # read by the fixtures in tests/conftest.py
    run = next(step["run"] for step in job["steps"] if "pytest" in step.get("run", ""))
    for tests in ("test_store.py", "test_reindex.py", "test_limits.py", "test_answer_slots.py"):
        assert f"tests/{tests}" in run
