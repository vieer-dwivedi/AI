"""Static checks on the Docker packaging (Step 14). No Docker daemon needed: these only read the files."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def test_three_services_on_the_documented_ports(compose):
    assert set(compose) == {"api", "carrier", "console"}
    assert compose["api"]["ports"] == ["8000:8000"]
    assert compose["carrier"]["ports"] == ["8001:8001"]
    assert compose["console"]["ports"] == ["8501:8501"]


def test_all_services_share_one_image_built_from_the_repo(compose):
    assert {s["image"] for s in compose.values()} == {"dispatch-agent"}
    for s in compose.values():
        assert s["build"]["context"] == "."
        assert s["build"]["args"]["WITH_RAG"] == "true"
        assert "LLM_EXTRA" in s["build"]["args"]


def test_secrets_come_from_env_file_only_for_the_api(compose):
    assert compose["api"]["env_file"] == ".env"
    assert "env_file" not in compose["console"] and "env_file" not in compose["carrier"]
    text = (ROOT / "docker-compose.yml").read_text()
    assert not re.search(r"(API_KEY|SECRET|TOKEN)\s*[:=]\s*\S", text)      # no key written into the file


def test_services_find_each_other_by_service_name(compose):
    assert compose["api"]["environment"]["CARRIER_API_URL"] == "http://carrier:8001"
    assert compose["console"]["environment"]["DISPATCH_API_URL"] == "http://api:8000"


def test_console_reads_the_env_var_compose_sets():
    assert "DISPATCH_API_URL" in (ROOT / "ui" / "console.py").read_text()


def test_startup_order_waits_for_healthy_dependencies(compose):
    assert compose["api"]["depends_on"]["carrier"]["condition"] == "service_healthy"
    assert compose["console"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "healthcheck" in compose["carrier"] and "healthcheck" in compose["api"]


def test_api_mounts_data_and_traces_so_state_survives_restarts(compose):
    volumes = compose["api"]["volumes"]
    assert "./data:/srv/data" in volumes and "./traces:/srv/traces" in volumes


def test_dockerfile_installs_from_the_lockfile_and_selects_provider_at_build_time():
    text = (ROOT / "Dockerfile").read_text()
    assert "uv sync --frozen" in text and "ARG LLM_EXTRA" in text and "COPY pyproject.toml uv.lock" in text
    assert not re.search(r"^(ENV|ARG)\s+\w*(KEY|SECRET|TOKEN)", text, re.MULTILINE | re.IGNORECASE)
    assert "COPY .env" not in text


def test_dockerignore_keeps_secrets_and_runtime_data_out_of_the_image():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    for pattern in (".env", ".venv", "data/*.db", "data/chroma/", "traces/"):
        assert pattern in lines


def test_makefile_has_the_documented_targets():
    makefile = (ROOT / "Makefile").read_text()
    for target in ("setup", "seed", "run", "test", "eval", "eval-safety", "clean", "docker-seed"):
        assert re.search(rf"^{re.escape(target)}:", makefile, re.MULTILINE), target
