"""Static checks on the Docker packaging (Step 14). No Docker daemon needed: these only read the files."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    return yaml.safe_load((ROOT / name).read_text())


@pytest.fixture(scope="module")
def compose():
    return _load("docker-compose.yml")["services"]


@pytest.fixture(scope="module")
def stack():
    return _load("docker-stack.yml")


def test_compose_services_on_the_documented_ports(compose):
    assert set(compose) == {"postgres", "chroma", "phoenix", "carrier", "api", "console", "seed"}
    assert compose["phoenix"]["ports"] == ["127.0.0.1:6006:6006"]   # trace UI: this machine only
    assert compose["api"]["ports"] == ["8000:8000"]
    assert compose["carrier"]["ports"] == ["8001:8001"]
    assert compose["console"]["ports"] == ["8501:8501"]
    assert "ports" not in compose["postgres"]                      # the SQL database is never published


def test_images_are_built_from_the_repo_by_dockerfile_target(compose):
    assert compose["api"]["image"] == compose["carrier"]["image"] == "dispatch-agent"
    expected = {"api": "runtime", "carrier": "runtime", "console": "console", "seed": "tools"}
    for name, target in expected.items():
        assert compose[name]["build"]["context"] == "."
        assert compose[name]["build"]["target"] == target
    assert "LLM_EXTRA" in compose["api"]["build"]["args"]


def test_secrets_come_from_env_file_only_for_the_api(compose):
    assert compose["api"]["env_file"] == ".env"
    for name in ("console", "carrier", "postgres", "chroma", "seed"):
        assert "env_file" not in compose[name]
    for name in ("docker-compose.yml", "docker-stack.yml"):
        text = (ROOT / name).read_text()
        assert not re.search(r"(API_KEY|SECRET|TOKEN)\s*[:=]\s*\S", text)      # no key written into the file
        assert not re.search(r"PASSWORD\s*:\s*[^\s{/#]", text)                  # passwords only via *_FILE secrets


def test_services_find_each_other_by_service_name(compose):
    env = compose["api"]["environment"]
    assert env["CARRIER_API_URL"] == "http://carrier:8001"
    assert env["CHROMA_HOST"] == "chroma"
    assert "@postgres:5432/" in env["DATABASE_URL"] and "{password}" in env["DATABASE_URL"]
    assert env["DATABASE_PASSWORD_FILE"] == "/run/secrets/db_password"
    assert compose["console"]["environment"]["DISPATCH_API_URL"] == "http://api:8000"


def test_console_reads_the_env_var_compose_sets():
    assert "DISPATCH_API_URL" in (ROOT / "ui" / "console.py").read_text()


def test_startup_order_waits_for_healthy_dependencies(compose):
    api_deps = compose["api"]["depends_on"]
    for dep in ("postgres", "chroma", "carrier"):
        assert api_deps[dep]["condition"] == "service_healthy"
    assert compose["console"]["depends_on"]["api"]["condition"] == "service_healthy"
    for name in ("postgres", "chroma", "carrier", "api"):
        assert "healthcheck" in compose[name]


def test_state_lives_in_named_volumes(compose):
    assert "pgdata:/var/lib/postgresql/data" in compose["postgres"]["volumes"]
    assert "chroma_data:/data" in compose["chroma"]["volumes"]
    assert "traces:/srv/traces" in compose["api"]["volumes"]


def test_chroma_server_matches_the_locked_client_version():
    lock = (ROOT / "uv.lock").read_text()
    client = re.search(r'name = "chromadb-client"\nversion = "([^"]+)"', lock).group(1)
    for name in ("docker-compose.yml", "docker-stack.yml"):
        assert f"chromadb/chroma:{client}" in (ROOT / name).read_text()


# ---------------------------------------------------------------------------- swarm stack
def test_stack_has_the_same_services_and_no_build_sections(stack):
    services = stack["services"]
    assert set(services) == {"postgres", "chroma", "phoenix", "carrier", "api", "console", "seed"}
    for name, service in services.items():
        assert "build" not in service, f"{name}: docker stack deploy ignores build"
        assert "depends_on" not in service, f"{name}: swarm ignores depends_on"
        assert service["networks"] == ["backend"]


def test_stack_databases_are_internal_single_replica_with_volumes(stack):
    for name in ("postgres", "chroma"):
        service = stack["services"][name]
        assert "ports" not in service
        assert service["deploy"]["replicas"] == 1
        assert any(v.endswith(("/var/lib/postgresql/data", ":/data")) for v in service["volumes"])
    assert stack["networks"]["backend"]["driver"] == "overlay"
    assert set(stack["volumes"]) >= {"pgdata", "chroma_data"}


def test_stack_password_is_an_external_secret_used_by_postgres_api_and_seed(stack):
    assert stack["secrets"]["db_password"] == {"external": True}
    for name in ("postgres", "seed"):
        assert stack["services"][name]["secrets"] == ["db_password"]
    assert stack["services"]["api"]["secrets"] == ["db_password", "phoenix_admin_secret"]   # + key to send traces
    assert stack["services"]["postgres"]["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/db_password"
    api_env = stack["services"]["api"]["environment"]
    assert api_env["DATABASE_PASSWORD_FILE"] == "/run/secrets/db_password" and "@postgres:5432/" in api_env["DATABASE_URL"]


def test_stack_seed_is_a_retrying_job(stack):
    deploy = stack["services"]["seed"]["deploy"]
    assert deploy["mode"] == "replicated-job"
    assert deploy["restart_policy"]["condition"] == "on-failure"


def test_stack_images_come_from_the_three_dockerfile_targets(stack):
    images = {n: s["image"] for n, s in stack["services"].items() if n in ("carrier", "api", "console", "seed")}
    assert images["api"] == images["carrier"] == "${REGISTRY:-}dispatch-agent:${TAG:-latest}"
    assert images["console"].startswith("${REGISTRY:-}dispatch-agent-console:")
    assert images["seed"].startswith("${REGISTRY:-}dispatch-agent-tools:")


# ---------------------------------------------------------------------------- Dockerfile
def test_dockerfile_is_multistage_with_the_documented_targets():
    text = (ROOT / "Dockerfile").read_text()
    stages = re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, re.MULTILINE)
    assert {"builder", "runtime", "console", "tools"} <= set(stages)
    assert len(stages) >= 5


def test_dockerfile_installs_from_the_lockfile_and_selects_provider_at_build_time():
    text = (ROOT / "Dockerfile").read_text()
    assert "uv sync --frozen" in text and "ARG LLM_EXTRA" in text and "COPY pyproject.toml uv.lock" in text
    assert not re.search(r"^(ENV|ARG)\s+\w*(KEY|SECRET|TOKEN)", text, re.MULTILINE | re.IGNORECASE)
    assert "COPY .env" not in text


def test_dockerfile_final_images_carry_no_uv_and_run_as_non_root():
    text = (ROOT / "Dockerfile").read_text()
    final = text[text.index("AS base"):]                           # everything from the shared final base on
    assert "/bin/uv" not in final and "ghcr.io/astral-sh/uv" not in final
    assert "USER app" in final


def test_heavy_libraries_are_not_runtime_dependencies():
    pyproject = (ROOT / "pyproject.toml").read_text()
    dependencies = "\n".join(line.split("#")[0] for line in pyproject.split("[project.optional-dependencies]")[0].splitlines())
    for heavy in ("sentence-transformers", "torch", "streamlit", "reportlab", "pdfplumber", '"chromadb"'):
        assert heavy not in dependencies


def test_dockerignore_keeps_secrets_and_runtime_data_out_of_the_image():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    for pattern in (".env", ".venv", "secrets/", "data/*.db", "data/chroma/", "traces/"):
        assert pattern in lines


def test_makefile_has_the_documented_targets():
    makefile = (ROOT / "Makefile").read_text()
    for target in ("setup", "secrets", "seed", "run", "test", "eval", "eval-safety", "clean", "docker-seed",
                   "swarm-build", "swarm-deploy", "swarm-seed", "swarm-rm"):
        assert re.search(rf"^{re.escape(target)}:", makefile, re.MULTILINE), target


# ---------------------------------------------------------------------------- Phoenix (traces)
def test_stack_phoenix_has_auth_secrets_and_is_wired_to_the_api(stack):
    phoenix, api = stack["services"]["phoenix"], stack["services"]["api"]
    assert phoenix["image"].startswith("arizephoenix/phoenix:version-")          # pinned, never :latest
    assert phoenix["environment"]["PHOENIX_ENABLE_AUTH"] == "true"
    assert phoenix["secrets"] == ["phoenix_secret", "phoenix_admin_secret", "phoenix_admin_password"]
    assert all(stack["secrets"][n] == {"external": True} for n in phoenix["secrets"])
    assert "phoenix_data:/data" in phoenix["volumes"]
    assert phoenix["deploy"]["placement"]["constraints"] == ["node.role == manager"]   # SQLite volume lives there
    assert api["environment"]["PHOENIX_COLLECTOR_ENDPOINT"] == "http://phoenix:6006"
    assert api["environment"]["PHOENIX_API_KEY_FILE"] == "/run/secrets/phoenix_admin_secret"

