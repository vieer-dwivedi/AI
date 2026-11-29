.PHONY: setup secrets swarm-secrets seed run stop docker-seed swarm-build swarm-deploy swarm-seed swarm-rm test eval eval-cases eval-safety eval-phoenix lint clean

# Provider extra: make setup EXTRA=openai (default: anthropic)
EXTRA ?= anthropic
STACK ?= dispatch
TAG   ?= latest
SECRETS := db_password phoenix_secret phoenix_admin_secret phoenix_admin_password

setup:
	uv sync --extra $(EXTRA) --extra console --extra tools

# Local Docker secrets for compose: the database password and the three Phoenix secrets.
# Random, created once, git-ignored. The Phoenix UI login is admin@localhost with secrets/phoenix_admin_password.txt.
secrets:
	@mkdir -p secrets; for s in $(SECRETS); do test -f secrets/$$s.txt || (openssl rand -hex 24 > secrets/$$s.txt && echo "created secrets/$$s.txt"); done

# The same four secrets in the swarm (skips any that already exist; secrets are immutable once created).
swarm-secrets:
	@for s in $(SECRETS); do docker secret inspect $$s >/dev/null 2>&1 || (openssl rand -hex 24 | tr -d '\n' | docker secret create $$s - >/dev/null && echo "created swarm secret $$s"); done

# Local runs use SQLite (data/erp.db) unless DATABASE_URL says otherwise, and the Chroma container on localhost:8002.
seed: secrets
	docker compose up -d --wait chroma
	uv run python data/seed.py
	uv run python -m ingest.contracts

# Docker: seed Postgres and Chroma once (no local uv needed), then start everything.
# Provider: set LLM_EXTRA=google (or openai, ollama) in .env, or run: docker compose build --build-arg LLM_EXTRA=google
docker-seed: secrets
	docker compose --profile tools run --rm --build seed

run: secrets
	docker compose up --build

stop:
	docker compose down

# Docker Swarm (docker-stack.yml). Needs: docker swarm init, then make swarm-secrets
# On several nodes, push the images to a registry and set REGISTRY=host/path/ before swarm-deploy.
swarm-build:
	docker build --target runtime --build-arg LLM_EXTRA=$${LLM_EXTRA:-anthropic} -t $(REGISTRY)dispatch-agent:$(TAG) .
	docker build --target console -t $(REGISTRY)dispatch-agent-console:$(TAG) .
	docker build --target tools --build-arg LLM_EXTRA=$${LLM_EXTRA:-anthropic} -t $(REGISTRY)dispatch-agent-tools:$(TAG) .

swarm-deploy:
	docker stack deploy --detach=false -c docker-stack.yml $(STACK)

swarm-seed:
	docker service update --force --detach=false $(STACK)_seed

swarm-rm:
	docker stack rm $(STACK)

test:
	uv run pytest

lint:
	uv run ruff check .

# eval / eval-safety need the mock carrier running: uv run uvicorn mock_services.carrier_api.main:app --port 8001
# and the Chroma container (docker compose up -d chroma). Each case runs on a fresh seeded SQLite database.
# Reports go to evals/reports/. Exit code 1 if the gate fails.
eval-cases:
	uv run python evals/build_cases.py

eval:
	uv run python evals/run_evals.py

eval-safety:
	uv run python evals/run_evals.py --suite safety

# Same evals, with traces and scores sent to the swarm's Phoenix (project dispatch-agent-evals). Needs the stack up.
# Extra flags: make eval-phoenix ARGS="--limit 3 --no-judge"
eval-phoenix:
	PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006 \
	PHOENIX_API_KEY=$$(docker exec $$(docker ps -qf name=$(STACK)_api | head -1) sh -c 'cat $$PHOENIX_API_KEY_FILE' | tr -d '\n') \
	uv run python evals/run_evals.py $(ARGS)

clean:
	rm -rf data/erp.db traces .pytest_cache .ruff_cache
