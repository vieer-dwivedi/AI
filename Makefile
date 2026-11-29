.PHONY: setup seed run stop docker-seed test eval eval-cases eval-safety lint clean

# Provider extra: make setup EXTRA=openai (default: anthropic)
EXTRA ?= anthropic

setup:
	uv sync --extra $(EXTRA)

seed:
	uv run python data/seed.py
	uv run python -m ingest.contracts

# Docker: seed the mounted ./data volume once (no local uv needed), then start api + carrier + console.
# Provider: set LLM_EXTRA=google (or openai, ollama) in .env, or run: docker compose build --build-arg LLM_EXTRA=google
docker-seed:
	docker compose run --rm --no-deps api sh -c "python data/seed.py && python -m ingest.contracts"

run:
	docker compose up --build

stop:
	docker compose down

test:
	uv run pytest

lint:
	uv run ruff check .

# eval / eval-safety need the mock carrier running: uv run uvicorn mock_services.carrier_api.main:app --port 8001
# Each case runs on a fresh seeded database. Reports go to evals/reports/. Exit code 1 if the gate fails.
eval-cases:
	uv run python evals/build_cases.py

eval:
	uv run python evals/run_evals.py

eval-safety:
	uv run python evals/run_evals.py --suite safety

clean:
	rm -rf data/erp.db data/chroma traces .pytest_cache .ruff_cache
