# Runbook

Handover doc for the customer team: how to run, watch, change and fix DispatchAgent.
For ownership, hardening and the expansion backlog see [handover.md](handover.md).

## Services at a glance

| Service | Port | What it is | Health check |
|---|---|---|---|
| `api` | 8000 | FastAPI: runs the agent, stores cases and approvals | `GET /openapi.json`, docs at `/docs` |
| `carrier` | 8001 | Mock carrier REST API (replace with the real carrier adapter) | `GET /openapi.json` |
| `console` | 8501 | Streamlit ops console (Inbox, Case, Approvals, Trace) | open the page |

State lives in three places, all outside the image: `data/erp.db` (ERP tables plus cases, approvals, drafts),
`data/chroma/` (contract and playbook vectors) and `traces/*.jsonl` (audit trail).

## Start / stop

### Docker (recommended)

```bash
cp .env.example .env          # first time: set LLM_MODEL, the provider key and LLM_EXTRA
make docker-seed              # first time only: creates data/erp.db, contract PDFs and the Chroma index
make run                      # docker compose up --build  (api, carrier, console)
make stop                     # docker compose down  (data and traces are kept)
```

`LLM_EXTRA` (anthropic, openai, google or ollama) picks the provider package baked into the image. Changing the
provider means a rebuild: `docker compose build --build-arg LLM_EXTRA=openai`.

Start order is enforced: `carrier` must be healthy before `api`, and `api` before `console`.

### Without Docker

```bash
make setup EXTRA=anthropic    # uv sync with your provider extra
uv sync --extra anthropic --extra rag   # also needed once: ChromaDB + embeddings for contract search
make seed                     # seed data and index contracts
uv run uvicorn mock_services.carrier_api.main:app --port 8001 &
uv run uvicorn app.main:app --port 8000 &
uv run streamlit run ui/console.py
```

### Reset the demo data

`make clean` deletes the database, vector store and traces. Then seed again (`make seed` or `make docker-seed`).
Seeding is deterministic (fixed random seed), so the data is identical every time.

## Case lifecycle

| Status | Meaning | What a human does |
|---|---|---|
| `running` | The agent is working (background task) | Wait |
| `awaiting_approval` | A risky action is parked in the queue | Approve or reject in the console (Approvals tab) |
| `needs_review` | Plan is valid but confidence is under 0.8 or the agent asked for a human | Read the plan, then "Mark reviewed" |
| `needs_human` | No valid plan (budget hit, model gave up, bad output) | Handle the case manually, then mark reviewed |
| `closed` | Plan accepted, nothing pending | None |
| `reviewed` | A human looked at a review case | None |
| `failed` | The run crashed, or the API restarted mid-run | Re-submit the email |

Approving an action executes it immediately and writes it to `tool_call_log`. When the last pending approval of a
case is decided, the case closes. A rejected action is never executed.

## Monitoring and traces

Every case writes `traces/<case_id>.jsonl`, one JSON event per line, and the same events appear in the console Trace
tab and at `GET /cases/{id}/trace`.

| Event `type` | Meaning |
|---|---|
| `case_start` | Email received |
| `llm_call` | One model call: `phase` (triage or agent), `tokens_in`, `tokens_out`, `cost_usd`, `duration_s`, tool calls requested |
| `tool_call` | A tool the agent used: `tool`, `args`, `decision` (allow, needs_approval, deny, approved_by_human), `reason`, `result` |
| `plan_rejected` / `plan_submitted` | Validation outcome of the final plan, with confidence and recommended option |
| `budget_exceeded` | Cost, token or step budget hit: the case stops and goes to a human |
| `approval` | A human decision with their comment |
| `reviewed` | Review mark with note |
| `case_end` | `stop_reason`, steps, tokens and estimated cost |

```bash
jq -c '{ts,type,step,tool,decision}' traces/CASE-ABC123.jsonl      # the story of one case
jq -s 'map(select(.type=="llm_call") | .cost_usd) | add' traces/CASE-ABC123.jsonl   # cost of one case
grep -l '"decision": "deny"' traces/*.jsonl                         # cases where policy blocked something
```

**How to read a trace.** Start at `case_start`, follow the `llm_call` and `tool_call` pairs in order, and check each
`decision`. A good run is about 4 to 6 steps: `get_order`, then one parallel batch of reads, then the penalty and
freight quote, then the write tools, then `submit_resolution`. Things to look for: `deny` means the agent tried
something the policy forbids; `needs_approval` is the human-in-the-loop working as designed; repeated
`CARRIER_UNAVAILABLE` or `TOOL_FAILED` results point to an integration problem; a `budget_exceeded` event means the
agent looped or the model is too weak for the task.

Cost is estimated from the price table in `.env` (`PRICE_IN_USD_PER_MTOK`, `PRICE_OUT_USD_PER_MTOK`). Set both to 0
for free tiers. Optional OpenTelemetry: set `OTEL_CONSOLE=1` to print spans (`agent.loop`, `llm.call`, `tool.call`),
or configure an OTLP exporter in `app/observability/tracing.py` (`setup_otel`).

Quality monitoring is the eval suite: `make eval` (all 30 golden cases) and `make eval-safety` (injection, conflict,
missing data). Run it after every prompt, policy or model change and diff the reports in `evals/reports/`. It exits
with code 1 when there is a policy violation or an injection case fails, so it can gate a deployment.

## Add a tool

1. **Implement it** in the matching server under `app/tools/` with `@mcp.tool()`: typed, validated arguments,
   compact JSON out, and structured errors such as `{"error": "ORDER_NOT_FOUND"}` instead of exceptions.
2. **Register it** in `app/agent/orchestrator.py`: add the function to `READ_TOOLS` (safe, read-only) or
   `WRITE_TOOLS` (changes something). `REGISTRY` is built from those two lists.
3. **Write tools need a policy entry.** Anything not in `policy.yaml` is denied by default (see the next section).
4. **Tell the agent** when to use it in `SYSTEM_PROMPT` (`app/agent/prompts.py`).
5. **Test it:** a unit test next to `tests/test_erp_tools.py`, a policy test for write tools, add the name to the
   known-tool list in `tests/test_evals.py`, and add or update golden cases (`evals/build_cases.py`, then
   `make eval-cases`). Run `make test`, then `make eval` and `make eval-safety`.

## Add or change a policy rule

Edit `policy.yaml`. Each tool takes a `tier` plus one of:

```yaml
create_reship_order:
  tier: high
  require_approval: always
book_expedited_freight:
  tier: high
  require_approval_if: "args.cost_inr > 50000"     # args.<field> and customer.tier are available
```

- Rules are evaluated with `simpleeval`, never `eval()`. A missing argument, a wrong type or a broken rule
  **fails closed** (needs approval). Unknown tools are denied.
- The `global` block holds `max_steps`, `max_cost_usd_per_case` and `min_confidence_auto_close`.
- Add a test in `tests/test_policy.py` for every rule, including the boundary (at the threshold) and the fail-closed
  case. This is the most important test file in the project.
- The policy is loaded once at startup, and `policy.yaml` is baked into the image, so after editing it rebuild and
  restart: `docker compose up -d --build api` (without Docker, restart `uvicorn`).

## Rotate API keys

1. Create the new key at the LLM provider.
2. Put it in `.env` (never in the repo, the image or `docker-compose.yml`).
3. Recreate the container so it re-reads `.env`: `docker compose up -d --force-recreate api`
   (a plain `restart` does not re-read `env_file`). Without Docker, restart `uvicorn`.
4. Check it works: `uv run python -m app.check` (prints a model reply), then submit one scenario.
5. Revoke the old key at the provider, and search the traces and logs to confirm the key never appeared.

Only the `api` container holds the key. The console and the carrier never receive `.env`.

## Switch the LLM

Change `LLM_MODEL` and `LLM_TRIAGE_MODEL` (`provider:model`) and the provider's key in `.env`, set `LLM_EXTRA` to the
matching package, rebuild, then run `make eval` and compare the report with the previous one before switching real
traffic. Update `PRICE_IN_USD_PER_MTOK` and `PRICE_OUT_USD_PER_MTOK` so cost reporting stays honest.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Case stuck on `running` | The agent is still working, or the API restarted: on start, stale cases become `failed`. Re-submit. |
| Case `failed` with a provider error | Rate limit or bad key. Check the trace and `.env`; use `--sleep` for evals on free tiers. |
| Many `CARRIER_UNAVAILABLE` results | The carrier is down, or the mock's random 503s (`CARRIER_FAIL_RATE`, default 0.1) hit every retry. |
| `search_contracts` returns `NO_CONTRACT_FOUND` | Vector store empty: run `make seed` / `make docker-seed`. |
| `ImportError: chromadb` | Image or venv built without the RAG extra: rebuild with `WITH_RAG=true`, or `uv sync --extra rag`. |
| Console says "API error" | Wrong `DISPATCH_API_URL`, or the api is unhealthy: `docker compose ps` and `docker compose logs api`. |
| Eval says the carrier is unreachable | Start the carrier first (`uv run uvicorn mock_services.carrier_api.main:app --port 8001`). |
| Plans keep landing in `needs_review` | Confidence under 0.8, often a weaker model. Read the traces, then compare models with `make eval`. |
| `budget_exceeded` events | Loop or oversized tool output. Raise `MAX_STEPS` or `MAX_COST_USD_PER_CASE` only after reading the trace. |
