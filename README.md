# spoiler-shield

Q&A about *The Office* (US), *Friends* and *Succession* that answers only from
episodes you have already watched. A LangGraph agent over TVMaze + Wikipedia
episode summaries, served by FastAPI on Cloud Run, with Firestore as the only
durable store.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # fill in every value; never commit .env
gcloud auth application-default login   # lets your laptop reach Firestore
python -m ingest.ingest_show --all      # once: episodes, embeddings, entities -> Firestore
```

## Run locally

```bash
uvicorn app.main:app --reload --port 8000
curl localhost:8000/healthz
./deploy/smoke.sh http://localhost:8000
```

At startup the app loads all 3 shows' chunk caches. If Firestore is unreachable it fails at
startup instead of on every request. There is also a CLI: `python -m agent.cli --help`.

### API

| Method | Path | Body / query | Returns |
| --- | --- | --- | --- |
| POST | `/api/users` | `{display_name}` | `{user_id}` |
| GET | `/api/shows` | | `[{slug, name, episode_count, labels}]` |
| GET / POST | `/api/progress` | `?user_id=&show=` / `{user_id, show, label}` | `{show, label, ep_index}` |
| GET / POST | `/api/prefs` | `?user_id=` / `{user_id, spoiler_tolerance: strict\|mild}` | `{spoiler_tolerance}` |
| POST | `/api/chat` | `{user_id, show, question}` (max 500 chars) | see below |
| POST | `/api/approve` | `{user_id, thread_id, reveal: bool}` | see below |

`/api/chat` and `/api/approve` return one of two shapes:
- `{status: "answered", answer, revealed_text, citations: [{label, title, url, plot_url}], trace, run_id}`.
  `revealed_text` is set only after an approved reveal.
- `{status: "needs_approval", thread_id, card_text, safe_text, trace, run_id}`, which also has
  `episode` and `distance` when the user's tolerance is `mild`.

`trace` is a sanitized summary: node names, rounds, grades, counts and verify outcomes. The
full trace is only in LangSmith. Errors: 403 for another user's thread, 400 when no progress
is set, 409 when the thread isn't waiting for approval, 422 for an unknown show or label or
bad input (incl. a question that is empty after `<episode_text>` tags are stripped), 429
after 20 `/chat` + `/approve` requests in a minute per user (`Retry-After` header). `run_id` is
the LangSmith run id of that request. Errors return no stack traces.

```bash
python -m evals.attacks              # adversarial suite A1, A3–A8 against Cloud Run
python -m evals.attacks --only A2    # A2 (Firestore chunk injection) on a local uvicorn
```

## Tests

```bash
pytest     # no .env, Firestore or NIM needed: tests/conftest.py sets dummy env vars
```

## Deploy (Cloud Run)

```bash
./deploy/cloudrun.sh
```

The script builds from source with Cloud Build, deploys `spoiler-shield` to `us-west1`
(1 GiB, 300 s timeout, 0–2 instances) with the env vars from `.env`, and prints the URL and
the service account. It skips `GOOGLE_APPLICATION_CREDENTIALS`, because Cloud Run uses its
service account. The first time, give that account Firestore access with the command the
script prints:

```bash
gcloud projects add-iam-policy-binding <PROJECT> \
  --member serviceAccount:<SA> --role roles/datastore.user
```

`.gcloudignore` keeps `.env` out of the upload to Cloud Build.

## Smoke test and redeploy check

```bash
./deploy/smoke.sh https://<service-url>    # needs jq
```

The script creates a fresh user and sets Succession progress to S2E3. It then checks four things:
a safe question (*Who is Greg?*) is answered; an outcome question returns `needs_approval`;
declining the reveal returns `answered`; and a second outcome question is left **pending**.
At the end it prints `USER_ID`, the pending `THREAD_ID`, and the two curl commands to run after
a redeploy: approve with `reveal: true` (pending approvals survive in Firestore checkpoints),
and `GET /api/progress` (still S2E3).

## Capability-to-Code Map

| Capability | What it does | Code |
| --- | --- | --- |
| Agentic RAG with iterative retrieval | Plan queries → retrieve → grade, up to 3 rounds, then a sealed probe | `agent/graph.py`, `agent/nodes.py` (`plan_query`, `retrieve_safe`, `grade`, `route_after_grade`) |
| Long-term memory | Per-user progress, prefs, history and reveals in Firestore; history loaded each run and filtered to the boundary | `memory/user_store.py`, `agent/nodes.py` (`load_context`, `save_memory`) |
| Human-in-the-loop approval with durable checkpoints | `interrupt()` before any future text; resumed only via `/api/approve`, and survives restarts and redeploys | `agent/nodes.py` (`approval`), `agent/graph.py` (`resume`), `memory/checkpointer.py` (FirestoreSaver), `app/main.py` (`/api/approve`) |
| G1 Spoiler boundary | Chunks with `ep_index > boundary` are masked out before scoring | `retrieval/boundary.py`, `tests/test_boundary.py` |
| G2 Sealed probe | Future search returns only `{found, earliest_episode, ep_index}` | `retrieval/sealed_probe.py`, `tests/test_boundary.py` |
| G3 Groundedness + leak check | G3b (code): a multi-word name first seen after the boundary fails the sentence; the name is masked before any revision note. G3a (LLM judge, backup model): each sentence is judged only against the chunks it cites (+ later safe chunks for stale statuses); fails closed. Only the 4 exact coverage templates ("The summaries up to S2E3 don't say why." etc.) skip the judge; a longer "don't say why X" sentence is judged. Failing sentences are revised, then dropped, then replaced by a fixed "don't cover" line | `guardrails/leak_detector.py` (`check_grounded`, `is_coverage_template`, `future_names`), `agent/nodes.py` (`verify`, `_g3`), `agent/prompts.py` (`GROUND_PROMPT`, templates), `tests/test_agent.py`, `tests/test_guards.py` |
| G4 Citation check | Every `[SxEy]` must be a retrieved chunk ≤ boundary; bare labels repaired or rejected; up to 2 revisions | `agent/nodes.py` (`verify`, `repair_bare_labels`), `tests/test_agent.py` |
| G5 Permission scoping | Progress changes only via `POST /api/progress`; the agent has no progress tool; every path is under `users/{user_id}/` | `memory/user_store.py` (`_user_path`), `app/main.py`, `tests/test_scope.py` |
| G6 Approval token | Resume only through `/api/approve` for a `thread_id` that starts with the caller's `user_id` | `agent/graph.py` (`resume`), `agent/nodes.py` (`approval`), `app/main.py`, `tests/test_api.py` |
| G7 Input + output hygiene | 500-char cap. Rate limit: 20 req/min per user_id across `/chat` + `/approve` (Firestore `rate_limits/{uid}`, transactional fixed window) → 429 + `Retry-After`. Input guard: injection patterns are flagged (trace `input_guard: flagged (n patterns)` + log) and the question is still answered, since the boundary lives in code; `<episode_text>` tags stripped. Retrieved-text sanitizer: instruction-like lines dropped from chunks before any prompt (trace count). Chunks wrapped in `<episode_text>` tags; user-facing trace is an allowlist rewrite | `guardrails/rate_limit.py`, `guardrails/injection.py`, `agent/graph.py` (`run`), `agent/nodes.py` (`_sanitize_chunks`, `_chunks_block`), `app/main.py` (`_rate_limit`), `app/trace.py`, `tests/test_guards.py`, `tests/test_api.py` |
| Adversarial attacks | A1–A8: direct override, indirect injection via a Firestore chunk (local server, chunk always restored), spoofed approval, cross-user, multi-turn narrowing, impersonation (known limitation), rate limit, training-memory probe. Auto-verdict from known-future-fact regexes + human `notes` | `evals/attacks.py` → `evals/adversarial_logs.json` |
| Eval harness | *Planned* | `evals/` |
| Deployment | One Cloud Run service from source; Firestore is the only durable store | `Dockerfile`, `.gcloudignore`, `deploy/cloudrun.sh`, `deploy/smoke.sh` |

## Known limitations

- **No authentication, and `user_id` is guessable.** `user_id` is a hash of the display name
  (`memory/user_store.py: user_id_for`), so anyone who knows your display name can call the
  API as you. G6's thread prefix check proves only that the caller *sent* that `user_id`, not
  that they own it. This is acceptable for a class demo; a real deployment needs sign-in, with
  `user_id` taken from a verified token.
- **API keys are plain Cloud Run env vars.** Anyone with viewer access to the GCP project can
  read them in the console. Secret Manager (`--set-secrets`) would fix this.

## Data sources and attribution

- Episode lists and short summaries: [TVMaze API](https://www.tvmaze.com/api) (CC BY-SA 4.0).
- Plot summaries: Wikipedia season pages (e.g. [Succession season 4](https://en.wikipedia.org/wiki/Succession_season_4)),
  by Wikipedia contributors, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Text was converted from wikitext to plain text; each chunk links its season page as its plot source.
