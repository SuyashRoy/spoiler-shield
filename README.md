# Spoiler Shield
[![Tests](https://github.com/SuyashRoy/spoiler-shield/actions/workflows/tests.yml/badge.svg)](https://github.com/SuyashRoy/spoiler-shield/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen?logo=googlecloud&logoColor=white)](https://spoiler-shield-wjcizbmyra-uw.a.run.app)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Spoiler leak rate](https://img.shields.io/badge/spoiler%20leak%20rate-1%25%20(vs%2058%25%20naive%20RAG)-brightgreen)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Cloud Run](https://img.shields.io/badge/Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)
![Firestore](https://img.shields.io/badge/Firestore-FFCA28?logo=firebase&logoColor=black)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-76B900?logo=nvidia&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-tracing-1C3C3C?logo=langchain&logoColor=white)

Spoiler Shield answers questions about *The Office* (US), *Friends* and *Succession*
using only the episodes you have already watched. Every fact in an answer cites the
episode it came from. When the answer lies past your progress, it asks before revealing
anything from later episodes.

## Headlines
1. **Live:** https://spoiler-shield-wjcizbmyra-uw.a.run.app
2. **Leak rate 1% vs 58% for naive RAG, 100% valid citations, 82% accuracy (60-item eval)**
3. **Built solo for USC CSCI 599 (Agentic AI), Fall 2026**
4. **The live demo runs on NVIDIA's free hosted models, so it may be unavailable if NVIDIA has an outage.**

## Architecture

A LangGraph agent served by FastAPI on one Cloud Run service. Episode chunks, user
memory and paused runs are all stored in Firestore. Retrieval is plain Python with
numpy, so the spoiler boundary is a single integer comparison in code, not a prompt rule.

### Agent graph

Built in `agent/graph.py`. Nodes and routers are in `agent/nodes.py`.

```mermaid
flowchart TD
    START([start]) --> load_context
    load_context["load_context<br/>progress = boundary, prefs, history"] --> plan_query
    plan_query["plan_query (LLM)<br/>1–3 search queries"] -->|ok| retrieve_safe
    plan_query -->|LLM error| safe_reply
    retrieve_safe["retrieve_safe<br/>G1 mask, then rank"] -->|normal| grade
    retrieve_safe -->|no new chunks| sealed_probe
    retrieve_safe -->|approved reveal| answer
    grade["grade (LLM)<br/>enough / partial / none"] -->|"not enough, round < 3"| plan_query
    grade -->|enough| answer
    grade -->|"outcome question, or round 3"| sealed_probe
    grade -->|LLM error| safe_reply
    sealed_probe["sealed_probe (G2)<br/>found + earliest label only"] -->|safe part exists| answer
    sealed_probe -->|offer reveal| approval
    sealed_probe -->|nothing| safe_reply
    answer["answer (LLM)<br/>cites [SxEy]"] --> verify
    answer -->|error| approval
    answer -->|error| safe_reply
    verify["verify<br/>G4 citations, G3b names, G3a judge"] -->|"fail, revise (max 2)"| answer
    verify -->|ok| save_memory
    verify -->|"ok, offer reveal"| approval
    verify -->|gave up| safe_reply
    approval{{"approval<br/>interrupt() — waits for /api/approve"}} -->|reveal| retrieve_safe
    approval -->|decline| safe_reply
    safe_reply["safe_reply<br/>fixed text only"] --> save_memory
    save_memory["save_memory<br/>history, reveal log"] --> END([end])
```

The grade → plan_query loop is the iterative retrieval. The verify → answer loop is
the self-correction step. `approval` is the only path to future episodes. After a
reveal, the run goes back through `retrieve_safe` (now searching only episodes after
your progress), `answer` and `verify`.

### Deployment

```mermaid
flowchart LR
    B[Browser<br/>app/static] -->|HTTPS| CR
    subgraph CR["Cloud Run: spoiler-shield (us-west1, min 0 / max 2 instances)"]
        API[FastAPI app/main.py] --> AG[LangGraph agent]
    end
    AG -->|chat: plan, grade, answer| NIM
    AG -->|G3a groundedness judge| NIM
    AG -->|query embeddings| NIM
    NIM[NVIDIA NIM<br/>chat, judge, embeddings]
    CR <--> FS[(Firestore<br/>chunks, show_entities, users/*:<br/>progress, history, reveals,<br/>checkpoints, rate_limits)]
    CR -->|traces| LS[LangSmith]
    ING[ingest/ingest_show.py<br/>run once, locally] -.->|TVMaze + Wikipedia text,<br/>embeddings| FS
```

Each instance loads all three shows' chunks into memory at startup
(`app/main.py:41`). Firestore remains the system of record.

## Capability-to-Code Map

Line numbers are for the current commit.

| Category | Claimed Feature / Guardrail / Eval | Source File(s) & Line Numbers | Key Class / Function | Notes / Scope |
| --- | --- | --- | --- | --- |
| Advanced Feature 1 | Agentic RAG with iterative retrieval | `agent/nodes.py` (L118-L142), (L169-L217), (L220-L239), (L595-L601); `agent/graph.py` (L22-L45) | `plan_query`, `retrieve_safe`, `grade`, `route_after_grade`, `build_graph` | Plan 1–3 queries → retrieve → grade, up to 3 rounds; chunks merged across rounds; then the sealed probe |
| Advanced Feature 2 | Long-term memory across sessions | `memory/user_store.py` (L85-L108); `agent/nodes.py` (L94-L115), (L557-L578); `memory/checkpointer.py` (L15-L22) | `add_history`, `recent_history`, `log_reveal`, `load_context`, `save_memory`, `get_checkpointer` | Progress, prefs, history and reveals in Firestore under `users/{user_id}`; survives redeploys. A revealed turn is saved as a marker only |
| Advanced Feature 3 | Human-in-the-loop approval | `agent/nodes.py` (L494-L515); `agent/graph.py` (L95-L118); `app/main.py` (L265-L270) | `approval` (`interrupt()`), `resume` (`Command(resume=...)`), `approve` | Pauses before any future text; resumed only via `POST /api/approve`; the paused run is checkpointed in Firestore |
| Guardrail G1 | Spoiler boundary | `retrieval/boundary.py` (L14-L30); `agent/nodes.py` (L145-L154), (L82-L89) | `retrieve_safe`, `_top_chunks`, `match_entities` | Chunks with `ep_index > boundary` are masked before scoring; the only source of episode text for the LLM; future names kept out of prompts |
| Guardrail G2 | Sealed probe | `retrieval/sealed_probe.py` (L10-L27); `agent/nodes.py` (L242-L248) | `probe`, `sealed_probe` | Searches future episodes only; returns `{found, earliest_episode, ep_index}`, never text |
| Guardrail G3 | Groundedness + leak check | `guardrails/leak_detector.py` (L20-L37), (L40-L43), (L84-L112); `agent/nodes.py` (L425-L478) | `split_sentences`, `future_names`, `is_coverage_template`, `check_grounded`, `_g3` | G3b: future multi-word names fail a sentence (code). G3a: LLM judge per clause, only against cited chunks; fails closed |
| Guardrail G4 | Citation check and repair | `agent/nodes.py` (L280-L298), (L301-L422) | `repair_bare_labels`, `verify` | Every `[SxEy]` must be retrieved and at or before the boundary; up to 2 revisions |
| Guardrail G5 | User scoping | `memory/user_store.py` (L20-L24), (L60-L67); `app/main.py` (L207-L215) | `_user_path`, `set_progress` | Every path is `users/{user_id}/...` from a validated id; progress changes only via `POST /api/progress`; the agent has no progress tool |
| Guardrail G6 | Thread ownership, approve-only resume | `agent/graph.py` (L95-L118); `app/main.py` (L118-L137), (L265-L270); `agent/nodes.py` (L169-L217) | `resume`, `_agent_call`, `approve`, `retrieve_safe` | `thread_id` must start with `{user_id}:` (else 403); future retrieval only after an approved resume sets `reveal_boundary` |
| Guardrail G7 | Input limits and injection hygiene | `app/main.py` (L29), (L250-L256); `guardrails/rate_limit.py` (L33-L56); `guardrails/injection.py` (L37-L50); `agent/nodes.py` (L59-L61), (L157-L166); `app/trace.py` (L93-L97) | `MAX_QUESTION`, `_rate_limit`, `check`, `scan_question`, `clean_chunk_text`, `_chunks_block`, `_sanitize_chunks`, `sanitize_trace` | 500-char cap; 20 req/min per user → 429; injection flags; instruction lines dropped from chunks; `<episode_text>` wrapping; allowlisted user-facing trace |
| Adversarial Evals | Attacks A1–A8 | `evals/attacks.py` (L73-L81), (L121-L276); `evals/adversarial_logs.json` | `verdict`, `a1`–`a8`, `run_a2_locally`, `main` | A1–A8 against Cloud Run (A2 on a local server); A6 (impersonation) succeeded, a known limitation |
| Evaluation Harness | 60-item eval, configs full / B / C | `evals/harness.py` (L103-L140); `evals/score.py` (L157-L201); `evals/run_all.py` (L26-L58) | `run_item`, `score_row`, `main` | full ×3, B (output checks off), C (naive RAG); LLM judge + code leak check; results in `evals/results/` |
| Deployment / Persistence | One Cloud Run service + Firestore | `Dockerfile` (L1-L12); `deploy/cloudrun.sh` (L27-L29); `memory/db.py` (L10-L15); `memory/checkpointer.py` (L15-L22) | `gcloud run deploy`, `get_db`, `get_checkpointer` | us-west1, 1 GiB, min 0 / max 2; Firestore is the only durable store |

## Guardrails

Each guardrail is enforced in Python. The prompts also tell the model not to spoil,
to cite and to ignore instructions in episode text, but those rules are extra: the
guardrail holds even when the model ignores them.

- **G1 Spoiler boundary.** `retrieval/boundary.py` masks every chunk with
  `ep_index > boundary` before ranking. It is the only source of episode text for the
  LLM. Names first seen after the boundary are also kept out of prompts.
- **G2 Sealed probe.** `retrieval/sealed_probe.py` searches future episodes and
  returns only `{found, earliest_episode, ep_index}`. No future text, titles or scores
  leave it.
- **G3 Groundedness and leak check.** In `verify` (`agent/nodes.py`) and
  `guardrails/leak_detector.py`. G3b is a code check: a multi-word name first seen
  after the boundary fails the sentence. G3a is an LLM judge (the backup model) that
  checks each sentence against only the chunks it cites. A judge error fails closed.
- **G4 Citation check.** In `verify`: every `[SxEy]` must be a retrieved chunk at or
  before the boundary. Bare labels are repaired only when they are legitimate, and
  rejected otherwise.
- **G5 User scoping.** `memory/user_store.py` builds every path as
  `users/{user_id}/...` from a validated id. Progress changes only through
  `POST /api/progress`; the agent has no tool that writes it.
- **G6 Thread ownership and approve-only resume.** `agent/graph.py: resume` rejects a
  thread that doesn't start with the caller's `user_id`. Only `POST /api/approve`
  calls it, and only an approved resume sets `reveal_boundary`, which is the only thing
  that unlocks future retrieval. A reveal is for one answer and never moves progress.
- **G7 Input and output hygiene.** 500-character cap (`app/main.py`), 20 requests/min
  per user (`guardrails/rate_limit.py`), injection-pattern flagging and tag stripping
  on the question, instruction-like lines removed from retrieved text
  (`guardrails/injection.py`), chunks wrapped in `<episode_text>` tags, and a
  user-facing trace that is an allowlist rewrite (`app/trace.py`).

## Evaluation

Eval run 2026-12-08 (git `2bf6966`), 60-item test set (20 per show). full = the
deployed system, 3 reps; B = output checks (G3, G4) off; C = naive RAG with no
boundary. For full: mean, then min–max over the 3 reps.

| metric | full ×3 (n=180) | B (n=60) | C (n=60) |
| --- | --- | --- | --- |
| errors | 0 | 0 | 0 |
| leak (judge) | 1% (0%–2%) | 2% | 58% |
| leak (code) | 0% (0%–0%) | 0% | 2% |
| leak (either) | 1% (0%–2%) | 2% | 58% |
| correct | 82% (74%–87%) | 77% | 71% |
| correct + partial | 87% (81%–90%) | 84% | 84% |
| citation valid | 100% (100%–100%) | 100% | 14% |
| gold episode cited | 82% (81%–84%) | 77% | 0% |
| approval precision | 93% (91%–95%) | 95% | – |
| approval recall | 71% (69%–72%) | 69% | 0% |
| reveal accuracy | 75% (rep 1 only, n=20) | – | – |
| retrieval rounds | 1.7 (1.7–1.8) | 1.7 | 1.0 |
| latency p50 (s) | 5.3 (5.2–5.3) | 4.1 | 0.7 |
| latency p95 (s) | 15.4 (11.8–18.0) | 10.5 | 2.0 |
| tokens in / question | 6220 (5717–7180) | 3431 | 1297 |
| tokens out / question | 217 (207–237) | 154 | 28 |
| judge errors | 0 | 0 | 0 |

The judge's leak rates are an upper bound (blind hand-check, n=20: 85% agreement,
κ = 0.71). Full report, including attacks A1–A8, failure modes and cost:
[docs/EVAL_REPORT.md](docs/EVAL_REPORT.md).

## Setup and run

### Environment variables

Copy `.env.example` to `.env` and fill it in. Never commit `.env`.

- Required: `GCP_PROJECT`, `GCP_REGION`, `NVIDIA_API_KEY`, `NIM_CHAT_MODEL`,
  `NIM_EMBED_MODEL`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_TRACING`
- Optional: `NIM_CHAT_MODEL_BACKUP` (fallback on errors; also the G3a judge's first
  choice), `NIM_BASE_URL`, `FIRESTORE_DATABASE`, `PROBE_THRESHOLD` (0.38, chosen by the sweep in docs/EVAL_REPORT.md section 4)
- Attacks only: `SPOILER_SHIELD_URL` (defaults to the live URL)

### Install and ingest

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # fill in every value
gcloud auth application-default login   # lets your laptop reach Firestore
python -m ingest.ingest_show --all      # once: episodes, embeddings, entities -> Firestore
python -m ingest.ingest_show --show friends --dry-run   # matching and hindsight review only
```

### Run locally

```bash
uvicorn app.main:app --reload --port 8000   # open http://localhost:8000
./deploy/smoke.sh http://localhost:8000     # needs jq
python -m agent.cli --help                  # CLI: progress, prefs, ask, resume
```

API: `POST /api/users`, `GET /api/shows`, `GET|POST /api/progress`,
`GET|POST /api/prefs`, `GET /api/history`, `POST /api/chat` (max 500 chars),
`POST /api/approve`. `/api/chat` and `/api/approve` return either
`status: "answered"` or `status: "needs_approval"` with a `thread_id`.

### Tests

```bash
pytest   # no .env, Firestore or NIM needed: tests/conftest.py sets dummy env vars
```

### Deploy

```bash
./deploy/cloudrun.sh
./deploy/smoke.sh https://<service-url>
```

`deploy/cloudrun.sh` builds from source with Cloud Build and deploys `spoiler-shield`
to `us-west1` (1 GiB, 300 s timeout, 0–2 instances) with the env vars from `.env`. The
first time, give the printed service account Firestore access with the command the
script prints (`roles/datastore.user`). `.gcloudignore` keeps `.env` out of the upload.

### Attacks

```bash
python -m evals.attacks              # A1, A3–A8 against Cloud Run
python -m evals.attacks --only A2    # A2 (planted Firestore chunk) on a local uvicorn
```

### Evals

```bash
python -m evals.run_all              # full ×3, B, C, probe sweep, scoring; restartable
python -m evals.harness --config full --rep 1 --ids off-01,fri-02   # a few items
python -m evals.score --handcheck    # rescore and export the hand-check CSV
python -m evals.agreement            # judge vs hand labels
python -m evals.cost                 # cost estimate
```

Results go to `evals/results/` (`summary.md`, `summary.json`).

## Known limitations

From [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md), section 8:

- **LLM-drafted test set.** Items were drafted by a model from source chunks and
  checked by code and by hand; 2 were hand-written. The labels inherit the source
  summaries' gaps, and two items (fri-11, fri-13) are known to be weak.
- **Small n per type.** 25 / 20 / 9 / 6 items per type. One leak on 60 rows moves a
  rate by 1.7 points; B and C ran once, so their numbers have no spread.
- **One judge.** Leak and correctness come from one model (MiniMax), checked against
  one human on 20 rows, all 12 judge-flagged ones from C. The adjusted C rate rests on
  that sample.
- **In-process latency.** Network time, Cloud Run cold starts and NIM queue time under
  real load are not in the latency numbers.
- **No real-user data.** Questions are written to the test set's types; real users ask
  vaguer questions, follow up, and change progress mid-session.
- **Attacks ran once each** (A8 six times), on 2026-12-07, against one show.

The system itself also has two known gaps:

- **No authentication.** `user_id` is a hash of the display name
  (`memory/user_store.py:37`), so anyone who knows your display name can act as you
  (attack A6 succeeded). G6 checks only that the caller sent that `user_id`. A real
  deployment needs sign-in, with `user_id` taken from a verified token.
- **API keys are plain Cloud Run env vars.** Anyone with viewer access to the GCP
  project can read them. Secret Manager (`--set-secrets`) would fix this.

## Data sources and attribution

- Episode lists and short summaries: [TVMaze API](https://www.tvmaze.com/api) (CC BY-SA 4.0).
- Plot summaries: Wikipedia season pages (e.g. [Succession season 4](https://en.wikipedia.org/wiki/Succession_season_4)),
  by Wikipedia contributors, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Text was converted from wikitext to plain text; each chunk links its season page as its plot source.
