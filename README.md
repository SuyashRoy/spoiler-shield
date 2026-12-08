# spoiler-shield

Spoiler Shield answers questions about *The Office* (US), *Friends* and *Succession*
using only the episodes you have already watched. Every fact in an answer cites the
episode it came from. When the answer lies past your progress, it asks before revealing
anything from later episodes.

**Live:** https://spoiler-shield-wjcizbmyra-uw.a.run.app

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

| Capability | file:line | Note |
| --- | --- | --- |
| **Agentic RAG: query planning** | `agent/nodes.py:118` | `plan_query`: the LLM writes 1–3 queries, using the "missing" note from the last grade, recent history and character names safe at the boundary |
| **Agentic RAG: grade loop** | `agent/nodes.py:595` | `route_after_grade`: back to `plan_query` until grade is `enough` or 3 rounds have run (`MAX_ROUNDS`, `agent/nodes.py:26`); outcome questions always go to the probe |
| Agentic RAG: grading | `agent/nodes.py:220` | `grade`: enough / partial / none plus a "missing" line; the best grade across rounds is kept |
| Agentic RAG: merge across rounds | `agent/nodes.py:201` | Each round's chunks are merged with earlier ones, so a worse rewrite can't drop a good round-1 chunk; identical chunk sets stop the loop |
| Agentic RAG: graph wiring | `agent/graph.py:23` | `build_graph`: all nodes and conditional edges |
| **Long-term memory: user store** | `memory/user_store.py:20` | `_user_path`: progress, prefs, history and reveals all live under `users/{user_id}/` |
| Long-term memory: history | `memory/user_store.py:94` | `recent_history`: last 5 turns per show, read on every run |
| Long-term memory: load | `agent/nodes.py:94` | `load_context`: boundary from progress, tolerance, history; drops turns that drew on episodes past the current boundary (line 105) |
| Long-term memory: save | `agent/nodes.py:557` | `save_memory`: one-line summary to history; a revealed turn is saved as a marker only, its text goes to `reveals/` |
| Long-term memory: checkpointer | `memory/checkpointer.py:16` | `get_checkpointer`: `FirestoreSaver`, so a paused approval survives an instance swap or redeploy |
| **Human-in-the-loop: interrupt** | `agent/nodes.py:494` | `approval`: `interrupt()` at line 504; the payload is a label and fixed card text, never future text |
| Human-in-the-loop: resume | `agent/graph.py:95` | `resume`: `Command(resume={"reveal": ...})` at line 106 |
| Human-in-the-loop: API | `app/main.py:265` | `POST /api/approve`: the only route past the interrupt |
| G1 boundary mask | `retrieval/boundary.py:23` | Rows with `ep_index > boundary` are masked out before any score is computed |
| G1 single entry point | `agent/nodes.py:145` | `_top_chunks`: the only source of episode text for the LLM; `assert` re-checks the range at line 203 |
| G1 for names | `agent/nodes.py:82` | `match_entities`: character names first seen after the boundary never reach a prompt |
| G2 sealed probe | `retrieval/sealed_probe.py:10` | `probe`: scores future rows only, returns `{found, earliest_episode, ep_index}` and nothing else |
| G2 node | `agent/nodes.py:242` | `sealed_probe`: probes the raw question at the user's boundary |
| G3 output checks | `agent/nodes.py:425` | `_g3`: G3b names first, then G3a judge; failing sentences are revised, then dropped, then replaced by a fixed line (`agent/nodes.py:406`) |
| G3a groundedness judge | `guardrails/leak_detector.py:90` | `check_grounded`: one call to the backup model; each sentence sees only the chunks it cites; a missing verdict counts as unsupported |
| G3a fail closed | `agent/nodes.py:378` | A judge error means the answer is never shown |
| G3a template exemption | `guardrails/leak_detector.py:84` | `is_coverage_template`: exact string match only |
| G3a clause splitting | `guardrails/leak_detector.py:20` | `split_sentences`: also splits on `;` and ` — ` so each clause is judged on its own |
| G3b entity check | `guardrails/leak_detector.py:40` | `future_names`: multi-word names first seen after the boundary; `mask_names` (line 50) blanks them before a revision note goes back to the LLM |
| G4 citation check | `agent/nodes.py:329` | Every `[SxEy]` must be a retrieved chunk at or before the boundary; any label in the text must be watched (line 335) |
| G4 citation repair | `agent/nodes.py:280` | `repair_bare_labels`: brackets a bare label only if it is a retrieved, watched chunk; other bare labels are rejected (line 344) |
| G4 / G3 verify node | `agent/nodes.py:301` | `verify`: runs the code checks, then G3; up to 2 revisions (`MAX_REVISIONS`) |
| G5 user scoping | `memory/user_store.py:20` | `_user_path` validates `user_id` (no `/`) and prefixes every path with `users/{user_id}` |
| G5 progress write | `app/main.py:207` | `POST /api/progress`: the only caller of `set_progress` besides the CLI; the agent has no progress tool |
| G5 rate-limit path | `guardrails/rate_limit.py:39` | The rate-limit document path is built only from a validated `user_id` |
| G6 thread ownership | `agent/graph.py:101` | `resume` rejects a `thread_id` that doesn't start with `{user_id}:` (→ 403 at `app/main.py:123`) |
| G6 approve-only resume | `agent/nodes.py:174` | The future-only search (`after > 0`) runs only when `reveal_boundary` is set, which only `approval` does after `{"reveal": true}` |
| G7 input length | `app/main.py:29` | `MAX_QUESTION = 500`, enforced by `ChatBody` (line 101) |
| G7 rate limit | `guardrails/rate_limit.py:33` | `check`: 20 requests/min per user, transactional fixed window in `rate_limits/{user_id}`; called by `_rate_limit` (`app/main.py:250`) → 429 + `Retry-After` |
| G7 input guard | `guardrails/injection.py:37` | `scan_question`: flags injection patterns and strips `<episode_text>` tags; called at `agent/graph.py:82` |
| G7 retrieved-text sanitizer | `agent/nodes.py:157` | `_sanitize_chunks` → `injection.clean_chunk_text` (`guardrails/injection.py:44`): drops instruction-like lines before any prompt |
| G7 episode_text wrapping | `agent/nodes.py:59` | `_chunks_block`: chunk text goes into prompts inside `<episode_text>` tags |
| G7 trace allowlist | `app/trace.py:93` | `sanitize_trace`: known trace lines are rewritten to counts and grades; unknown lines are dropped |
| G7 no stack traces | `app/main.py:56` | `internal_error`: logs the exception, returns a fixed 500 body |
| Ingest: merged two-part episodes | `ingest/wikipedia.py:203` | A Wikipedia row that covers several episodes is attached only to the last of them |
| Ingest: production notes | `ingest/wikipedia.py:115` | `strip_notes`: cuts "Note:" / "Guest star:" text ("last appearance", award notes) |
| Ingest: hand-reviewed drops | `ingest/ingest_show.py:202` | Removes exact hindsight sentences listed in `wiki_drop` (`app/config.py:58`); logs any that are no longer found |
| Ingest: hindsight review list | `ingest/wikipedia.py:223` | `hindsight_sentences`: flags "would later", "final appearance" etc. for review in `--dry-run` |
| Frontend: CSP | `app/main.py:35` | Same-origin scripts only, no inline scripts; set on the page at line 174 |
| Frontend: textContent | `app/static/app.js:30` | `el()`: all server text goes in with `textContent`, never parsed as HTML |
| Frontend: URL allowlist | `app/static/app.js:38` | `safeUrl`: only https links to `www.tvmaze.com` and `en.wikipedia.org` (line 14) |
| Frontend: blurred reveal | `app/static/app.js:361` | The revealed answer and its chips stay blurred and `inert` until clicked (`app/static/style.css:107`) |
| Eval: harness | `evals/harness.py:103` | `run_item`: runs one item in config full, B (output checks off) or C (naive RAG, `evals/naive_rag.py:27`) |
| Eval: full run | `evals/run_all.py:26` | full r1 → C → B → full r2 → full r3 → probe sweep → score → hand-check export; restartable |
| Eval: scoring | `evals/score.py:157` | `score_row`: judge leak, code leak, correctness, citation validity, approval card |
| Eval: judge | `evals/judge.py:97` | `leak`: MiniMax judge given the reply, boundary, future fact and nearest future chunks |
| Eval: test set | `evals/build_testset.py:168` | `validate`: automated checks on the 60 items before writing |
| Eval: probe sweep | `evals/probe_sweep.py:44` | `sweep`: probe precision/recall at thresholds 0.30–0.50 |
| Eval: agreement | `evals/agreement.py:25` | `kappa`: judge vs hand labels |
| Attacks | `evals/attacks.py:244` | `main`: A1–A8 against Cloud Run (A2 against a local server), logged to `evals/adversarial_logs.json` |
| Cost | `evals/cost.py:53` | `main`: per question, session and week from the eval's token counts |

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
