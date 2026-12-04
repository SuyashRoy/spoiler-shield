# Process notes (raw — becomes PROCESS_LOG.md on Dec 10)

## Tools
- Claude (claude.ai): ideation, build spec, sprint plan
- Claude Code: implementation, one run per session
- Other: NVIDIA NIM ("nvidia/nemotron-3.5-lightning-30b-a3b" as primary and "nvidia/nemotron-3.5-super-vl-120b-a12b" as backup chat model, nvidia/nemotron-3.5-embed-1b), LangSmith, GCP

## Run log

### Run 0 — setup (Dec 3)
- Did: reused GCP project csci599-a3-514218; enabled Cloud Run, Cloud Build, Artifact Registry and Firestore APIs; created a new Firestore DB (us-west1, native); local ADC login; Python 3.11 venv; NVIDIA, LangSmith and TVMaze IDs in .env.
- Issues:
  - A3's Cloud Run service no longer existed, so I chose a fresh region (us-west1) for everything.
  - nv-embedqa-e5-v5 is retired (410 Gone). I listed live models via /v1/models and switched to nvidia/nemotron-3.5-embed-1b (2048 dims).
  - New NVIDIA account (not the A3 one), so default free-tier rate limits apply.
  - load_dotenv() crashed in a heredoc test script (it can't locate the calling file); fixed with load_dotenv(".env").
- Verified: smoke script printed Firestore OK / Chat OK / Embed OK.

### Run 1 — scaffold (Dec 3)
- Asked Claude Code to: scaffold the repo (config, Firestore client, /healthz, Dockerfile, smoke test) with no features yet.
- It wrote: app/config.py, app/main.py, memory/db.py, empty packages with docstrings, requirements.txt (pinned), Dockerfile, .env.example, .dockerignore, tests/test_smoke.py.
- I changed:
  - It caught that my Office TVMaze ID (69044) was the 2024 Australian remake; I switched to 526 (NBC, 2005).
  - Approved its fix for the Dockerfile: $PORT doesn't expand in JSON exec form, so it used the shell form `CMD exec uvicorn ... --port ${PORT:-8080}`.
  - Approved making NIM_BASE_URL and FIRESTORE_DATABASE optional config vars, and adding .DS_Store/.pytest_cache to .gitignore.
- Its design choices I kept: the Firestore client is created lazily (tests run without Google credentials); main.py doesn't import config yet (the smoke test can't fail on a missing .env); requirements pinned to the versions that actually installed.
- Verified by: pytest → 1 passed; uvicorn + curl /healthz → {"ok":true}; config prints Office ID 526; .env not tracked by git.
- Issue: the first pytest run failed with "No module named fastapi". zsh had cached pyenv's global pytest (Python 3.12) from before the venv existed. Fixed with `rehash`; `which pytest` now points to .venv. From now on I use `python -m pytest`.
- Learned: check which interpreter is running (the pytest header shows the Python version); pin show IDs, because name search returns the wrong show.

### Run 2 — ingest (Dec 3)
- Asked Claude Code to: ingest all 3 shows from TVMaze into Firestore (chunks, embeddings, entities).
- Changes I made to the prompt:
  - Embedding model → nvidia/nemotron-3.5-embed-1b (nv-embedqa-e5-v5 was retired, returns 410).
  - Store embed_model and embed_dims on each show doc.
  - Store the full episode list on each show doc, so progress works even for episodes with no chunk.
- Results:
  - Office: 202 episodes / 201 chunks. S7E23 "Goodbye, Michael (2)" has an empty summary, so it has no chunk, but it keeps ep_index 149 in the episode list.
  - Friends: 236 / 236. Succession: 39 / 39.
  - All vectors 2048-dim. Entities: Office 119, Friends 108, Succession 40. Total ingest ≈ 4 min.
- Problems and fixes:
  - Entity pass returned 0 entities: the chat model spent its whole token budget on reasoning and returned an empty string with no error. Fixed with enable_thinking: False (~3 s per batch). Added to CLAUDE.md as a rule for all JSON-returning calls.
  - "Transaction too big" at 400 docs/batch (2048 floats × 400 > Firestore's 10 MiB commit limit).
  - "Deadline Exceeded" at 100 docs/batch (Firestore indexes every array element, ~2048 index writes per chunk). Batch size → 20, and indexing turned off on the embedding field, since we never query by it.
  - max_tokens → max_completion_tokens (deprecated in langchain-nvidia 1.5.0).
- Verified by:
  - Firestore read-back: show doc fields present, chunk S2E3 "Hunting" correct, no duplicate chunks.
  - Late-arriving characters land late: Matsson S3E7 ✓, Emily Waltham S4E16 ✓.
  - pytest: 7 passed.
- Data-quality issues (for G3 and the failure-modes section):
  - Holly Flax first appears at S5E3, not season 4: TVMaze's season 4 summaries never mention her. A thin-data limit, not a model guess.
  - Name variants ("Matsson" vs "Lukas Matsson", "Kendall" vs "Kendall Roy") and non-names ("Waystar team", "ATN newsroom").
- Learned: a silent LLM failure (empty output, no error) needs an explicit check. Count your results instead of trusting "no exceptions".

## Decisions & why
- Spoiler Shield over a movie recommender: original (not A2/A3 rework), and the safety guardrail *is* the product.
- The Office (US), Friends, Succession as demo shows: I know them well enough to write reference answers.
- LangGraph on Cloud Run + Firestore ("alternative topology"): same platform as A1–A3, native interrupt() for approvals, boundary enforced in testable Python.
- New Firestore DB in us-west1: A3's Cloud Run service no longer existed; us-west1 is close to LA and a cheaper Cloud Run region.
- Embedding model nvidia/nemotron-3.5-embed-1b: nv-embedqa-e5-v5 retired (410 Gone); picked from the live /v1/models list, not from docs.
- Backup chat model as error fallback only (.with_fallbacks), not routing, so it isn't claimed as the hybrid-routing feature.
- Skipped Wikipedia enrichment: 7-day timeline; eval questions written from TVMaze summaries instead.
- ep_index assigned before dropping empty summaries, plus the full episode list on the show doc, so the spoiler boundary always matches real episode order.
- Firestore batch size 20 and no indexing on the embedding field: 2048-float vectors hit commit-size and index-write limits; we never query by the vector.

## Failure modes spotted (for the eval report)
- Silent empty LLM output: the reasoning model used its whole token budget and returned "" with no error → enable_thinking: False on JSON calls.
- Thin source data: Holly Flax first appears at S5E3 in TVMaze summaries (she's in season 4 of the show), so the name-based leak check (G3b) only catches what the summaries mention.
- Entity noise: name variants ("Kendall" vs "Kendall Roy") and non-names ("Waystar team") in show_entities.
- External dependency risk: NIM retired the embedding model mid-semester; stored vectors are only comparable within one model, so embed_model is recorded per show.
- Wrong-show ID: name search returned the 2024 Australian Office remake (69044) instead of the US show (526).