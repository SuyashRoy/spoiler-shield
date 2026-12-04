# Process notes (raw — becomes PROCESS_LOG.md on Dec 10)

## Tools
- Claude (claude.ai): ideation, build spec, sprint plan
- Claude Code: implementation, one run per session
- Other: NVIDIA NIM ("nvidia/nemotron-3.5-lightning-30b-a3b" as primary and "nvidia/nemotron-3.5-super-vl-120b-a12b" as backup chat model, nvidia/nemotron-3.5-embed-1b), LangSmith, GCP

## Run log

### Run 0 — setup (Dec 3)
- Did: enabled APIs, Firestore ("us-west1", native), keys in .env
- Issues: "nv-embedqa-e5-v5 retired, switched to nvidia/nemotron-3.5-embed-1b".
- Verified: smoke script printed Firestore OK / Chat OK / Embed OK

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


## Decisions & why
- <e.g. "Used fallback approval store because FirestoreSaver failed with LangGraph X.Y">

## Failure modes spotted (for the eval report)
- <e.g. "Run 4: answer mentioned S4 plot with no citation — model's training memory">