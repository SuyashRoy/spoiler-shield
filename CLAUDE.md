# Spoiler Shield — project context
CSCI 599 A4 capstone. Q&A about TV shows (The Office US, Friends, Succession)
that answers only from episodes the user has already watched.

Full spec: docs/SPEC.md. Current sprint plan: docs/SPRINT1.md.

Stack: Python 3.11, LangGraph, FastAPI, google-cloud-firestore, numpy, httpx,
langchain-nvidia-ai-endpoints (NVIDIA NIM chat + embeddings), LangSmith, pytest.
Deployed as ONE Cloud Run service. Firestore is the only durable store.

Hard rules
- The spoiler boundary is enforced in Python, never by prompt. No code path may
  pass text from an episode with ep_index > boundary to the LLM unless the user
  approved a reveal through POST /api/approve.
- The agent has NO tool that writes user progress. Progress changes only via
  POST /api/progress.
- Every Firestore read/write of user data is scoped to the request's user_id.
- In-process caches are fine; Firestore is the system of record.
- Keep it simple: no new dependencies, classes or abstractions beyond what the
  task needs. Ask before adding a library.
- NIM chat calls that must return JSON or short output use
  enable_thinking: False. The model otherwise spends its whole token budget
  on reasoning and returns an empty string with no error.
- Short docstring on every module. Code adapted from the web gets
  "# Adapted from <url> — <reason>".

Layout: app/ agent/ retrieval/ memory/ guardrails/ ingest/ evals/ tests/ deploy/
Config: env vars read in app/config.py — GCP_PROJECT, GCP_REGION, NVIDIA_API_KEY,
NIM_CHAT_MODEL, NIM_CHAT_MODEL_BACKUP (optional; used only via .with_fallbacks on
errors), NIM_EMBED_MODEL, LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGSMITH_TRACING,
PROBE_THRESHOLD.
Episode labels look like "S2E3"; ep_index is one running number per show (S1E1 = 1).

Working agreement
- The developer is learning: after each run, explain in 5–8 bullets what you
  built and why, and point out the lines that enforce a guardrail.
- Work one run at a time from docs/SPRINT1.md. Stop after each run and wait for
  the developer to do the run's Check before starting the next one.
- Never commit .env or any API key.
