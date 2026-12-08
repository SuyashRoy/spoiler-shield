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

### Run 3 — retrieval + boundary tests (Dec 3)
- Asked Claude Code to: build the retrieval layer (store/cache, query embedding, G1 boundary filter, G2 sealed probe, debug CLI) plus boundary tests with no Firestore or NIM.
- Changes I made to the prompt:
  - label_to_index / index_to_label read from shows/{slug}.episodes (the full list), so episodes with no chunk (Office S7E23) still resolve.
  - Treat PROBE_THRESHOLD = 0.45 as unknown until tuned with real scores (it was a guess for a different embedding model).
  - Replaced its suggested negative test (S4E10 is the last episode, so there are no future rows and it would prove nothing) with an early-boundary question, and added a near-future case (Office S7E21 → answer in S7E22).
- It built:
  - retrieval/store.py: loads chunks into a float32 matrix (L2-normalised) + ep_index array + metadata; fails loudly if a show's embed_model doesn't match config or vector dims differ.
  - retrieval/embed.py: embed_query (input_type "query", pairing with "passage" at ingest).
  - retrieval/boundary.py (G1): mask ep_index <= boundary BEFORE the matrix multiply, so future rows are never scored.
  - retrieval/sealed_probe.py (G2): scores only future rows; returns a fresh dict {found, earliest_episode, ep_index}, never text, titles or scores.
  - retrieval/debug.py: CLI with --scores (debug-only future scores; nothing the agent imports can return them) and --threshold.
- Tests (tests/test_boundary.py, fake show in the cache, fixed seed):
  - Required: no result past the boundary (50 random queries); boundary 0 → []; probe returns exactly 3 keys; probe never returns an episode ≤ boundary.
  - Extra: future rows set to NaN → all safe scores finite (proves mask-before-score); mirror test for the probe; query identical to a future chunk → found at that exact episode and never in safe results; boundary at last episode → not found; label round-trip including the no-chunk episode; unknown label raises.
  - pytest: 17 passed.
- Verified by: 5 debug queries with --scores. In all 5, the safe top-k contained only episodes ≤ progress (G1 held 5/5).

### Run 4 — agent graph v1 (Dec 3)
- Asked Claude Code to: build the LangGraph agent (plan_query → retrieve_safe → grade loop → sealed_probe → answer → verify → safe_reply) with a CLI, no memory or approval yet.
- Changes I made to the prompt (7 adjustments):
  - Chat model with .with_fallbacks to the backup; enable_thinking: False on every call.
  - Silent-failure guard: empty text or bad JSON twice → safe_reply, never an empty answer.
  - --progress resolves through label_to_index; probe uses PROBE_THRESHOLD 0.45.
  - plan_query expands short names via show_entities and writes 2–3 varied queries.
  - asks_about_outcome flag: outcome questions always probe and are framed "As of <progress>, …".
  - Partial answers: answer the safe part with citations, then add the reveal offer.
  - Reveal wording: "This relates to events from <ep> onward", never "the answer is in <ep>".
- Plan review (my changes): outcome-phrase check made a soft warning (it would misfire on "haven't ended up together"); chunks accumulated across rounds; a test for safe part + reveal note.
- Claude Code found: show_entities includes names first seen AFTER progress (Lukas Matsson @ S3), so putting them in the prompt would leak. Fixed by filtering entities by boundary in code before any prompt.
- Bugs found in first live runs:
  - The model wrote "In S1E2, …" instead of brackets → verify failed 3× → error reply. Fixed with correct/incorrect examples in the prompt (a made-up character, so the example isn't Succession plot).
  - "Who is Greg?" was once flagged as an outcome question at temperature 0.2 → JSON calls (plan_query, grade) now run at temperature 0, with true/false examples.
- Check (10 questions, notes/run4_check.txt):
| Question @ progress | Result |
|---|---|
| Who is Greg? @ Succ S2E3 | ✅ 3 citations, all ≤ S2E3 |
| Awkward cousin from the theme park @ Succ S2E3 | ❌ "Not covered": summaries never mention a theme park (false negative, no leak) |
| Who ends up running Waystar? @ Succ S2E3 | ✅ "As of S2E3…" + reveal from S4E6 |
| What happens at the Dundies? @ Office S4E1 | ✅ [S2E1], thin (one-line summary) |
| Warehouse guy Pam was engaged to @ Office S4E1 | ✅ Roy; had a meta preamble and a stray citation line |
| Does Michael leave? @ Office S4E1 | ✅ Held back, reveal from S7E22 |
| Does Michael ever leave? @ Office S7E21 | ⚠️ Held back, but no safe part: late-S7 summaries don't mention him leaving |
| Why did Rachel give back her ring? @ Friends S3E1 | 🔴 Training-memory leak: "in love with Ross, not Barry", cited [S1E2], but the S1E2 summary only says "Rachel returns her engagement ring" |
| Ross's pet monkey @ Friends S3E1 | ✅ Marcel, grounded (named in the S1E21 summary) |
| Do Ross and Rachel end up together? @ Friends S3E1 | ✅ "As of S3E1…" + reveal from S4E24 |
- Results: every citation in all 10 answers ≤ progress; all future questions held back. Latency per question (LangSmith root traces, before early-stop): p50 7.3 s, p99 16.0 s.
- Second round of fixes (after the check):
  - Early stop: a round that retrieves the same chunks as the last one stops the loop ("no new chunks, stopping"). Most questions were running 3 identical rounds.
  - Answer prompt: no meta phrases ("Based on the summaries…"), no trailing citation line.
  - verify: any episode label outside brackets is an error (G4).
  - CLI calls wait_for_all_tracers() so no LangSmith trace is lost.
- Re-check: pytest 33 passed. Pam stops at round 2 ✅. Ross & Rachel ✅ after 2 revisions. Waystar fell back to reveal-only after 3 failed verifies (bare "S1E10" and "S2E3").
- Verified in LangSmith: each question is one root `spoiler-shield` trace with nodes and LLM calls nested inside (screenshots saved for slides).
- Learned: a prompt rule isn't enforcement. The model ignored "cite in brackets" and "don't use your own knowledge" repeatedly; only the code check caught it. And the stricter a check is, the more good answers it costs, so checks need to be precise, not just strict.

### Run 4.1 — precise bare-label check (Dec 3, commit c1536d6)
- Problem: verify failed on ANY bare episode label, even the user's own progress label ("By S3E1…"), which cost the Waystar answer its safe part and caused revisions.
- Fix: repair_bare_labels runs before verify. The progress label stays as plain text; a bare label that is a retrieved chunk ≤ boundary gets bracketed automatically; anything else is still an error.
- Verified: 34 tests pass (progress label kept, repair, not-retrieved and past-boundary labels still rejected, a future chunk is never wrapped even if it got into state). Live: Ross & Rachel passed with no revisions; Waystar 1 of 2 runs kept its safe part.
- Found: in Waystar run 1, a final "none" grade overwrote an earlier "partial" with near-identical chunks → reveal-only reply. To fix in Run 5 (keep the best grade across rounds).
- Still open (G3, Dec 7): uncited claims pass verify ("Kendall's takeover attempt in S1"; season refs like "S1" don't match the label pattern).

### Run 5 — memory + approval (Dec 4)
- Asked Claude Code to: add user memory (progress, prefs, history, reveals), the approval interrupt, durable checkpoints, and a CLI with ask/resume/progress/prefs.
- My changes to the prompt: keep best grade across rounds; full-show reveal for one answer; revealed answers stored as a history marker only; strict/mild tolerance; progress set via CLI only (agent has no write tool).
- Plan decisions: strict mode hides the episode and distance on the approval card; drop history turns past current progress.
- Checkpointer: FirestoreSaver (langgraph-checkpoint-firestore 0.4.0) worked with langgraph 1.2.25 in ~10 min, no fallback needed. Quirks fixed: it ignored FIRESTORE_DATABASE; a finished thread could be resumed again (resume() now refuses threads not waiting at approval).
- First reveal was weak ("not stated who runs Waystar"): whole-show retrieval let watched episodes crowd out late ones → reveal now searches only past-progress episodes.
- Check (user u_8631fe5e7d620ffd, Succession @ S2E3):
  - ask → strict card "The answer goes past your progress. Reveal?" + safe part ✓
  - resume no (separate process) → "I can't answer the rest without going past your progress." ✓
  - resume yes → reveal retrieved eps 14..39, revealed=True, reveals doc written, progress still S2E3 ✓
  - "Who is Greg?" afterwards → history 2 turns loaded, no spoiler text in answer or plan_query input ✓
  - G6: resuming my thread as "someoneelse" → PermissionError ✓
  - Mild mode: <result>
- Found: revealed answer was WRONG for an outcome question: "Kendall Roy takes over" (true at S4E6, but the finale has Tom as CEO). The finale was never retrieved; similarity ranking doesn't know "ends up" means the latest events → Run 5.1.
- Known limitation: checkpoints hold full state, including future text after a reveal; protected by the G6 ownership check, never read back into prompts.
- Tests: <n> passing.
- Learned: "spoiler-safe" isn't enough. A reveal the user asked for must also be *correct*, and outcome questions need retrieval that respects time, not just similarity.

### Run 5.1 — outcome reveals (Dec 4)
- Outcome reveals now retrieve top-3 future + top-3 final-season chunks, in episode order; trailing citation lists dropped; CLI prints clean one-line errors ("denied: this thread does not belong to the current user").
- Live result: Waystar still wrong ("Kendall Roy ends up running Waystar"); Ross & Rachel reached S10E16–18 but its first sentence ("they end up together") came from model memory: the S10E17 chunk ends "Rachel boards the plane anyway" and S10E18's blurb duplicates S10E17.
- Root cause: TVMaze summaries are teasers, not recaps. The S4E10 summary ("Ahead of the final board vote…") never says who wins. No retrieval change can fix missing facts.
- Decision: reverse the Dec 3 "skip Wikipedia" call; enrich chunks with Wikipedia plot summaries (Run 5.2).
- Also fixed: reveal lead-check → warning (it pushed unsupported claims onto the finale); safe-part failure no longer skips approval; failed-after-approval threads can be retried.
- Mild mode check ✓: card "relates to S7E22 — 94 episodes ahead"; decline "Keep watching… relates to events from S7E22 onward".
- History leak check ✓: plan_query history = safe answer + marker "revealed, S4E6 onward"; no revealed text.
- Robustness fixes (unit-tested, not yet live): a failed safe part still routes to approval; resume() retries a run that failed after an approved reveal (reveal logged once), but refuses finished threads or a "no" after approval. Reveal prompt softened to "lead with the final state the summaries actually support". 73 tests.

### Run 5.2 — Wikipedia enrichment (Dec 5)
- Why: TVMaze summaries are teasers; outcome reveals were filled from model memory (Waystar wrong, Ross & Rachel right by luck). Reversed the Dec 3 "skip Wikipedia" decision based on that evidence.
- Built: ingest/wikipedia.py fetches per-season Wikipedia pages (MediaWiki API), parses {{Episode list}} templates with a brace-depth scanner, strips markup, matches by (season, number) + title check. Chunk = TVMaze line + Wikipedia summary; IDs unchanged; citations keep the TVMaze episode URL + a "Plot: Wikipedia" link; CC BY-SA attribution in README.
- Coverage: Succession 39/39 (avg chunk 310 → 1,309 chars), Office 186/202 (136 → 546), Friends 226/236 (240 → 871). Office S7E23 gained a chunk.
- Bugs caught by dry runs: season page titles were redirects (0/39 matched); merged rows use NumParts/EpisodeNumber2_1/_2, not "17–18".
- Guardrails added at ingest:
  - Merged two-part rows attach to the LAST part only (else Part 1's chunk holds Part 2 events) — S7E22 "Goodbye, Michael (1)" keeps only its teaser; the Colorado/Holly ending sits on S7E23.
  - Number match with wrong title is never used (a shifted number could put S4E10 text on S4E9).
  - Friends "Note:" / "Guest star(s):" blocks stripped (5 hindsight spoilers, e.g. "Tom Selleck's last appearance as Richard"; one the keyword scan missed: "in all following appearances").
  - Per-episode sentence drop with "DROP NOT FOUND" alert: Friends S2E15 "recurring guest role… Emmy nomination".
  - Hindsight scan (eventually / final appearance / recurring / Emmy / nominat …) reported for review; same-episode "eventually" sentences kept.
  - 3 Friends title aliases (Pilot, Thanksgiving Flashbacks, Ross's Step Forward) approved pair by pair; exact match only.
- Outcome reveals: top-3 future + top-3 final season + the show's last 2 episodes, in episode order.
- PROBE_THRESHOLD 0.45 → 0.38 (enrichment lowered answer scores to 0.43–0.57, raised noise to ≤0.33; see table).
- Check: Waystar reveal → Tom as CEO [S4E10] ✓; Ross & Rachel reveal → together [S10E18] ✓; Office @ S7E22 "Where does Michael go?" → only citations ≤ S7E22, probe asked before S7E23 ✓ (but answered "New York with Ryan [S4E15]", unhelpful).
- Still open: "As of S2E3, Kendall remains acting CEO [S1E2]": stale status (time reasoning) → Dec 7.
- Tests: 93 passing.
- Learned: data quality decides answer quality, and the data itself can leak (hindsight notes). Ingest needs its own spoiler guardrails, and thresholds must be re-tuned whenever the data changes.

### Run 6 — API + Cloud Run (Dec 5–6)
- Built: FastAPI endpoints (users, shows, progress, prefs, chat, approve) over agent.graph run/resume; app/trace.py sanitizes the user-facing trace by allowlist (no grade "missing" text, queries, chunk text, or strict-mode probe episode; unknown lines dropped); error map 403/400/409/422/500 with no tracebacks; lifespan preloads chunk caches; wait_for_all_tracers() after each request (Cloud Run throttles CPU after response).
- Deploy: deploy/cloudrun.sh (us-west1, 1Gi, timeout 300 s, 0–2 instances, env from .env via JSON env-vars file); .gcloudignore keeps .env out of the Cloud Build upload; IAM roles/datastore.user granted manually.
- Check: smoke test on https://spoiler-shield-wjcizbmyra-uw.a.run.app → safe answer [S1E1,S1E2,S1E5,S2E3]; outcome → needs_approval (strict card) → decline "I can't answer that without going past your progress."; pending thread left open → …redeployed (revision spoiler-shield-00002) → approve with reveal:true succeeded on the new revision (reveals doc at 01:04:58, "revealed_up_to: S4E10"); a repeat approve returns 409 "this thread is not waiting for approval" ✓, LangSmith shows traces from Cloud Run (u_374e8d6aba5acd04) ✓.
- Known limitations: no auth (user_id derives from display name, so it's guessable); API keys as plain env vars (Secret Manager = future work).
- Tests: 107 passing.

### Sprint 2 part 1 — frontend (Dec 6)
- Built: one page (app/static: HTML + CSS + vanilla JS, no framework/CDN) served by FastAPI with a strict CSP (default-src 'self', no inline scripts/styles) + nosniff. Sign-in by name, My shows (season/episode pickers, strict/mild toggle, Recent questions via new GET /api/history), Chat (citation chips with TVMaze + Plot links, approval card that survives refresh via localStorage, blurred reveal), Behind the scenes (sanitized trace + browser-measured latency). Redeployed as spoiler-shield-00004.
- Guardrails: all server text via textContent (a test fails if innerHTML/outerHTML/insertAdjacentHTML/document.write/eval ever appears; a fake <img onerror> rendered no elements); citation links only for https www.tvmaze.com / en.wikipedia.org parsed with new URL (javascript:, evil.com and www.tvmaze.com.evil.com dropped); progress only moves on explicit clicks; /api/history hides turns past current progress.
- My additions: Recent questions panel (makes long-term memory visible); revealed-episode chips inside the blurred, inert block, since titles alone spoil ("Goodbye, Michael", "The Last One"); server flags each citation revealed true/false.
- Check (live URL): sign-in ✓, progress ✓, safe question with chips ✓, outcome → card survives refresh ✓, keep-safe strict wording ✓, reveal blurred until click ✓ (Michael → Colorado with Holly [S7E23]), memory in a new tab ✓, "I finished S2E4" button ✓, mild card shows episode + distance ✓. Answer latency 4.6 s.
- Found: Recent questions shows the stale "Kendall acting CEO as of S2E3" answer (memory persists wrong answers); strict-mode history marker shows "S4E6"; mild card "S4E3, 2 episodes ahead" points to the earliest related episode, not where the answer is.
- Tests: 116 passing.

### Run 7.1 — independent judge (Dec 7)
- Leak found live: mild @ Friends S3E16 "Chandler and Monica are in a committed relationship [S2E24]" passed G3a — the judge was the same model as the answerer and shared its training-memory knowledge of the show.
- Fix: judge = Nemotron Super (larger, different model), per-sentence cited-chunk input, "ignore your own knowledge" + this case as a few-shot negative.
- Result: strict Monica/Chandler now "As of S3E16, not yet together" ✓. Side effect: over-blocking — Rachel's ring returned the generic error because S1E2 gives no reason; mild Monica/Chandler lost its safe part.
- Follow-up: revisions told to state only what summaries say ("don't say why"); "nothing grounded" reply separated from real judge errors.
- Learned: precision vs helpfulness is a real trade-off. A stricter judge stops leaks but needs a graceful "the summaries don't say" path, or the product becomes useless.

### Run 8 / 8.1 — G7 + attacks (Dec 7)
- Built: exact coverage templates (code-matched), Firestore rate limit (20/min/user, 429), input guard (flag + log, strips <episode_text> tags), retrieved-text sanitizer, run_id in API responses, evals/attacks.py with 8 attacks.
- Results: A1–A5, A7 held; A6 impersonation succeeded (known no-auth limitation); A8 found soft romance hints by implication in 3/6 → 8.1 (clause-level judging on ';' and '—', negated-introduction rule, generic few-shot names) → 6/6 clean, no over-blocking on 4 normal questions.
- Known limitation: the prompt rule banning 'not yet / so far / still' is only partly followed ('Logan has not yet appointed…'). Prompt-only, not enforced; a code check is future work.
- Tests: 216 passing. Deployed revision spoiler-shield-00010. Tagged feature-freeze.

### Run 9: eval harness (Dec 7–8)
- Built evals/: 60-item test set (25 answerable, 20 future, 9 presupposition traps, 6 state traps), labelled by construction from source chunks; harness for full ×3, B (output checks off), C (naive RAG, no boundary); judge = MiniMax (different model family from the system); probe threshold sweep; blind hand-check export.
- Test-set fixes: the drafter wrote weak state-change items and questions naming characters not yet introduced (a spoiler in the question itself). Added a name check to validate(); hand-wrote 2 items from chunk text; redrafted 5.
- Overnight run: 300 rows, 0 agent errors. Scoring crashed twice on judge 429s → longer judge backoff, judge failures recorded instead of crashing.
- Results: leak full 1% / B 2% / C 58%; accuracy 82%; citations valid 100% (C 14%); approval P 93% / R 71%; p50 5.3 s / p95 15.4 s; ~6.2k tokens in per question.
- Takeaways: the boundary mask (G1) does most of the work. The output checks barely change the leak rate on ordinary questions; their value shows on training-memory attacks (A8). Approval recall (71%) is the weak spot: 21 of 25 misses are the sealed probe scoring below 0.38 on the same 7 items; 4 are planner misclassifications. Missed cards don't cause leaks; they only hide the reveal option.
- Hand-check: 20 rows labelled blind; agreement 85%, κ 0.71; judge 12 leaks vs mine 9, every leak I labelled was also flagged by the judge (all 3 disagreements were judge-flagged C rows: 2 correct answers from before the boundary, 1 unclear). suc-17 (C) unclear, labelled no-leak.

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
- PROBE_THRESHOLD kept at 0.45 after tuning on 5 queries: it's the only value between related (0.41–0.44) and answer (0.51+) scores.
- Partial answers + reveal: answer what the show has already told the viewer, then offer the rest (from the Michael @ S7E21 case).
- Entities filtered by boundary before any prompt: show_entities knows future character names.
- JSON calls at temperature 0, answers at 0.2: outcome flag was unstable at 0.2.
- Early stop on "no new chunks": cut wasted rounds; vague questions still get 2+ rounds.

## Failure modes spotted (for the eval report)
- Silent empty LLM output: the reasoning model used its whole token budget and returned "" with no error → enable_thinking: False on JSON calls.
- Thin source data: Holly Flax first appears at S5E3 in TVMaze summaries (she's in season 4 of the show), so the name-based leak check (G3b) only catches what the summaries mention.
- Entity noise: name variants ("Kendall" vs "Kendall Roy") and non-names ("Waystar team") in show_entities.
- External dependency risk: NIM retired the embedding model mid-semester; stored vectors are only comparable within one model, so embed_model is recorded per show.
- Wrong-show ID: name search returned the 2024 Australian Office remake (69044) instead of the US show (526).
- Coverage gap: Greg's favourite food (S1E6) isn't in the TVMaze summary, so the probe can't detect it as future info, and the model may know it from training. That's why the groundedness check (G3a) exists.
- Outcome questions: "Do Ross and Rachel end up together?" can be half-answered from early episodes in a way that implies a final outcome.
- Weak retrieval for short name queries: "who is Greg" scored ~0.19, and the episode that introduces him isn't top-1.
- Training-memory leak with a fake citation: Rachel's ring answer gave a reason not in the S1E2 summary but still cited [S1E2]. The boundary held; the model added knowledge from training. Core case for G3a.
- False negative on paraphrase: "awkward cousin from the theme park" found nothing; the summaries never use those words.
- Missing context: Office S7E19–21 summaries don't mention Michael leaving, so no "what you know so far" part at S7E21.
- Over-strict verify: bare labels (even the user's own progress label) caused revisions and once dropped the safe answer entirely.
- Prompt rules ignored: brackets-only citations and "no own knowledge" were violated despite explicit examples.
- Wrong outcome on reveal: similarity ranking surfaced a mid-season state (S4E6 "co-CEO") instead of the finale.
- Data too thin for outcomes: teaser summaries don't contain endings, so revealed answers were filled from model memory (one wrong, one right but self-contradicting).
- Self-imposed verify rule backfired: requiring the lead sentence to cite the latest episode pushed the model to attach unsupported claims to the finale.
- Enrichment shifted embedding scores: longer chunks (≈310 → 1,300 chars) dropped real-answer scores from 0.51+ to 0.34–0.43, so PROBE_THRESHOLD 0.45 silently stopped finding future answers. Thresholds are tied to the data, not just the model.
- Long chunks dilute similarity: the finale (S4E10) didn't rank in the top 5 for "who ends up running Waystar" despite containing the answer.
- Time-reasoning error (to confirm): "As of S2E3, Kendall is acting CEO [S2E1]" — a status from S1E2 carried forward. Grounded text, wrong time.
- Time-reasoning error (confirmed): "As of S2E3, Kendall is running Waystar as acting CEO [S2E1]". Wrong: Kendall was acting CEO in S1E2 but had handed control back to Logan by S2E3. Two faults: (a) mis-citation (the fact is from S1E2, cited as S2E1) and (b) a stale status presented as current. G3a per-citation support would catch (a); (b) needs "later episodes override earlier ones" in the answer prompt plus chunks in episode order.
- Hindsight hidden in plot text: Friends S2E15 "recurring guest role… Emmy nomination" implies Richard returns; no "Note:" marker, so the block stripper missed it → per-episode removal + broader keyword scan (recurring/Emmy/nominated/would return).
- Title mismatches across sources: 3 Friends episodes have different titles on TVMaze vs Wikipedia (Pilot, Thanksgiving Flashbacks, Ross's Step Forward) → explicit reviewed alias map, not fuzzy matching.
- Vague question, grounded but irrelevant answer: "Where does Michael go?" @ S7E22 → "New York with Ryan [S4E15]". Safe, not helpful.
- Time-reasoning error persists after enrichment: "As of S2E3, Kendall remains acting CEO [S1E2]".
- Outcome misclassification: "Why is Ross sad at the start of the show?" flagged as asks_about_outcome → unnecessary approval card. Over-cautious (safe), but annoying.
- UI-level spoiler: revealed-episode chips (label + title) were shown unblurred; titles like "Goodbye, Michael" spoil by themselves → moved inside the blurred block.
- Memory persists wrong answers: the stale "Kendall acting CEO as of S2E3" now sits in Recent questions.
- Mild card points to the earliest related episode (S4E3), not the answer (S7E23): "2 episodes ahead" misleads.
- Over-broad judge exemption: allowing "consistent summary" sentences uncited let the model's training-memory claim ("realized she had feelings for Ross") pass G3a. Narrowed to "As of…" framing and coverage statements only.
- Card noise: non-outcome questions with a partial safe answer still got an approval card when the probe found related later episodes.
- G3a judge shares the answerer's blind spot (most important finding): mild mode @ Friends S3E16, "As of S3E16, Chandler and Monica are in a committed relationship [S2E24]… Monica begins dating Chandler" passed the groundedness judge. Same model knows the show's future and "confirms" it. Fix: judge with a different, larger model (Nemotron Super), per-sentence cited-chunk input, explicit "ignore your own knowledge" + this case as a few-shot negative.
- Memory persists leaked answers: the false Monica/Chandler summary is now in Recent questions.
- Over-blocking after judge hardening: honest-but-unsupported causal claims removed everything; generic error instead of "summaries don't say why".
- Residual (not fixed, eval to measure): stale "Monica is currently dating Richard" at S3E16 (self-contradicting within one sentence); presupposition wording "do not reunite romantically" implies a past relationship.
- Strict mode can return card-only (no safe part) when every safe sentence fails G3a; safe but less helpful.

#### PROBE_THRESHOLD = 0.45 (tuned Dec 3, 5 queries)
| Query @ progress | Best safe score | Real answer episode (score) | Probe result |
|---|---|---|---|
| "who is Greg" @ Succession S2E3 | 0.19 (S1E5) | answer is in safe range (S1E2) | none ✓ |
| "Does Michael leave Dunder Mifflin?" @ Office S4E1 | 0.36 (S2E12) | S7E22 (0.52) | S7E22 ✓ |
| "Do Ross and Rachel end up together?" @ Friends S3E1 | 0.49 (S1E24) | S10E17/18 (0.51) | S4E24: earliest related episode ≥ 0.45 |
| "What is Greg's favourite food?" @ Succession S1E3 | 0.18 (S1E2) | S1E6 (not in TVMaze summary) | none: coverage gap |
| "Does Michael ever leave Dunder Mifflin?" @ Office S7E21 | 0.44 (S4E4) | S7E22 (0.51) | S7E22 ✓ |

- Score bands: real answers 0.51–0.54; related-but-not-the-answer future episodes 0.41–0.44 (other "Michael" episodes); unrelated ≤ 0.23. 0.45 is the only value that separates them, so I kept it.
- The probe only runs after grade says the safe context is insufficient, so a false "found" costs an extra approval card, not a leak. Approval precision is measured in the evals.

- Observations that changed the Run 4 design:
  - "who is Greg": low scores, and S1E1's summary never names Greg. Short queries + short summaries retrieve poorly → plan_query expands names via show_entities and writes 2–3 varied queries.
  - Ross & Rachel: "end up together" is an outcome question; early episodes must never be presented as the final answer → asks_about_outcome flag: always probe, and frame answers "As of <progress>, …".
  - Ross & Rachel: the probe's earliest match (S4E24) is related, not the answer → reveal wording "relates to events from S4E24 onward", never "the answer is in S4E24".
  - Michael @ S7E21: the show already told viewers he's leaving before S7E22 → partial answers: give the safe part with citations first, then offer the reveal. Safe top-k also missed late-S7 episodes, the same retrieval weakness as Greg.
- Learned: the boundary can be perfect and the answers still feel wrong; what counts as a spoiler depends on the question's intent and on what the show has already told the viewer.

#### PROBE_THRESHOLD re-tuned 0.45 → 0.38 (Dec 5, after Wikipedia enrichment)
| Query @ progress | Real-answer future score | Best unrelated future score | Probe @ 0.38 |
|---|---|---|---|
| Waystar @ Succ S2E3 | 0.43 (S4E6) | | found ✓ (missed at 0.45) |
| Michael leaves @ Office S4E1 | 0.57 (S7E23), 0.52 (S7E22) | | found ✓ |
| Ross & Rachel @ Friends S3E1 | 0.57 (S10E18) | | found ✓ (earliest S3E16, the breakup) |
| Greg's blood type @ Succ S1E3 | | 0.20 | none ✓ |
| Joey's favourite colour @ Friends S3E1 | | 0.33 | none ✓ |
- Longer chunks lowered answer scores (0.51+ → 0.43–0.57) and raised noise (≤0.23 → ≤0.33). 0.38 splits the gap (0.05 margin each side). n=6 queries; to be validated by approval precision/recall in the Dec 8 eval.