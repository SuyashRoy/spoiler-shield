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
- Asked Claude Code to: <one line>
- It wrote: <files>
- I changed: <what you edited or rejected, and why>
- Verified by: <commands you ran and what you saw>
- Learned: <one line>

## Decisions & why
- <e.g. "Used fallback approval store because FirestoreSaver failed with LangGraph X.Y">

## Failure modes spotted (for the eval report)
- <e.g. "Run 4: answer mentioned S4 plot with no citation — model's training memory">