#!/usr/bin/env bash
# Deploy Spoiler Shield to Cloud Run from source (Cloud Build builds the Dockerfile).
# Env vars come from .env, minus GOOGLE_APPLICATION_CREDENTIALS (Cloud Run uses
# its service account) and PORT (set by Cloud Run). Run from the repo root
# with the venv active: ./deploy/cloudrun.sh
set -euo pipefail

SERVICE=spoiler-shield
REGION=us-west1

cd "$(dirname "$0")/.."
[ -f .env ] || { echo "no .env in $(pwd)" >&2; exit 1; }

# .env -> JSON (valid YAML) for --env-vars-file: no quoting problems with commas.
ENV_FILE=$(mktemp)
trap 'rm -f "$ENV_FILE"' EXIT
python - "$ENV_FILE" <<'PY'
import json, sys
from dotenv import dotenv_values
skip = {"GOOGLE_APPLICATION_CREDENTIALS", "PORT"}
env = {k: v for k, v in dotenv_values(".env").items() if v and k not in skip}
json.dump(env, open(sys.argv[1], "w"))
print("env vars:", ", ".join(sorted(env)))
PY
PROJECT=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['GCP_PROJECT'])" "$ENV_FILE")

gcloud run deploy "$SERVICE" --source . --project "$PROJECT" --region "$REGION" \
  --allow-unauthenticated --memory 1Gi --timeout 300 \
  --min-instances 0 --max-instances 2 --env-vars-file "$ENV_FILE" --quiet

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format 'value(status.url)')
SA=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format 'value(spec.template.spec.serviceAccountName)')
if [ -z "$SA" ]; then  # no SA set: Cloud Run uses the default compute service account
  NUM=$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')
  SA="${NUM}-compute@developer.gserviceaccount.com"
fi

echo
echo "URL: $URL"
echo
echo "Service account: $SA"
echo "Make sure it can use Firestore (run this yourself once; this script makes no IAM changes):"
echo "  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$SA --role roles/datastore.user"
