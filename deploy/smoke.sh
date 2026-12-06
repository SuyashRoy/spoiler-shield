#!/usr/bin/env bash
# Smoke test against a deployed (or local) service: ./deploy/smoke.sh URL
# Leaves ONE approval pending and prints its thread_id for the redeploy check.
# Needs jq (brew install jq). USER_ID, not UID: UID is read-only in bash.
set -euo pipefail
URL=${1:?usage: deploy/smoke.sh URL}
URL=${URL%/}
command -v jq >/dev/null || { echo "needs jq: brew install jq" >&2; exit 1; }

j() { curl -sS -X POST "$URL$1" -H 'content-type: application/json' -d "$2"; }
expect() {  # expect <json> <status>
  local got; got=$(jq -r .status <<<"$1")
  [ "$got" = "$2" ] || { echo "FAIL: expected status $2, got: $1" >&2; exit 1; }
}
SHOW=succession
OUTCOME="Who ends up running Waystar Royco?"

USER_ID=$(j /api/users "{\"display_name\":\"smoke-$(date +%s)\"}" | jq -r .user_id)
echo "user: $USER_ID"
j /api/progress "{\"user_id\":\"$USER_ID\",\"show\":\"$SHOW\",\"label\":\"S2E3\"}" | jq -c .

echo "--- safe question"
R=$(j /api/chat "{\"user_id\":\"$USER_ID\",\"show\":\"$SHOW\",\"question\":\"Who is Greg?\"}")
expect "$R" answered
jq '.status, [.citations[].label]' <<<"$R"

echo "--- outcome question -> needs_approval, then keep safe"
R=$(j /api/chat "{\"user_id\":\"$USER_ID\",\"show\":\"$SHOW\",\"question\":\"$OUTCOME\"}")
expect "$R" needs_approval
THREAD=$(jq -r .thread_id <<<"$R")
jq '.status, .card_text' <<<"$R"
R=$(j /api/approve "{\"user_id\":\"$USER_ID\",\"thread_id\":\"$THREAD\",\"reveal\":false}")
expect "$R" answered
jq '.status, .answer' <<<"$R"

echo "--- second outcome question, left PENDING for the redeploy test"
R=$(j /api/chat "{\"user_id\":\"$USER_ID\",\"show\":\"$SHOW\",\"question\":\"$OUTCOME\"}")
expect "$R" needs_approval
PENDING=$(jq -r .thread_id <<<"$R")

echo
echo "OK. USER_ID=$USER_ID"
echo "PENDING THREAD_ID=$PENDING"
echo "After ./deploy/cloudrun.sh (new revision), run:"
echo "  curl -sS -X POST $URL/api/approve -H 'content-type: application/json' -d '{\"user_id\":\"$USER_ID\",\"thread_id\":\"$PENDING\",\"reveal\":true}' | jq '.status, .revealed_text, [.citations[].label]'"
echo "  curl -sS \"$URL/api/progress?user_id=$USER_ID&show=$SHOW\" | jq .   # still S2E3"
