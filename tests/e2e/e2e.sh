#!/usr/bin/env bash
# End-to-end quality gate against the running Docker Compose stack.
# Exercises: UI served -> PHP gateway -> Python ML service, auth, catalog, research inference, result submission.
set -uo pipefail
UI="${UI_URL:-http://localhost:${FRONTEND_PORT:-80}}"
API="${API_URL:-http://localhost:${BACKEND_PORT:-8080}}"
FAIL=0; PASS=0
EMAIL="e2e-$(date +%s)-$RANDOM@example.com"

ok()   { PASS=$((PASS+1)); echo "  PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "  FAIL  $1"; echo "        $2" | head -c 400; echo; }
# check <name> <expected-status> <jq-filter-that-must-be-true> <curl args...>
check() {
  local name="$1" want="$2" filter="$3"; shift 3
  local out status body
  out=$(curl -s -w '\n%{http_code}' "$@")
  status="${out##*$'\n'}"; body="${out%$'\n'*}"
  LAST_BODY="$body"
  if [[ "$status" != "$want" ]]; then bad "$name (HTTP $status, want $want)" "$body"; return; fi
  if [[ -n "$filter" ]] && ! jq -e "$filter" >/dev/null 2>&1 <<<"$body"; then bad "$name (assertion: $filter)" "$body"; return; fi
  ok "$name"
}

echo "== Waiting for stack at $UI / $API"
for i in $(seq 1 60); do curl -fs "$API/api/health" >/dev/null && break; sleep 3; done

echo "== Health & UI"
check "PHP gateway health reaches ML service" 200 '.status=="ok" and .ml_service.status=="ok"' "$API/api/health"
check "Angular UI is served" 200 '' -o /dev/null "$UI/"
html=$(curl -s "$UI/"); [[ "$html" == *"<app-root"* ]] && ok "UI index contains <app-root>" || bad "UI index contains <app-root>" "${html:0:200}"
check "UI nginx proxies /api to PHP" 200 '.status=="ok"' "$UI/api/health"

echo "== CORS"
cors=$(curl -s -o /dev/null -D - -X OPTIONS -H 'Origin: http://example.org' -H 'Access-Control-Request-Method: POST' "$API/api/auth/login")
grep -qi '^access-control-allow-origin:' <<<"$cors" && ok "CORS preflight returns Allow-Origin" || bad "CORS preflight" "$cors"

echo "== User registration / login"
check "Register user" 201 '.token|length==64' -X POST -H 'Content-Type: application/json' \
  -d "{\"name\":\"E2E\",\"email\":\"$EMAIL\",\"password\":\"secret123\",\"movielens_user_id\":42}" "$API/api/auth/register"
check "Duplicate registration rejected" 409 '.error' -X POST -H 'Content-Type: application/json' \
  -d "{\"name\":\"E2E\",\"email\":\"$EMAIL\",\"password\":\"secret123\"}" "$API/api/auth/register"
check "Wrong password rejected" 401 '.error' -X POST -H 'Content-Type: application/json' \
  -d "{\"email\":\"$EMAIL\",\"password\":\"wrongpass\"}" "$API/api/auth/login"
check "Login" 200 '.user.movielens_user_id==42' -X POST -H 'Content-Type: application/json' \
  -d "{\"email\":\"$EMAIL\",\"password\":\"secret123\"}" "$API/api/auth/login"
TOKEN=$(jq -r '.token // empty' <<<"$LAST_BODY")
check "Session lookup (/me)" 200 '.user.name=="E2E"' -H "Authorization: Bearer $TOKEN" "$API/api/auth/me"

echo "== Catalog listing & details"
check "Catalog lists movies, users, genres" 200 '(.movies|length)>100 and (.users|length)==943 and (.genres|length)>10' "$API/api/catalog"
check "Prediction for a catalog item (details)" 200 '.movie.movie_id==50 and (.predicted_rating>=1 and .predicted_rating<=5)' \
  -X POST -H 'Content-Type: application/json' -d '{"user_id":42,"movie_id":50}' "$API/api/predict"
check "Unknown movie -> 404" 404 '.error' -X POST -H 'Content-Type: application/json' -d '{"user_id":42,"movie_id":999999}' "$API/api/predict"

echo "== Research inference (ADAF-Rec)"
check "Baseline SVD recommendations" 200 '(.recommendations|length)==5' -X POST -H 'Content-Type: application/json' -d '{"user_id":42,"limit":5}' "$API/api/recommendations"
check "ADAF-Rec recommendations" 200 '(.recommendations|length)==5' -X POST -H 'Content-Type: application/json' -d '{"user_id":42,"limit":5}' "$API/api/adaf/recommendations"
check "ADAF vs SVD vs KNN comparison" 200 '(.svd|length)==5 and (.knn|length)==5 and (.adaf|length)==5' -X POST -H 'Content-Type: application/json' -d '{"user_id":42,"limit":5}' "$API/api/adaf/compare"
check "Audience segments" 200 '(.segments|length)>=2' "$API/api/adaf/segments"
check "Evaluation metrics" 200 'type=="object"' "$API/api/adaf/evaluation"
check "Invalid input rejected" 400 '.error' -X POST -H 'Content-Type: application/json' -d '{"user_id":"x"}' "$API/api/adaf/recommendations"

echo "== Result submission"
check "Submission requires auth" 401 '.error' -X POST -H 'Content-Type: application/json' -d '{"movie_id":50}' "$API/api/submissions"
check "Submit prediction result" 201 '.submission.movie_id==50 and .submission.predicted_rating>0' \
  -X POST -H 'Content-Type: application/json' -H "Authorization: Bearer $TOKEN" -d '{"movie_id":50}' "$API/api/submissions"
check "Submission persisted & listed" 200 '(.submissions|length)==1 and .submissions[0].movie_id==50' -H "Authorization: Bearer $TOKEN" "$API/api/submissions"

echo
echo "E2E result: $PASS passed, $FAIL failed"
[[ $FAIL -eq 0 ]]
