#!/usr/bin/env bash
# Lint, types and tests, all at once. Offline by default; --hub adds the 415 GB streaming test.
set -uo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "needs uv: https://docs.astral.sh/uv/"; exit 1; }
uv sync --locked --quiet || exit 1

marker="not hub"
[ "${1:-}" = "--hub" ] && marker="hub or not hub"

logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
names=() pids=()
run() {
  local name=$1; shift
  "$@" >"$logs/$name" 2>&1 &
  names+=("$name") pids+=($!)
}
run lint uv run --no-sync ruff check
run format uv run --no-sync ruff format --check
run types uv run --no-sync mypy
run tests uv run --no-sync pytest -q -n 4 -m "$marker"

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "ok    ${names[$i]}: $(tail -1 "$logs/${names[$i]}")"
  else
    failed=1
    echo "FAIL  ${names[$i]}"
    cat "$logs/${names[$i]}"
  fi
done
exit $failed
