#!/usr/bin/env bash
set -euo pipefail

# End-to-end Linux / WSL2 evaluation & submission check script for ple-forge.
# Prerequisites:
#   1. Docker running with >=16.25 GB RAM and >=40 GB free disk.
#   2. `uv` installed and `harbor==0.20.0 --with websockets` installed.
#   3. `../ple/local.env` containing HF_TOKEN and model/judge proxy credentials.

HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLE_DIR="${1:-${HARNESS_DIR}/../ple}"
ENV_FILE="${2:-${PLE_DIR}/local.env}"

if [[ ! -d "${PLE_DIR}" ]]; then
  echo "error: PLE repo not found at ${PLE_DIR}" >&2
  exit 1
fi
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "error: env file not found at ${ENV_FILE}" >&2
  exit 1
fi

if ! command -v harbor >/dev/null 2>&1; then
  uv tool install harbor==0.20.0 --with websockets
fi

pushd "${PLE_DIR}" >/dev/null
uv run python -m kit validate "${HARNESS_DIR}"
uv run python -m kit check "${HARNESS_DIR}" --cancel-test --env-file "${ENV_FILE}"
uv run python eval/run.py "${HARNESS_DIR}" --env-file "${ENV_FILE}"
uv run python -m kit artifacts "${HARNESS_DIR}"
uv run python eval/run.py --artifacts "${HARNESS_DIR}" --env-file "${ENV_FILE}"
popd >/dev/null

echo "Next steps:"
echo "  1. python scripts/analyze_run.py --dev-set ${PLE_DIR}/eval/dev_set.yaml --out figures ${PLE_DIR}/runs/<run>/results.json"
echo "  2. Update WRITEUP_DRAFT.md with measured results and run scripts/humanize_writeup.py"
echo "  3. git add -A && git commit -m 'PLE harness submission' && git rev-parse HEAD"
