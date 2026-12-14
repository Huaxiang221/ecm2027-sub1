#!/usr/bin/env bash
set -euo pipefail

# One-click build, smoke-test, export, and Hugging Face upload script for GitHub Codespaces.
# Required environment variable:
#   export HF_TOKEN="hf_..."

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

IMAGE_TAG="ecm27-policy:sub1"
TAR_FILE="ecm27-policy.tar"
SHA_FILE="ecm27-policy.tar.sha256"
HF_REPO_ID="utm-newbie-ecm27/ecm27-policy-sub1"
DUMMY_LOG="/tmp/ecm27_dummy_eval.log"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[ERROR] HF_TOKEN is not set. Please run:" >&2
  echo "  export HF_TOKEN=\"your_huggingface_write_token\"" >&2
  exit 1
fi

echo "==> [1/5] Installing Python dependencies (grpcio, protobuf, numpy, torch, huggingface_hub)..."
python3 -m pip install --quiet --no-cache-dir grpcio protobuf numpy huggingface_hub
if ! python3 -c "import torch" >/dev/null 2>&1; then
  python3 -m pip install --quiet --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "==> [2/5] Building linux/amd64 Docker image: ${IMAGE_TAG}..."
docker build --platform linux/amd64 -f examples/policy_docker/Dockerfile -t "${IMAGE_TAG}" .

echo "==> [3/5] Running 5-second local gRPC smoke test against FakeEnv..."
rm -f "$DUMMY_LOG"
python3 scripts/dummy_eval_server.py --host 0.0.0.0 --port 50000 --num-envs 2 --reset-every 3 >"$DUMMY_LOG" 2>&1 &
SERVER_PID=$!

# Wait up to 15s for dummy_eval_server to start listening
for _ in $(seq 1 30); do
  if grep -q "\[grpc_policy\] listening on" "$DUMMY_LOG" 2>/dev/null; then
    break
  fi
  sleep 0.5
done

if ! grep -q "\[grpc_policy\] listening on" "$DUMMY_LOG" 2>/dev/null; then
  echo "[ERROR] dummy_eval_server.py failed to start. Log:" >&2
  cat "$DUMMY_LOG" >&2 || true
  exit 1
fi

# Run container for 5 seconds (--network host reaches 127.0.0.1:50000 on Linux)
set +e
timeout 5 docker run --rm --name ecm27-policy-smoke --network host \
  -e ECM27_EVAL_ENDPOINT=127.0.0.1:50000 "${IMAGE_TAG}"
RUN_RC=$?
set -e

cleanup
SERVER_PID=""

if [[ $RUN_RC -ne 0 && $RUN_RC -ne 124 ]]; then
  echo "[ERROR] Policy container exited unexpectedly with code $RUN_RC. Dummy server log:" >&2
  cat "$DUMMY_LOG" >&2 || true
  exit "$RUN_RC"
fi

if ! grep -q "\[dummy_eval\] step=" "$DUMMY_LOG" 2>/dev/null; then
  echo "[ERROR] No gRPC Step requests were received by dummy_eval_server.py! Log:" >&2
  cat "$DUMMY_LOG" >&2 || true
  exit 1
fi

echo "Smoke test passed! Sample server log:"
head -n 8 "$DUMMY_LOG"

echo "==> [4/5] Exporting ${TAR_FILE} and computing SHA256..."
docker save -o "${TAR_FILE}" "${IMAGE_TAG}"
sha256sum "${TAR_FILE}" | tee "${SHA_FILE}"
SHA256_HASH="$(awk '{print $1}' "${SHA_FILE}")"

echo "==> [5/5] Uploading ${TAR_FILE} and ${SHA_FILE} to Hugging Face (${HF_REPO_ID})..."
python3 - <<PY
import os
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
repo_id = "${HF_REPO_ID}"
api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

for fname in ("${TAR_FILE}", "${SHA_FILE}"):
    print(f"Uploading {fname} -> {repo_id}...")
    api.upload_file(
        path_or_fileobj=fname,
        path_in_repo=fname,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {fname}",
    )
print("Upload complete.")
PY

echo ""
echo "================================================================="
echo "ALL STEPS SUCCEEDED!"
echo "-----------------------------------------------------------------"
echo "Image Tag       : ${IMAGE_TAG}"
echo "Archive File    : ${TAR_FILE}"
echo "SHA256 Checksum : ${SHA256_HASH}"
echo "HF Repository   : https://huggingface.co/${HF_REPO_ID}"
echo "-----------------------------------------------------------------"
echo "Submission Copy-Paste Info:"
echo "  Repository : ${HF_REPO_ID}"
echo "  File       : ${TAR_FILE}"
echo "  SHA256     : ${SHA256_HASH}"
echo "================================================================="
