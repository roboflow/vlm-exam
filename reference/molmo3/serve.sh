#!/usr/bin/env bash
set -euo pipefail
# Run inside an isolated Linux GPU environment, not the existing GLM environment.
: "${MOLMO3_ROOT:=/workspace/molmo3-trial}"
mkdir -p "$MOLMO3_ROOT/logs"
exec > >(tee -a "$MOLMO3_ROOT/logs/setup-and-server.log") 2>&1
export PYTHONUNBUFFERED=1
python3 -m venv "$MOLMO3_ROOT/venv"
source "$MOLMO3_ROOT/venv/bin/activate"
python -m pip install --upgrade pip
if [ ! -d "$MOLMO3_ROOT/molmo3-vllm/.git" ]; then
  git clone https://github.com/allenai/molmo3-vllm.git "$MOLMO3_ROOT/molmo3-vllm"
fi
git -C "$MOLMO3_ROOT/molmo3-vllm" checkout 55304f3420ddeebeaaf2714eabde78bfcfcedf95
git -C "$MOLMO3_ROOT/molmo3-vllm" rev-parse HEAD > "$MOLMO3_ROOT/source-commit.txt"
python -m pip install "vllm==0.26.0" "vllm-omni==0.26.0" -e "$MOLMO3_ROOT/molmo3-vllm"
python -m pip freeze > "$MOLMO3_ROOT/installed-packages.txt"
export HF_HOME="$MOLMO3_ROOT/hf"
# Access via SSH tunnel; do not expose an unauthenticated public API.
exec vllm-omni serve allenai/Molmo3-4B --omni --served-model-name allenai/Molmo3-4B \
  --revision 59552be9728184f8ed4a852100119619032ee864 \
  --host 127.0.0.1 --port 18080 --dtype bfloat16 \
  --max-model-len 16384 --max-num-batched-tokens 16384 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}'
