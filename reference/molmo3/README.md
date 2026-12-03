# Molmo 3 4B on RunPod — RF-ODv2

This directory isolates the GPU server dependencies. Molmo is evaluated as a VLM
with the canonical RF-ODv2 prompt and parser, not as a SAM/YOLO reference detector.
Only detection is run: no OCR, QA, overall quality score, or invented low/high pair.
The single `disabled` arm means no reasoning control is sent. Token-based cost is
unknown; RunPod bills GPU time, including setup and idle time.

## Model and protocol

- [Official model card](https://huggingface.co/allenai/Molmo3-4B) documents
  `Point to ...`, `Segment ...`, and 3D boxes. Points and masks use native heads;
  it does not document a native 2D bounding-box JSON schema.
- This experiment requests canonical `box_2d: [x_min, y_min, x_max, y_max]`
  and `label`, in original-image pixels. It does not convert segmentation masks
  to boxes, send annotations to the server, or customize the dataset prompt.
  The class vocabulary is supplied by the existing benchmark protocol.
- [Pinned model configuration](https://huggingface.co/allenai/Molmo3-4B/blob/59552be9728184f8ed4a852100119619032ee864/config.json)
  limits context to 16,384 tokens. The normal benchmark output allowance of
  128,000 cannot fit. This run explicitly uses **8,192 output tokens**, leaving
  room for the image and prompt. No reasoning tokens are requested.
- `detection-v2.json` records the model/plugin revisions, server versions,
  hardware, context length, precision, and greedy decoding. These settings are
  included in the benchmark configuration fingerprint. Credentials and endpoint
  addresses are environment variables, never result metadata.
- Original images are sent as lossless PNG without client resizing. The model's
  own pinned processor performs its normal image tiling.
- [Official serving plugin](https://github.com/allenai/molmo3-vllm/tree/55304f3420ddeebeaaf2714eabde78bfcfcedf95)
  runs locally on the pod; only SSH is exposed publicly.

## Run

From the repository root, install the benchmark with `uv sync --extra dev`.
Export `RUNPOD_API_KEY` and `ROBOFLOW_API_KEY` in your shell. Do not copy `.env`
to the pod. Start a billable worker and save its ID:

```bash
mkdir -p working-runs
uv run python reference/molmo3/runpod.py create \
  --public-key ~/.ssh/id_ed25519.pub --output working-runs/molmo3-pod.json
uv run python reference/molmo3/runpod.py status --pod-id POD_ID
```

Use the public TCP mapping for private port 22 as `SSH_PORT` and `SSH_IP`.
Copy the server script and start it (installation and weight downloads take time):

```bash
scp -P SSH_PORT reference/molmo3/serve.sh root@SSH_IP:/tmp/serve-molmo.sh
ssh -p SSH_PORT root@SSH_IP \
  'nohup bash /tmp/serve-molmo.sh > /tmp/molmo.log 2>&1 < /dev/null &'
ssh -p SSH_PORT root@SSH_IP 'tail -f /tmp/molmo.log'
```

In another terminal, open a tunnel and keep it running:

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -p SSH_PORT -L 18080:127.0.0.1:18080 root@SSH_IP
```

Once `/v1/models` lists `allenai/Molmo3-4B`, run a separate 50-case format probe:

```bash
export OPENAI_COMPATIBLE_BASE_URL=http://127.0.0.1:18080/v1
curl -fsS "$OPENAI_COMPATIBLE_BASE_URL/models"
set -o pipefail
PYTHONUNBUFFERED=1 uv run vlm-exam run --task detection --models molmo3-4b \
  --effort disabled --profile reference/molmo3/detection-v2.json \
  --max-samples 50 --concurrency 2 --output-directory working-runs/molmo3-probe \
  2>&1 | tee working-runs/molmo3-probe.log
```

After inspecting the probe, the full run evaluates all 600 cases and publishes
only a complete archive. Use a distinct output directory:

```bash
PYTHONUNBUFFERED=1 uv run vlm-exam run --task detection --models molmo3-4b \
  --effort disabled --profile reference/molmo3/detection-v2.json \
  --concurrency 2 --output-directory working-runs/molmo3-full \
  2>&1 | tee working-runs/molmo3-detection.log
```

Monitor `working-runs/molmo3-full/molmo3-4b__disabled/status.json` for progress.
Repeat the identical command to resume infrastructure failures; completed model
responses are retained. A parser fix uses `detection-v2 reparse-run`, without new
inference. Do not publish a 50-case probe as a full run.

Stop **your own pod** immediately when finished or when an error requires local
work. Download logs and any desired environment snapshot before stopping: this
configuration uses an ephemeral container disk, so resuming may require setup
again. GPU billing stops, but consult RunPod for remaining storage charges.

```bash
uv run python reference/molmo3/runpod.py stop --pod-id POD_ID
uv run python reference/molmo3/runpod.py status --pod-id POD_ID
```

Arrange a bounded stop deadline when running unattended. Never stop another
experiment's pod. This helper does not enumerate or mutate other pods.

## Transport diagnostic

The initial two-request streaming probe stalled without completing any response
and made `/health` unresponsive. Its incomplete local directory is not published.
The adapter uses non-streaming Chat Completions, preserving the complete raw
response, model identity, usage, finish reason, and elapsed time. The request
profile records `stream: false`. This is a transport workaround, not a change to
the canonical prompt or scoring.
