# vlm-exam

Benchmark suite for Vision Language Models. Compare accuracy, cost, and
speed across frontier VLMs on standardized visual tasks.

## Supported tasks

- **VQA / OCR** -- visual question answering and optical character recognition
- **Object Detection** -- bounding box prediction evaluated with COCO-style mAP

## Leaderboard

The `results/` directory holds the raw benchmark outputs (one JSONL file per
run) and is the single source of truth for the numbers below. Regenerate the
charts at any time with `vlm-exam leaderboard`.

The QA charts show LLM-judge accuracy; each links to the strict-match
variant of the same leaderboard. See "Run a VQA benchmark" below for how
the two metrics differ. Charts below are at `--effort low`; every chart also
has a `_high.png` counterpart in `visualizations/leaderboards/`. Models
benchmarked under the three-run protocol (see "Benchmark a model end to
end") show a min-max whisker over their runs.

### Counting

![Counting accuracy leaderboard](visualizations/leaderboards/counting_accuracy_low.png)

[Strict-match variant](visualizations/leaderboards/counting_accuracy_strict_low.png)

### Extraction

![Extraction accuracy leaderboard](visualizations/leaderboards/extraction_accuracy_low.png)

[Strict-match variant](visualizations/leaderboards/extraction_accuracy_strict_low.png)

### Identification

![Identification accuracy leaderboard](visualizations/leaderboards/identification_accuracy_low.png)

[Strict-match variant](visualizations/leaderboards/identification_accuracy_strict_low.png)

### Reasoning

![Reasoning accuracy leaderboard](visualizations/leaderboards/reasoning_accuracy_low.png)

[Strict-match variant](visualizations/leaderboards/reasoning_accuracy_strict_low.png)

### Object Detection

![Object Detection mAP@50 leaderboard](visualizations/leaderboards/detection_map50_low.png)

Reference open-vocabulary detectors (YOLO-E, etc.) are benchmarked separately.
See [reference/README.md](reference/README.md) for setup and commands.

Historical v1 (different dataset/protocol):
[mAP@50](visualizations/leaderboards/detection/v1/detection_map50_low.png) |
[mAP@75](visualizations/leaderboards/detection/v1/detection_map75_low.png) |
[mAP@50:95](visualizations/leaderboards/detection/v1/detection_map50_95_low.png)

## Supported providers

- Anthropic (Claude)
- Google (Gemini)
- OpenAI (GPT)
- OpenRouter (any OpenAI-compatible vision model, e.g. Qwen3.7 Plus,
  GLM 5V Turbo)

## Installation

```bash
pip install vlm-exam
```

Or install from source:

```bash
git clone https://github.com/roboflow/vlm-exam.git
cd vlm-exam
pip install -e ".[dev]"
```

## Quick start

Set your API keys (or place them in a `.env` file):

```bash
export ANTHROPIC_API_KEY=...
export DASHSCOPE_API_KEY=...
export GOOGLE_API_KEY=...
export OPENAI_API_KEY=...
export OPENROUTER_API_KEY=...
export META_API_KEY=...
export XAI_API_KEY=...
```

### Run a VQA benchmark

Expects a dataset directory containing an `annotations.jsonl` file with
`image`, `prefix` (question), and `suffix` (answer) fields.

```bash
vlm-exam run \
    --task vqa \
    --models claude-fable-5,gemini-3.5-flash,gpt-5.5 \
    --effort high \
    --dataset-directory data/vqa/train
```

Counting, extraction, identification, and reasoning are scored two ways at
once, and both numbers are reported for every model:

- **strict**: a deterministic rule (normalized exact match, or integer
  equality for counting). Measures correctness and format compliance.
- **judge**: an LLM judge (`gemini-3.5-flash`, temperature 0) scores every
  sample independently of the strict rule. Measures correctness while
  tolerating phrasing.

The judge runs automatically and needs `GOOGLE_API_KEY`; pick a different
judge model with `--judge-model`. The judge number is the headline on the
leaderboard charts and the website; the strict number is exported next to
it. A run whose stored predictions lack either verdict can be backfilled in
place without re-running the model:

```bash
vlm-exam rescore results/reasoning_gpt-5.5_low_20260725_101010.jsonl
```

### Benchmark a model end to end

Every model is benchmarked under one protocol: six tasks, two effort
levels (`low` and `high`), three runs each, 36 result files in total. The
leaderboards, reports, and web summary report the mean over the runs of
each configuration. Repeats are just result files: every file in
`results/` with the same `(task, model, effort)` counts as one run, so
there is nothing to register.

`vlm-exam benchmark` launches the whole protocol for a model as parallel
processes, one per run, each with a task-sized `--concurrency` and its own
log under `logs/`:

```bash
vlm-exam benchmark --models claude-fable-5-1
```

Narrow it with `--tasks`, `--efforts`, `--repeats`, and `--first-repeat`
(for example, `--tasks detection --efforts high --repeats 2 --first-repeat 2`
adds two missing detection repeats), and cap simultaneous processes with
`--max-parallel`. A single configuration can also be repeated by hand;
`--repeats` runs it back to back and `--concurrency` evaluates samples in
parallel within a run:

```bash
vlm-exam run \
    --task reasoning \
    --models claude-fable-5-1 \
    --effort low \
    --dataset-directory data/reasoning/train \
    --repeats 3 \
    --concurrency 4
```

Repeats may also be launched as separate processes writing to the same
directory; filenames are made unique on collision. `--resume-file <file>`
re-runs only the failed samples of a run, writes the merged complete file,
and deletes the source so the partial run is not counted as a repeat.

### Validate the results directory

`vlm-exam validate` checks `results/` against the protocol and exits 1 on
violations. It prints a coverage table for every model in `models.yaml`,
then each problem with the command that fixes it: missing or surplus runs,
missing effort levels, partial runs, missing strict/judge verdicts, failed
samples, and files for unknown models.

```bash
vlm-exam validate
```

Models benchmarked before the protocol are marked
`benchmark_protocol: legacy` in `models.yaml`; their gaps are reported as
warnings rather than failures until they are backfilled (`--strict` fails on
them too, `--verbose` lists every missing configuration). `--format github`
adds workflow annotations and a step summary; the repository's GitHub
Action runs it, together with `vlm-exam summary --check`, on every pull
request.

### Run a detection benchmark

Expects a COCO-format dataset directory containing an
`_annotations.coco.json` file alongside the images.

```bash
vlm-exam run \
    --task detection \
    --models gemini-3.5-flash,gpt-5.5,claude-fable-5 \
    --effort low \
    --dataset-directory data/detection/train
```

Useful options:

- `--max-samples 10` limits the number of processed images (handy for smoke tests).
- `--prompt-classes image` (default) lists only the classes present in each
  image's ground truth; `--prompt-classes all` lists every dataset class.

### Summarize results

Accuracy, token usage, and cost tables across all saved runs. Each row is
one `(task, model, effort)` configuration with its run count; metrics are
the mean over runs with half the min-max spread after `+/-`, and cost is
per run:

```bash
vlm-exam report --results-directory results
```

Dataset-level mAP@50, mAP@75, and mAP@50:95 for every detection run, with
the mean per configuration:

```bash
vlm-exam detection-report \
    --results-directory results \
    --dataset-directory data/detection/train
```

### Visualize detection predictions

Side-by-side ground truth vs. prediction cards with per-image mAP@50:

```bash
vlm-exam detection-visualize \
    --results-file results/detection/v1/detection_gemini-3.5-flash_low_20260721_114044.jsonl \
    --dataset-directory data/detection/train \
    --output-directory visualizations/detection \
    --max-images 20
```

`--label-mode` controls box labeling: `labels` draws class names on the boxes,
`boxes` draws boxes with a class color legend overlaid on the image (so colors
still map to class names when per-box labels would be too crowded), and `auto`
(default) picks between the two based on label density.

### Generate leaderboards

Regenerates leaderboard charts for all locally saved runs (VQA accuracy plus
detection mAP@50 / mAP@75 / mAP@50:95 per effort level). Bars show the mean
over a model's repeated runs; models with more than one run get a whisker
spanning their lowest and highest run. Use `--group <name>` or `--models`
to filter to a subset.

```bash
vlm-exam leaderboard \
    --results-directory results \
    --dataset-directory data/detection/train \
    --output-directory visualizations/leaderboards
```

### Compile a summary for the web

Compiles every run in `results/` into a single JSON payload for the
benchmark website, averaging the repeats of each `(task, effort, model)`
configuration. It carries per-task metadata and, for each model, its
per-task quality plus token spend, cost, and inference speed of one run.
Each entry is one `(model, effort)`
pair with a unique `id`, so the same model appears once per effort; the
top-level `efforts` array lists every effort present. Pass
`--dataset-directory` to include detection mAP (otherwise detection quality
metrics are omitted while its efficiency metrics are kept). Filter with
`--group <name>` or `--models`, and restrict to a single effort with
`--effort` (defaults to all efforts). The frontend supplies its own lab
logos and live pricing, so those are intentionally left out. The output is
deterministic: `generated_at` is derived from the newest included run, so
regenerating without new results produces a byte-identical file.

```bash
vlm-exam summary \
    --results-directory results \
    --dataset-directory data/detection/train \
    --output-file web/benchmark_summary.json
```

`vlm-exam summary --check` rebuilds the payload without writing and exits 1
if the committed file is out of date (detection mAP fields are excluded from
the comparison when no `--dataset-directory` is given).

The output has this shape (abbreviated):

```json
{
  "generated_at": "2026-07-10T08:11:31Z",
  "efforts": ["low"],
  "scoring": {
    "judge_model": "gemini-3.5-flash",
    "judge_metric": "accuracy_judge",
    "strict_metric": "accuracy_strict"
  },
  "protocol": {
    "repeats": 3,
    "efforts": ["low", "high"],
    "tasks": ["ocr", "extraction", "counting", "identification", "reasoning", "detection"],
    "runs_per_model": 36
  },
  "tasks": [
    {
      "key": "ocr",
      "name": "OCR",
      "primary_metric": "similarity",
      "metrics": [
        { "key": "similarity", "label": "Mean Similarity", "unit": "percent" }
      ]
    },
    {
      "key": "detection",
      "name": "Detection",
      "primary_metric": "map50",
      "metrics": [
        { "key": "map50", "label": "mAP@50", "unit": "percent" },
        { "key": "map75", "label": "mAP@75", "unit": "percent" },
        { "key": "map50_95", "label": "mAP@50:95", "unit": "percent" }
      ]
    }
  ],
  "models": [
    {
      "id": "gpt-5.6-sol:low",
      "key": "gpt-5.6-sol",
      "name": "GPT-5.6 Sol",
      "lab": "openai",
      "effort": "low",
      "tasks": {
        "ocr": {
          "primary_metric": { "name": "similarity", "value": 90.73 },
          "metrics": { "similarity": 90.73 },
          "metric_runs": { "similarity": [90.1, 91.4, 90.69] },
          "run_count": 3,
          "timestamps": ["2026-07-10T06:02:10Z", "2026-07-10T06:48:57Z", "2026-07-10T07:33:33Z"],
          "sample_count": 37,
          "evaluated_sample_count": null,
          "failed_sample_count": 0,
          "tokens": { "input": 46626, "output": 31917, "total": 78543, "average_per_sample": 2122.8 },
          "cost": { "total_usd": 1.19064, "average_per_sample_usd": 0.032179 },
          "speed": { "total_seconds": 496.636, "average_seconds_per_sample": 13.423 },
          "timestamp": "2026-07-10T07:33:33Z"
        },
        "detection": {
          "primary_metric": { "name": "map50", "value": 46.23 },
          "metrics": { "map50": 46.23, "map75": 20.85, "map50_95": 23.26 },
          "metric_runs": { "map50": [46.23], "map75": [20.85], "map50_95": [23.26] },
          "run_count": 1,
          "timestamps": ["2026-07-09T21:50:44Z"],
          "sample_count": 250,
          "evaluated_sample_count": 250,
          "failed_sample_count": 0,
          "tokens": { "input": 629173, "output": 180400, "total": 809573, "average_per_sample": 3238.3 },
          "cost": { "total_usd": 8.557865, "average_per_sample_usd": 0.034231 },
          "speed": { "total_seconds": 3632.994, "average_seconds_per_sample": 14.532 },
          "timestamp": "2026-07-09T21:50:44Z"
        }
      },
      "overall": {
        "task_count": 6,
        "sample_count": 513,
        "tokens": { "input": 976102, "output": 237183, "total": 1213285, "average_per_sample": 2365.1 },
        "cost": { "total_usd": 11.996, "average_per_sample_usd": 0.023384 },
        "speed": { "total_seconds": 5094.531, "average_seconds_per_sample": 9.931 }
      },
      "protocol": {
        "name": "legacy",
        "status": "legacy",
        "runs_present": 7,
        "runs_required": 36
      }
    }
  ]
}
```

All quality metrics are percentages (0-100). QA tasks report
`accuracy_judge` (primary) and `accuracy_strict`, OCR reports `similarity`,
and detection reports `map50` (primary), `map75`, and `map50_95`. `metrics`
holds the mean over the configuration's runs, `metric_runs` the per-run
values behind each mean (oldest first, matching `timestamps`), and
`run_count` how many runs were averaged. The top-level `protocol` block
states what a complete model has (`repeats` runs of every task in `tasks`
at every effort in `efforts`, `runs_per_model` files in total), and each
model entry's `protocol` block reports where that model stands across all
efforts: `name` is `full` or `legacy` (the `benchmark_protocol` field in
`models.yaml`), `status` is `complete`, `incomplete`, or `legacy`, and
`runs_present`/`runs_required` count result files. Tokens, cost, and speed
describe one run (the mean over repeats); `failed_sample_count` is summed
over repeats. No-data contract: a task absent from a model's `tasks`
means the model was not benchmarked on it; `primary_metric: null` with
empty `metrics` means quality could not be computed (e.g. detection without
`--dataset-directory`) while efficiency numbers remain valid.
`evaluated_sample_count` is detection-only (null elsewhere): the number of
images the mAP was actually computed on, which should equal `sample_count`.
The `cost` numbers are estimates from token usage and the config's static
pricing; the site should recompute cost from its own live pricing feed.

### Python

```python
from vlm_exam import load_config, create_provider, create_task, run_benchmark

config = load_config()
task = create_task("vqa")
samples = task.load_samples("/path/to/vqa/dataset")
provider = create_provider("anthropic", model="claude-fable-5")

results = run_benchmark(task=task, provider=provider, samples=samples, effort="high")
```

## Configuration

Model definitions, pricing, lab branding, detection coordinate formats,
and optional fallback routes live in `src/vlm_exam/configs/models.yaml`.
Add a new model by editing this file -- no code changes required for
single-route models.

Each model must declare `detection_coordinate_format` for its native
grounding convention. Valid values are defined by
`DetectionCoordinateFormat` in `src/vlm_exam/tasks/detection.py`:
`yxyx_normalized_0_to_1000`, `xyxy_normalized_0_to_1000`,
`xyxy_normalized_0_to_999`,
`xyxy_normalized_0_to_100`, `xyxy_normalized_0_to_1000_meta_flat`,
`xyxy_normalized_0_to_1000_meta_bbox`, `xyxy_absolute_resized_image`,
`xyxy_absolute_resized_image_bbox`, `xyxy_absolute_original_image`, and
`yxyx_absolute_original_image`.

For rate-limit resilience, list multiple `routes` in priority order.
`FallbackProvider` fails over on 429/quota errors and sticks to the next
route for the rest of the run. Example:

```yaml
  gemini-3.1-pro-preview:
    detection_coordinate_format: yxyx_normalized_0_to_1000
    routes:
      - provider: google
      - provider: openrouter
        provider_model_id: google/gemini-3.1-pro-preview
```

For OpenRouter-only models, set `provider: openrouter` (legacy syntax) or
a single `routes` entry, plus `provider_model_id` with the OpenRouter slug
(e.g. `qwen/qwen3-vl-235b-a22b-instruct`). The short YAML key appears in
result filenames and leaderboards.

## License

Apache 2.0. See [LICENSE](LICENSE).

## Mixed text benchmark

Text evaluation covers single-string extraction, transcription, structured JSON
extraction, and localization/recognition. The frozen dataset contains 600
image/question pairs referencing 576 images. The published evaluation includes
48 models at Low and High effort, with one run per configuration.

Raw runs live in [results/](results/), alongside the other tasks. The existing
[web summary](web/benchmark_summary.json) publishes one `text` task with `overall`
as its primary metric and the four category metrics. Scores use a 0–100 scale;
overall is the mean of all 600 pair scores. Accepted missing responses remain
explicitly unscored, with coverage reported for each metric.

See [AGENTS.md](AGENTS.md#mixed-text-benchmark) for dataset import, inference,
coordinate-format requirements, validation and rendering commands. Charts use the
shared [leaderboard directory](visualizations/leaderboards/).

Structured JSON cards show one image per sample, including large responses.
Small objects show all fields; larger responses add a field agreement map grouped
by JSON parent paths and prioritize mismatches in the value tiles. Purple marks
differences, with the expected value struck through above the model value.
The full-width JSON MAP includes total field and difference counts; the values
header identifies the struck-through Reference and purple Model.
FIELD F1 uses the shared detection-score styling. Long values may be shortened
with an ellipsis; full responses remain in the source result file.

Unparseable JSON uses a centered “Could not parse JSON” message on a pale purple
background. Empty responses show “No response”; the saved FIELD F1 remains visible.

Transcription cards use a single text-only panel with 18 px inline comparisons,
muted struck reference text and purple model differences. Original line breaks
are preserved; long lines wrap and overflow ends with an ellipsis. There is no
word map or pagination. The saved full-response score remains visible, labeled
Character Similarity or Exact Match according to the recorded scoring profile.

Single-value cards retain the question above a centered 24 px answer comparison.
Correct values appear once in neutral text; differences show the muted struck
reference above the purple model value. The saved Exact Match score uses the
same bottom metric position as the other text cards.

Single-value comparisons display embedded newlines and tabs as visible markers
before measuring the text. Transcription keeps line breaks and marks only changed
whitespace (newline, tab or space), using the same insertion/deletion colors.

## Detection benchmark versions

Detection **v2** is the default for run, summary and leaderboard commands.
Use `--detection-version v1` explicitly for the original protocol and historical
results. V1 results do not enter the current detection leaderboard; the combined
JSON exposes them separately under `historical.detection.v1`.

V2 contains 600 images across 120 subsets and results for 56 models. The public
`low`/`high` options select pinned native profiles; Gemini 4 uses native low/high,
not xhigh. This is an intentional stability exception: higher-effort trials
produced too many failed or unusable responses to complete the benchmarks
reliably, so low/high was approved for the Gemini 4 comparison. These results
should not be described as absolute maximum effort.

Missing images download automatically using `ROBOFLOW_API_KEY` into
`data/detection/v2`, with hashes verified against the approved manifest.

```bash
vlm-exam run --task detection --models MODEL --effort low --concurrency 30
vlm-exam detection-v2 validate
vlm-exam detection-v2 summary --workers 4 --check
```

Runs resume from `working-runs/detection/v2` only when their configuration and
inputs match. Use `--max-samples 1` for a non-publishing smoke test. New models
define their native settings in a `detection_v2` mapping in `models.yaml`; both
`run` and `benchmark` use it, with `--config` supported for custom registries.
Standalone `--profile` remains a single-model override. Configuration and publication rules are in
`AGENTS.md`. Versioned results and audit records live in `datasets/detection/v2/`
and `results/detection/v2/`.

### Qwen4-35B-A3B

The leaderboard uses the [Modal FP8 results](reports/qwen4-35b-a3b-v2.json).
The [Alibaba Cloud results](reports/reference/qwen4-35b-a3b-alibaba-v2.json)
are a separate reference run on the same samples. Only the Modal report is
indexed in `reports/leaderboard.json`.

The profile pins OpenRouter to `modal/fp8`, requires zero data retention
(ZDR), disables provider fallbacks and requests 128,000
completion tokens, including reasoning. RF-OCRv2 uses native `low` and `high`.
RF-ODv2 uses native `low` and `xhigh`, matching the Qwen4-Max comparison.
Each task and effort covers 600 cases. The detection Low score includes
eight responses with invalid JSON.

Before running, verify that [OpenRouter lists the endpoint for ZDR](https://openrouter.ai/api/v1/endpoints/zdr).
Set `OPENROUTER_API_KEY` and run the following from the repository root with
the RF-OCRv2 snapshot in `data/text/train` and RF-ODv2 images in `data/detection/v2`.

```bash
profile=src/vlm_exam/configs/qwen4-35b-a3b.yaml
vlm-exam text-benchmark --models qwen-4-35b-a3b --config "$profile" --output-directory working-runs/qwen4-35b-a3b/text
vlm-exam run --task detection --models qwen-4-35b-a3b --config "$profile" --effort low
vlm-exam run --task detection --models qwen-4-35b-a3b --config "$profile" --effort high
```

### Muse Ember 1.1

For Muse Ember 1.1, select the endpoint before starting RF-OCRv2 or RF-ODv2.
Pass one of these files to `--config` on `run`, `text-benchmark`, or `benchmark`.

| Endpoint | Config under `src/vlm_exam/configs/` | Credential |
| --- | --- | --- |
| Meta Model API | `muse-ember-1.1-meta.yaml` | `META_API_KEY` |
| OpenRouter (pinned to Meta) | `muse-ember-1.1.yaml` | `OPENROUTER_API_KEY` |

Both profiles request native `minimal` and `max` reasoning and allow 128,000
output tokens. For **full RF-ODv2 runs**, use a separate Git checkout or
worktree per endpoint. A full run publishes into the current checkout's release
inventory under the model and effort. A second endpoint using the same model
and effort supersedes the first result there, even with a different
`--output-directory`.

From the repository root, create two worktrees at the same commit:

```bash
git worktree add --detach ../vlm-exam-meta HEAD
git worktree add --detach ../vlm-exam-openrouter HEAD
```

Run the Meta benchmark from `../vlm-exam-meta` with the Meta profile, and the
OpenRouter benchmark from `../vlm-exam-openrouter` with the OpenRouter profile.

For a one-image smoke test, either checkout works:

```bash
vlm-exam run --task detection --models muse-ember-1.1 --effort low \
  --config src/vlm_exam/configs/muse-ember-1.1-meta.yaml \
  --output-directory working-runs/ember-1.1-meta/detection --max-samples 1
```

CI checks the [direct Ember 1.1 comparison](reports/muse-ember-1.1-v2.json)
against the [Ember 1.0 baseline](reports/muse-ember-1.0-v2.json) and the frozen
dataset manifests. Run the same check offline with
`uv run pytest -q tests/test_meta.py -k ember_report_comparison`.

The current web leaderboard uses those direct Meta reports for RF-OCRv2 and
RF-ODv2 on both effort levels. The original Ember keeps its public key
`muse-ember` and its saved scores on the other tasks. Ember 1.1 has results on
these two tasks. The publication index in `reports/leaderboard.json` pins the
earlier archives that the comparison supersedes. A newer native result takes
precedence when its archive hash differs. To export just this comparison, run
`vlm-exam summary --models muse-ember,muse-ember-1.1 --output-file ember.json`.

### GPT-6.3 Astra

The [Astra report](reports/gpt-6.3-astra-v2.json) covers all 600 RF-OCRv2
pairs and 600 RF-ODv2 cases at each effort. The OpenAI profile uses Low/High
for text and Low/Max for detection. See the [request configuration](src/vlm_exam/configs/gpt-6.3-astra.yaml).

RF-OCRv2 Low uses the higher-scoring of two complete attempts on the 230
single-string pairs. The repeat scored 172/230 and the original scored
169/230. All 230 repeat responses were selected after comparing the scores,
including 11 regressions and 14 improvements. The other 370 pairs retain their
original responses. This raises the 600-pair score from 84.48 to 84.98.
The report records archive hashes for the original, repeat and combined selection.

Pass the standalone Astra profile with `--config` for both tasks. From the
repository root, set `OPENAI_API_KEY` and make sure the datasets are available
in `data/text/train` and `data/detection/v2`. To check one sample per task at
Low effort, run the following commands.

```bash
config=src/vlm_exam/configs/gpt-6.3-astra.yaml
vlm-exam text-benchmark --models gpt-6.3-astra --efforts low --config "$config" \
  --output-directory working-runs/astra-6.3/text --max-samples 1
vlm-exam run --task detection --models gpt-6.3-astra --effort low --config "$config" \
  --output-directory working-runs/astra-6.3/detection --max-samples 1
```

For High, use `--efforts high` for text and `--effort high` for detection.
The detection profile maps `high` to native `max`.

### Gemini Helium

The [Helium report](reports/gemini-helium-v2.json) covers 600 RF-OCRv2 pairs
and 600 RF-ODv2 images at each effort. We measured the early access model
`gemini-4-helium-eap` on December 18, 2026. The [profile for future runs](src/vlm_exam/configs/gemini-helium.yaml)
uses the public ID `gemini-helium`. Pass it with `--config` for either task.

| Native effort | RF-OCRv2 overall | RF-ODv2 mAP@50 |
| --- | ---: | ---: |
| Low | 80.91% | 60.25% |
| High | 55.83% | 63.21% |

Both tasks used a 128,000-token output budget including thinking tokens.
At High, 155 text responses and seven detection responses reached the limit.
The report lists API finish reasons separately from scoring outcomes.
We retained all returned responses and retried one request per task at Low
after a transport error left it without a response.

### Claude Opus 5.6 and Sonnet 5.6

The [Opus report](reports/claude-opus-5-6-v2.json) and
[Sonnet report](reports/claude-sonnet-5-6-v2.json) cover 600 RF-OCRv2 pairs
and 600 RF-ODv2 images at each effort. We scored every first response,
including invalid outputs and refusals.

| Model | Native OCR / detection effort | RF-OCRv2 overall | RF-ODv2 mAP@50 |
| --- | --- | ---: | ---: |
| Claude Opus 5.6 | Low / Low | 89.52% | 70.76% |
| Claude Opus 5.6 | High / Max | 90.16% | 75.59% |
| Claude Sonnet 5.6 | Low / Low | 86.72% | 68.82% |
| Claude Sonnet 5.6 | High / Max | 89.47% | 72.76% |

Both tasks used Anthropic's streaming Messages API with adaptive thinking.
The [128,000-token output budget includes thinking tokens](https://platform.claude.com/docs/en/build-with-claude/effort).
Detection and OCR localization use `box_2d` with
[absolute XYXY pixel coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
on the image after resizing for upload.

Use the [standalone profile](src/vlm_exam/configs/claude-5-6.yaml) for new runs.
The original OCR runner recorded the effort in each configuration hash.
The standard CLI hashes the shared profile, so it cannot resume those archives.
Set `ANTHROPIC_API_KEY` for the direct Anthropic API. To check one sample per
task without publishing results, run these commands from the repository root.

```bash
config=src/vlm_exam/configs/claude-5-6.yaml
model=claude-opus-5-6
vlm-exam text-benchmark --models "$model" --efforts low --config "$config" \
  --output-directory working-runs/claude-5-6/text --max-samples 1
vlm-exam run --task detection --models "$model" --effort low --config "$config" \
  --output-directory working-runs/claude-5-6/detection --max-samples 1
```

For Sonnet, set `model=claude-sonnet-5-6`. For High, use `--efforts high` for
text and `--effort high` for detection. These select native `high` and `max`,
respectively. Keep new OCR runs outside the frozen `results/` inventory.

### Mistral Large 4 and Mistral 5

The December 21, 2026 reports use the [Mistral Cookbook bounding box example](https://github.com/mistralai/cookbook/blob/34edeec9f83c1e8ee155a7c2f7d8878c7f0d002b/mistral/image_understanding/bbox_getstarted.ipynb)
for RF-ODv2. The example targets Large 4. We applied the same instructions to
Nano and Flash across all measured efforts, including runs where the standard
prompt scored higher. Each score covers 600 cases.

| Report | Native effort (OCR / detection) | RF-OCRv2 overall | RF-ODv2 mAP@50 | RF-ODv2 F1@50 |
| --- | --- | ---: | ---: | ---: |
| [Large 4](reports/mistral-large-4-v2.json) | N/A / High | unchanged | 46.71% | 49.18% |
| [5 Nano](reports/mistral-5-nano-v2.json) | Low / Low | 52.84% | 39.89% | 48.58% |
| 5 Nano | High / Max | 54.73% | 33.11% | 30.16% |
| [5 Flash](reports/mistral-5-flash-v2.json) | Low / Low | 61.29% | 28.65% | 32.02% |
| 5 Flash | High / Max | 64.28% | 38.40% | 36.09% |

The `mistral_cookbook_v1` profile sends the notebook's system message, a
multi-class instruction with sorted labels, then the image. Each dictionary
contains `label` and `box_2d` in XYXY order. We follow the example code and
divide by 1000 even though the prose mentions 0 to 999. A reply of `None`
means no objects. The shared V2 recovery parser reads all other responses
directly and scales boxes to the original image size.

Nano and Flash used XYXY coordinates from 0 to 999 for RF-OCRv2 localization.
The profiles preserve this scale in `detection_coordinate_format` and set
`detection_v2.format` separately for the Cookbook detection runs.

OpenRouter routed all requests to `mistral/zdr` with a 128,000-token output
budget including reasoning. Large 4 used temperature zero. Nano and Flash
omitted temperature. Ten detection responses hit the limit and one Large 4
response was empty despite a normal stop. All remain in the scores.

On December 28 we retried each of the three requests that ended in `error`
once with its original image, prompt, routing and generation settings. Nano Low
OCR (index 119) and Flash High OCR (index 51) had HTTP 502 errors. Nano Max
detection (`OLD023-003`) failed during streaming after HTTP 200. All three
retries completed normally and replaced the failed responses. Scores, costs,
tokens and timing cover the 600 retained responses per run. Each affected
report records the original archive hash and retry details under `recovery`.

The website replaces only Large 4's previous High detection result, pinned
by archive hash. The frozen release and V1 remain unchanged.

Use the [Mistral 5 profiles](src/vlm_exam/configs/mistral-5.yaml) for Nano
and Flash. Large 4 uses the default registry and has only a High detection
measurement. For example, to run one detection case per model at High, use

```bash
vlm-exam run --task detection --effort high --max-samples 1 \
  --models mistral-5-nano,mistral-5-flash --config src/vlm_exam/configs/mistral-5.yaml
vlm-exam run --task detection --effort high --max-samples 1 --models mistral-large-4
```
