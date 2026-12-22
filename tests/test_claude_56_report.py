# Copyright 2026 Roboflow, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

import pytest

from vlm_exam.config import load_config
from vlm_exam.detection_v2 import load_release
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.report_results import _task_result, with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict
from vlm_exam.tasks.text import TEXT_CATEGORIES
from vlm_exam.text_benchmark import inference_hash

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "src/vlm_exam/configs"
_MODELS = ("claude-opus-5-6", "claude-sonnet-5-6")


@pytest.mark.parametrize("key", _MODELS)
@pytest.mark.parametrize("lane", ["low", "high"])
def test_claude_56_coverage_and_scores(key: str, lane: str) -> None:
    """Check all scored pairs and recompute detection metrics from the subsets."""
    report = json.loads((_ROOT / "reports" / f"{key}-v2.json").read_text())
    text = report["arms"][lane]["text"]
    policy = json.loads((_CONFIGS / "text_release.json").read_text())
    assert text["dataset_sha256"] == policy["dataset_hash"]
    assert text["selection_sha256"] == policy["selection_hash"]
    assert set(text["metrics"]) == {"overall", *TEXT_CATEGORIES}
    groups = text["subsets"].values()
    assert sum(s["pairs"] for s in groups) == text["responses"] == policy["pairs"]
    weighted = sum(s["pairs"] * s["score"] for s in groups)
    assert text["metrics"]["overall"] == pytest.approx(weighted / policy["pairs"])

    release, cases = load_release(_ROOT)
    detection = report["arms"][lane]["detection"]
    assert detection["dataset_sha256"] == release["dataset_sha256"]
    assert detection["responses"] == release["images"]
    subsets = detection["subsets"]
    assert {k: s["images"] for k, s in subsets.items()} == Counter(
        case["subset"] for case in cases
    )
    assert all(s["missing"] == 0 for s in subsets.values())
    tp, fp, fn = (sum(s[k] for s in subsets.values()) for k in ("tp", "fp", "fn"))
    assert detection["metrics"] == pytest.approx(
        {
            "map50": mean(s["map50"] for s in subsets.values()),
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
    )


@pytest.mark.parametrize("key", _MODELS)
@pytest.mark.parametrize(("lane", "arm"), [("low", "minimum"), ("high", "maximum")])
def test_claude_56_profiles_and_export(key: str, lane: str, arm: str) -> None:
    """Verify recorded configuration hashes, prices and task-specific efforts."""
    report = json.loads((_ROOT / "reports" / f"{key}-v2.json").read_text())
    model = load_config(_CONFIGS / "claude-5-6.yaml").models[key]
    assert model.provider_model_id == report["model"] == key
    assert model.detection_v2 == report["request_profile"]
    assert model.detection_v2 is not None
    validate_request_profile(model.detection_v2, arm)
    runs = report["arms"][lane]
    options = runs["text"]["route_options"]
    assert options["output_config"] == {"effort": lane}
    assert options["max_tokens"] == model.detection_v2["max_output_tokens"] == 128000
    recorded = replace(model.routes[0], options=options)
    assert runs["text"]["configuration_sha256"] == inference_hash(
        replace(model, routes=(recorded,))
    )
    encoded = json.dumps(model.detection_v2, sort_keys=True, separators=(",", ":"))
    assert (
        runs["detection"]["configuration_sha256"]
        == hashlib.sha256(encoded.encode()).hexdigest()
    )
    summary = with_report_results(
        BenchmarkSummary(None, (), [], []), _ROOT / "results", lane, {key}, {}
    )
    (row,) = summary_to_dict(summary)["models"]
    assert set(row["tasks"]) == {"text", "detection"}
    for task, result in row["tasks"].items():
        run = runs[task]
        assert (
            result["evaluated_sample_count"]
            == sum(run["finish_reasons"].values())
            == 600
        )
        assert result["metrics"] == {
            k: round(v * 100, 2) for k, v in run["metrics"].items()
        }
        (variant,) = result["configuration_details"]["variants"]
        native = lane if task == "text" or lane == "low" else "max"
        assert variant["model_id"] == key
        assert variant["reasoning"]["api_parameters"] == {
            "thinking.type": "adaptive",
            "output_config.effort": native,
        }
        cost = (
            run["input_tokens"] * model.pricing.input_per_million_tokens
            + run["output_tokens"] * model.pricing.output_per_million_tokens
        ) / 1_000_000
        assert run["standard_rate_usd"] == pytest.approx(cost)

    statuses = runs["detection"]["response_status"]
    failures = statuses.get("invalid_json", 0) + statuses.get("empty", 0)
    assert row["tasks"]["detection"]["failed_sample_count"] == failures


@pytest.mark.parametrize("problem", ["missing", "no_refusal", "incomplete_reasons"])
def test_claude_56_detection_refusals(problem: str) -> None:
    """Reject missing cases and empty outputs without corresponding refusals."""
    path = _ROOT / "reports/claude-opus-5-6-v2.json"
    report = json.loads(path.read_text())
    run = report["arms"]["high"]["detection"]
    assert run["finish_reasons"] == {"end_turn": 599, "refusal": 1}
    if problem == "missing":
        run["response_status"] = {"returned": 599, "missing": 1}
    elif problem == "no_refusal":
        run["finish_reasons"] = {"end_turn": 600}
    else:
        run["finish_reasons"]["end_turn"] -= 1
    with pytest.raises(ValueError):
        _task_result(report, "detection", "high", "", path.name)
