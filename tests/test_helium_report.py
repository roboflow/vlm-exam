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
from pathlib import Path
from statistics import mean

import pytest

from vlm_exam.config import load_config
from vlm_exam.detection_v2 import load_release
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.report_results import _task_result, with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict
from vlm_exam.tasks.text import TEXT_CATEGORIES

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "src/vlm_exam/configs"
_REPORT = _ROOT / "reports/gemini-helium-v2.json"
_KEY = "gemini-helium"


@pytest.mark.parametrize("effort", ["low", "high"])
def test_helium_coverage_and_scores(effort: str) -> None:
    """Recompute both published metrics against the frozen dataset inventory."""
    runs = json.loads(_REPORT.read_text())["arms"][effort]
    policy = json.loads((_CONFIGS / "text_release.json").read_text())
    text = runs["text"]
    assert text["dataset_sha256"] == policy["dataset_hash"]
    assert text["selection_sha256"] == policy["selection_hash"]
    assert set(text["metrics"]) == {"overall", *TEXT_CATEGORIES}
    groups = text["subsets"].values()
    assert sum(s["pairs"] for s in groups) == text["responses"] == policy["pairs"]
    weighted = sum(s["pairs"] * s["score"] for s in groups)
    assert text["metrics"]["overall"] == pytest.approx(weighted / policy["pairs"])

    release, cases = load_release(_ROOT)
    detection = runs["detection"]
    assert detection["dataset_sha256"] == release["dataset_sha256"]
    assert detection["responses"] == release["images"]
    subsets = detection["subsets"]
    assert {k: s["images"] for k, s in subsets.items()} == Counter(
        case["subset"] for case in cases
    )
    assert all(s["missing"] == 0 for s in subsets.values())
    tp, fp, fn = (sum(s[key] for s in subsets.values()) for key in ("tp", "fp", "fn"))
    assert detection["metrics"] == pytest.approx(
        {
            "map50": mean(s["map50"] for s in subsets.values()),
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
    )


@pytest.mark.parametrize(("effort", "arm"), [("low", "minimum"), ("high", "maximum")])
def test_helium_profiles_and_export(effort: str, arm: str) -> None:
    """Keep the original request identity and account for every scored response."""
    report = json.loads(_REPORT.read_text())
    model = load_config(_CONFIGS / "gemini-helium.yaml").models[_KEY]
    assert model.provider_model_id == report["public_model"] == _KEY
    assert report["model"] == "gemini-4-helium-eap"
    assert model.detection_v2 is not None
    validate_request_profile(model.detection_v2, arm)
    profile = report["request_profile"]
    assert model.detection_v2 == {**profile, "wire": _KEY}
    options = model.routes[0].options
    assert options["thinking_levels"][effort] == profile[arm] == effort
    assert options["max_output_tokens"] == profile["max_output_tokens"] == 128000
    summary = with_report_results(
        BenchmarkSummary(None, (), [], []), _ROOT / "results", effort, {_KEY}, {}
    )
    (row,) = summary_to_dict(summary)["models"]
    assert set(row["tasks"]) == {"text", "detection"}
    for task, result in row["tasks"].items():
        run = report["arms"][effort][task]
        assert result["evaluated_sample_count"] == run["responses"] == 600
        assert sum(run["finish_reasons"].values()) == run["responses"]
        assert result["metrics"] == {
            k: round(v * 100, 2) for k, v in run["metrics"].items()
        }
        (variant,) = result["configuration_details"]["variants"]
        assert variant["model_id"] == report["model"]
        assert variant["reasoning"]["api_parameters"] == {
            "thinking_config.thinking_level": effort
        }
        separators = None if task == "text" else (",", ":")
        encoded = json.dumps(profile, sort_keys=True, separators=separators)
        assert variant["id"] == hashlib.sha256(encoded.encode()).hexdigest()
        cost = (
            run["input_tokens"] * model.pricing.input_per_million_tokens
            + run["output_tokens"] * model.pricing.output_per_million_tokens
        ) / 1_000_000
        assert run["standard_rate_usd"] == pytest.approx(cost)

    statuses = report["arms"][effort]["detection"]["response_status"]
    failures = statuses["invalid_json"] + statuses.get("truncated", 0)
    assert row["tasks"]["detection"]["failed_sample_count"] == failures


def test_missing_detection_is_not_a_truncation() -> None:
    """Reject missing records even when all other responses have final statuses."""
    report = json.loads(_REPORT.read_text())
    statuses = report["arms"]["high"]["detection"]["response_status"]
    statuses["missing"] = statuses.pop("truncated")
    with pytest.raises(ValueError, match="Incomplete detection run"):
        _task_result(report, "detection", "high", "", _REPORT.name)
