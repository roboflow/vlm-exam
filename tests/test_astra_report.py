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

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import pytest

from vlm_exam.config import load_config
from vlm_exam.detection_v2 import load_release
from vlm_exam.report_results import with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict
from vlm_exam.tasks.text import TEXT_CATEGORIES
from vlm_exam.text_benchmark import inference_hash

_ROOT = Path(__file__).resolve().parents[1]
_REPORT = _ROOT / "reports/gpt-6.3-astra-v2.json"


@pytest.mark.parametrize("effort", ["low", "high"])
def test_astra_text_report(effort: str) -> None:
    """Check the frozen OCR selection, request profile and weighted pair score."""
    configs = _ROOT / "src/vlm_exam/configs"
    release = json.loads((configs / "text_release.json").read_text())
    model = load_config(configs / "gpt-6.3-astra.yaml").models["gpt-6.3-astra"]
    report = json.loads(_REPORT.read_text())
    run = report["arms"][effort]["text"]
    assert run["dataset_sha256"] == release["dataset_hash"]
    assert run["selection_sha256"] == release["selection_hash"]
    assert run["configuration_sha256"] == inference_hash(model)
    assert run["responses"] == release["pairs"]
    assert run["response_status"] == {"ok": run["responses"]}
    assert set(run["metrics"]) == {"overall", *TEXT_CATEGORIES}
    subsets = run["subsets"].values()
    assert sum(s["pairs"] for s in subsets) == run["responses"]
    weighted = sum(s["pairs"] * s["score"] for s in subsets)
    assert run["metrics"]["overall"] == pytest.approx(weighted / run["responses"])


@pytest.mark.parametrize("effort", ["low", "high"])
def test_astra_detection_report(effort: str) -> None:
    """Check detection coverage and recompute the metrics from subset counts."""
    release, cases = load_release(_ROOT)
    run = json.loads(_REPORT.read_text())["arms"][effort]["detection"]
    assert run["dataset_sha256"] == release["dataset_sha256"]
    assert run["responses"] == release["images"]
    subsets = run["subsets"]
    assert {k: s["images"] for k, s in subsets.items()} == Counter(
        case["subset"] for case in cases
    )
    assert all(s["missing"] == 0 for s in subsets.values())
    tp, fp, fn = (sum(s[key] for s in subsets.values()) for key in ("tp", "fp", "fn"))
    assert run["metrics"] == pytest.approx(
        {
            "map50": mean(s["map50"] for s in subsets.values()),
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
    )


def test_astra_category_repeat_and_efforts() -> None:
    """Verify the selected OCR repeat and both exported effort profiles."""
    report = json.loads(_REPORT.read_text())
    selection = report["ocr_low_selection"]
    delta = selection["changed_to_correct"] - selection["changed_to_incorrect"]
    assert selection["repeat_correct"] - selection["original_correct"] == delta
    low = report["arms"]["low"]["text"]
    assert low["metrics"]["single_string"] == pytest.approx(
        selection["repeat_correct"] / selection["pair_count"]
    )
    assert low["metrics"]["overall"] == pytest.approx(
        selection["original_full_score"] + delta / low["responses"]
    )

    summary = with_report_results(
        BenchmarkSummary(None, (), [], []),
        _ROOT / "results",
        None,
        {report["model"]},
        {},
    )
    rows = summary_to_dict(summary)["models"]
    assert len(rows) == 2
    for row in rows:
        lane = row["effort"]
        assert set(row["tasks"]) == {"text", "detection"}
        for task, result in row["tasks"].items():
            run = report["arms"][lane][task]
            assert result["sample_count"] == run["responses"] == 600
            assert result["metrics"] == {
                k: round(v * 100, 2) for k, v in run["metrics"].items()
            }
            (profile,) = result["configuration_details"]["variants"]
            expected = "max" if (lane, task) == ("high", "detection") else lane
            assert profile["reasoning"]["value"] == expected
            if (lane, task) == ("low", "text"):
                assert result["provenance"]["selection_note"] == low["selection_note"]
