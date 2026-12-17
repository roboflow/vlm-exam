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
from pathlib import Path
from statistics import mean

import pytest

from vlm_exam.config import load_config
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.providers import build_model_provider
from vlm_exam.providers.openrouter import OpenRouterProvider
from vlm_exam.report_results import with_report_results
from vlm_exam.summary import BenchmarkSummary
from vlm_exam.text_benchmark import inference_hash

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen-4-35b-a3b"


@pytest.mark.parametrize(
    ("lane", "arm", "detection_effort"),
    [("low", "minimum", "low"), ("high", "maximum", "xhigh")],
)
def test_qwen4_35b_run_and_export_profiles(
    lane: str, arm: str, detection_effort: str
) -> None:
    """Verify that both tasks use the same pinned Modal profile and report."""
    model = load_config(ROOT / "src/vlm_exam/configs/qwen4-35b-a3b.yaml").models[MODEL]
    detection = model.detection_v2
    validate_request_profile(detection, arm)
    provider = build_model_provider(MODEL, model, api_key="test")
    assert isinstance(provider, OpenRouterProvider)
    options = provider.request_options(lane)
    assert (
        options["provider"]
        == detection["routing"]
        == {
            "only": ["modal/fp8"],
            "zdr": True,
            "quantizations": ["fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    )
    assert options["reasoning"] == {"effort": lane}
    assert detection[arm] == detection_effort
    assert (
        model.routes[0].options["max_tokens"]
        == detection["max_output_tokens"]
        == 128000
    )
    assert model.provider_model_id == detection["wire"] == "qwen/qwen4-35b-a3b"

    report = json.loads((ROOT / "reports/qwen4-35b-a3b-v2.json").read_text())
    assert report["routing"] == options["provider"]
    assert report["upstream_provider"] == "Modal"
    digest = hashlib.sha256(
        json.dumps(detection, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert report["arms"][lane]["detection"]["configuration_sha256"] == digest
    assert report["arms"][lane]["text"]["configuration_sha256"] == inference_hash(model)
    summary = with_report_results(
        BenchmarkSummary(None, (), [], []), ROOT / "results", lane, {MODEL}, {}
    )
    (entry,) = summary.models
    for task, native in (("text", lane), ("detection", detection_effort)):
        run = entry.tasks[task]
        assert run.evaluated_sample_count == run.sample_count == 600
        (variant,) = run.configuration_details["variants"]
        assert variant["reasoning"]["value"] == native
        assert variant["routing"]["requested_provider_ids"] == ["modal/fp8"]
        assert variant["routing"]["allow_fallbacks"] is False
        assert variant["routing"]["zdr"] is True
        assert variant["routing"]["quantizations"] == ["fp8"]
        assert run.provenance["upstream_provider"] == "Modal"
        source = report["arms"][lane][task]
        assert run.provenance["archive_sha256"] == source["archive_sha256"]
        assert run.metrics == pytest.approx(
            {key: value * 100 for key, value in source["metrics"].items()}
        )
        assert variant["model_id"] == model.provider_model_id


def test_qwen4_35b_reference_is_separate() -> None:
    """Keep Alibaba as a same-sample reference outside the leaderboard index."""
    reports = ROOT / "reports"
    reference = json.loads(
        (reports / "reference/qwen4-35b-a3b-alibaba-v2.json").read_text()
    )
    assert reference["upstream_provider"] == "Alibaba"
    index = json.loads((reports / "leaderboard.json").read_text())
    (entry,) = [row for row in index if row["key"] == MODEL]
    assert entry["report"] == "qwen4-35b-a3b-v2.json"
    report = json.loads((reports / entry["report"]).read_text())
    for lane in ("low", "high"):
        for task in ("text", "detection"):
            source = report["arms"][lane][task]
            other = reference["arms"][lane][task]
            assert source["responses"] == other["responses"] == 600
            assert source["dataset_sha256"] == other["dataset_sha256"]
            assert source["native_effort"] == other["native_effort"]
            assert source["archive_sha256"] != other["archive_sha256"]
            assert entry["lanes"][lane][task]["timestamp"] == source["timestamp"]
        text = report["arms"][lane]["text"]
        assert (
            text["selection_sha256"]
            == reference["arms"][lane]["text"]["selection_sha256"]
        )
        subsets = text["subsets"].values()
        assert sum(s["pairs"] for s in subsets) == 600
        assert text["metrics"]["overall"] == pytest.approx(
            sum(s["pairs"] * s["score"] for s in subsets) / 600
        )
        detection = report["arms"][lane]["detection"]
        groups = detection["subsets"].values()
        assert len(groups) == 120
        assert all(g["images"] == 5 and not g["missing"] for g in groups)
        assert detection["metrics"]["map50"] == pytest.approx(
            mean(g["map50"] for g in groups)
        )
