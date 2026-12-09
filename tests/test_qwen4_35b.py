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
from pathlib import Path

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
def test_qwen4_35b_run_and_export_profiles(lane, arm, detection_effort):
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
            "only": ["alibaba"],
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
        assert variant["routing"]["requested_provider_ids"] == ["alibaba"]
        assert variant["model_id"] == model.provider_model_id
