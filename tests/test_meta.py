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
from unittest.mock import MagicMock

import pytest
from PIL import Image

from vlm_exam import detection_v2_inference as inference
from vlm_exam.config import load_config
from vlm_exam.detection_v2 import load_release
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.providers import build_model_provider
from vlm_exam.providers.meta import MetaProvider
from vlm_exam.report_results import with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict
from vlm_exam.summary_metadata import profile_details
from vlm_exam.tasks.text import TEXT_CATEGORIES
from vlm_exam.text_benchmark import inference_hash


@pytest.mark.parametrize(
    ("effort", "arm", "native"),
    [("low", "minimum", "minimal"), ("high", "maximum", "max")],
)
def test_direct_ember_route(
    effort: str, arm: str, native: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = Path(__file__).resolve().parents[1] / "src/vlm_exam/configs"
    key = "muse-ember-1.1"
    model = load_config(config_dir / f"{key}-meta.yaml").models[key]
    router = load_config(config_dir / f"{key}.yaml").models[key]
    assert inference_hash(model) != inference_hash(router)
    profile = model.detection_v2
    assert profile is not None
    validate_request_profile(profile, arm)
    assert profile_details(profile, arm)["reasoning"]["api_parameters"] == {
        "reasoning_effort": native
    }
    monkeypatch.setenv("META_API_KEY", "direct-test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    provider = build_model_provider(key, model)
    assert isinstance(provider, MetaProvider)
    assert str(provider._client.base_url) == "https://api.meta.ai/v1/"
    assert provider._client.api_key == "direct-test"
    text = MagicMock()
    text.return_value.choices = []
    text.return_value.usage = None
    text.return_value.provider = None
    text.return_value.model = key
    monkeypatch.setattr(provider._client.chat.completions, "create", text)
    image = Image.new("RGB", (18, 12))
    _, usage, _ = provider.predict(image, "test", effort)
    assert usage.metadata["provider"] == "Meta" and usage.metadata["model"] == key

    image.save(tmp_path / "sample.png")
    case = {
        "id": "sample",
        "image": "sample.png",
        "objects": [],
        "width": 18,
        "height": 12,
    }
    monkeypatch.setattr(inference._LOCAL, "clients", {}, raising=False)
    client = inference._client("meta")
    assert str(client.base_url) == str(provider._client.base_url)
    stream = MagicMock()
    chunk = MagicMock()
    chunk.model = key
    chunk.usage = None
    choice = MagicMock()
    choice.delta.content = "[]"
    choice.finish_reason = "stop"
    chunk.choices = [choice]
    chunk.model_dump.return_value = {"model": key}
    stream.__iter__.return_value = iter([chunk])
    detection = MagicMock(return_value=stream)
    monkeypatch.setattr(client.chat.completions, "create", detection)
    row = inference.infer(case, key, arm, profile, tmp_path)
    assert row["provider"] == "meta" and row["response_model"] == key
    assert row["native_effort"] == native and row["predicted"] == "[]"
    for request in (text.call_args.kwargs, detection.call_args.kwargs):
        assert request["model"] == key
        assert request["reasoning_effort"] == native
        assert request["max_completion_tokens"] == 128000
        assert request["store"] is False
        assert "extra_body" not in request
    assert detection.call_args.kwargs["stream"] is True
    assert (
        text.call_args.kwargs["messages"][0]["content"][0]
        == (detection.call_args.kwargs["messages"][0]["content"][0])
    )


def test_direct_route_rejects_openrouter_settings() -> None:
    with pytest.raises(ValueError, match="direct Meta"):
        MetaProvider("muse-ember-1.1", api_key="test", options={"reasoning": {}})
    config = Path(__file__).resolve().parents[1] / "src/vlm_exam/configs"
    profile = (
        load_config(config / "muse-ember-1.1-meta.yaml")
        .models["muse-ember-1.1"]
        .detection_v2
    )
    assert profile is not None
    with pytest.raises(ValueError, match="direct Meta"):
        validate_request_profile({**profile, "routing": {"only": ["meta"]}}, "minimum")


@pytest.mark.parametrize("effort", ["low", "high"])
@pytest.mark.parametrize("task", ["text", "detection"])
def test_ember_report_comparison(task: str, effort: str) -> None:
    root = Path(__file__).resolve().parents[1]
    baseline_path = Path("reports/muse-ember-1.0-v2.json")
    baseline = json.loads((root / baseline_path).read_text())
    candidate = json.loads((root / "reports/muse-ember-1.1-v2.json").read_text())
    text_release = json.loads(
        (root / "src/vlm_exam/configs/text_release.json").read_text()
    )
    detection_release, cases = load_release(root)
    total = 2 * (text_release["pairs"] + detection_release["images"])
    endpoint = "https://api.meta.ai/v1/chat/completions"
    assert candidate["baseline"] == {
        "model": baseline["model"],
        "provider": "meta",
        "requested_api": endpoint,
        "report": baseline_path.as_posix(),
        "matched_responses": total,
    }
    assert baseline["verified_matched_cases"] == total

    for version, report in [("1.0", baseline), ("1.1", candidate)]:
        assert report["model"] == f"muse-ember-{version}"
        assert report["requested_api"] == endpoint and report["provider"] == "meta"
        assert report["reasoning_effort"] == {"low": "minimal", "high": "max"}
        assert report["max_completion_tokens"] == 128000
        assert report["full_run_requests"] == total
        assert set(report["arms"]) == {"low", "high"}
        assert set(report["arms"][effort]) == {"text", "detection"}
        run = report["arms"][effort][task]
        subsets = run["subsets"]
        metrics = run["metrics"]
        counts = run["response_status"]
        scored_statuses = (
            {"ok", "invalid_response"}
            if task == "text"
            else {"returned", "invalid_json"}
        )
        assert counts.keys() <= scored_statuses
        assert all(type(count) is int and count >= 0 for count in counts.values())
        assert sum(counts.values()) == run["responses"]
        if task == "text":
            assert run["responses"] == text_release["pairs"]
            assert run["dataset_sha256"] == text_release["dataset_hash"]
            assert run["selection_sha256"] == text_release["selection_hash"]
            assert set(metrics) == {"overall", *TEXT_CATEGORIES}
            assert sum(s["pairs"] for s in subsets.values()) == run["responses"]
            weighted = sum(s["pairs"] * s["score"] for s in subsets.values())
            assert metrics["overall"] == pytest.approx(weighted / run["responses"])
        else:
            assert run["responses"] == detection_release["images"]
            assert run["dataset_sha256"] == detection_release["dataset_sha256"]
            assert {k: s["images"] for k, s in subsets.items()} == Counter(
                case["subset"] for case in cases
            )
            assert all(s["missing"] == 0 for s in subsets.values())
            tp, fp, fn = (
                sum(s[k] for s in subsets.values()) for k in ("tp", "fp", "fn")
            )
            assert metrics == pytest.approx(
                {
                    "map50": mean(s["map50"] for s in subsets.values()),
                    "precision": tp / (tp + fp),
                    "recall": tp / (tp + fn),
                    "f1": 2 * tp / (2 * tp + fp + fn),
                }
            )

    previous = baseline["arms"][effort][task]
    current = candidate["arms"][effort][task]
    if task == "text":
        assert {k: s["pairs"] for k, s in previous["subsets"].items()} == {
            k: s["pairs"] for k, s in current["subsets"].items()
        }
    expected_percent = {k: 100 * v for k, v in previous["metrics"].items()}
    assert current["ember_1_0_percent"] == pytest.approx(expected_percent, abs=1e-9)
    assert current["delta_percentage_points"] == pytest.approx(
        {k: 100 * v - expected_percent[k] for k, v in current["metrics"].items()},
        abs=1e-9,
    )


@pytest.mark.parametrize("effort", ["low", "high"])
@pytest.mark.parametrize(
    "key,version", [("muse-ember", "1.0"), ("muse-ember-1.1", "1.1")]
)
def test_ember_web_results(key: str, version: str, effort: str) -> None:
    root = Path(__file__).resolve().parents[1]
    summary = with_report_results(
        BenchmarkSummary(None, (), [], []), root / "results", effort, {key}, {}
    )
    website = summary_to_dict(summary)
    model = next(row for row in website["models"] if row["id"] == f"{key}:{effort}")
    report = json.loads((root / f"reports/muse-ember-{version}-v2.json").read_text())
    if version == "1.1":
        assert set(model["tasks"]) == {"text", "detection"}
        assert model["protocol"]["status"] == "incomplete"
    for task, run in report["arms"][effort].items():
        result = model["tasks"][task]
        assert result["metrics"] == {
            k: round(v * 100, 2) for k, v in run["metrics"].items()
        }
        assert (
            result["sample_count"]
            == result["evaluated_sample_count"]
            == run["responses"]
        )
        assert result["provenance"]["archive_sha256"] == run["archive_sha256"]
        assert result["cost"]["total_usd"] == round(run["standard_rate_usd"], 6)
        (profile,) = result["configuration_details"]["variants"]
        assert profile["model_id"] == report["model"]
        assert profile["reasoning"]["value"] == report["reasoning_effort"][effort]
