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
from unittest.mock import MagicMock

import pytest
from PIL import Image

from vlm_exam import detection_v2_inference as inference
from vlm_exam import detection_v2_mistral as mistral
from vlm_exam.config import load_config
from vlm_exam.detection_v2 import _record_problems, load_release, response_status
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.report_results import _task_result, with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict
from vlm_exam.text_benchmark import inference_hash

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "src/vlm_exam/configs"
_LARGE = "mistral-large-4"
_MODELS = ("mistral-5-nano", "mistral-5-flash", _LARGE)
_RETRIED = {
    ("mistral-5-nano", "low", "text"): 119,
    ("mistral-5-flash", "high", "text"): 51,
    ("mistral-5-nano", "high", "detection"): "OLD023-003",
}
_BOX = '{"box_2d":[100,250,900,1000],"label":"unknown"}'
_FORMAT = "xyxy_normalized_0_to_1000"


@pytest.mark.parametrize("key", _MODELS)
def test_mistral_request(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match the recorded system, text, image order and native generation options."""
    path = "models.yaml" if key == _LARGE else "mistral-5.yaml"
    profile = load_config(_CONFIGS / path).models[key].detection_v2
    assert profile is not None
    validate_request_profile(profile, "maximum")
    with pytest.raises(ValueError, match="Cookbook"):
        validate_request_profile(
            dict(profile, format="xyxy_normalized_0_to_999"), "maximum"
        )
    api = MagicMock()
    monkeypatch.setattr(inference, "_client", lambda provider: api)
    case = dict(
        id="sample",
        image="image.png",
        width=200,
        height=40,
        objects=[
            dict(box=[1, 2, 3, 4], label=name) for name in ("żółw", "bird", "bird")
        ],
    )
    Image.new("RGB", (200, 40)).save(tmp_path / case["image"])
    record = inference.infer(case, key, "maximum", profile, tmp_path)
    request = api.chat.completions.create.call_args.kwargs
    system, user = request["messages"]
    assert system == {"role": "system", "content": mistral.SYSTEM}
    assert user["role"] == "user"
    text, image = user["content"]
    assert text == {
        "type": "text",
        "text": mistral.USER_TEMPLATE.format(labels='["bird", "żółw"]'),
    }
    assert image["type"] == "image_url"
    assert request["max_tokens"] == 128000
    assert request["extra_body"]["provider"] == profile["routing"]
    assert request["extra_body"]["reasoning"] == {
        "effort": "high" if key == _LARGE else "max"
    }
    if key == _LARGE:
        assert request["temperature"] == 0
    else:
        assert "temperature" not in request
    record["status"] = response_status(record)
    assert not _record_problems(case, record, profile)
    record["system_prompt"] = "changed"
    assert _record_problems(case, record, profile) == ["Mistral system prompt mismatch"]


def test_dictionary_stream() -> None:
    """Retain complete boxes with original geometry, duplicate and unknown labels."""
    case = dict(width=200, height=40)
    row = dict(
        prompt_style=mistral.STYLE,
        predicted=_BOX + "\n" + _BOX,
        uploaded_size=[100, 20],
    )
    box = dict(label="unknown", box=[20, 10, 180, 40], confidence=1.0)
    assert response_status(row) == "returned"
    assert inference.parse_objects(case, row, _FORMAT, "strict") == [box, box]
    assert inference.parse_objects(case, row, _FORMAT) == [box, box]
    assert response_status(dict(row, predicted="None")) == "returned"
    assert inference.parse_objects(case, dict(row, predicted="None"), _FORMAT) == []
    assert response_status(dict(row, predicted="", finish_reason="error")) == "error"
    assert response_status(dict(row, predicted="", truncated=True)) == "truncated"
    assert response_status(dict(row, predicted="")) == "empty"
    assert response_status(dict(row, prompt_style=None)) == "invalid_json"
    for text in (
        '{"point_2d":[4,5],"label":"a"}',
        '{"wrapper":' + _BOX + "}",
        _BOX.replace("250", "true"),
        _BOX.replace("250", "NaN"),
        _BOX.replace('"label":', '"label":"other","label":'),
    ):
        invalid = dict(row, predicted=text)
        assert response_status(invalid) == "invalid_json"
        assert not inference.parse_objects(case, invalid, _FORMAT, "strict")
        assert not inference.parse_objects(case, invalid, _FORMAT)


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("Found: " + _BOX + " and " + _BOX, 0),
        ("[" + _BOX + "][" + _BOX + "]", 0),
        (_BOX + '\n{"box_2d":[1,2, "label":"a"}\n' + _BOX, 1),
        (_BOX + '\n{"box_2d":[1,2', 1),
        ("[" + _BOX + "]", 1),
    ],
)
def test_cookbook_uses_shared_recovery(text: str, count: int) -> None:
    """Keep the same recovery boundaries as other V2 requests."""
    case = dict(width=200, height=40)
    row = dict(predicted=text, uploaded_size=[100, 20])
    cookbook = dict(row, prompt_style=mistral.STYLE)
    expected = inference.parse_objects(case, row, _FORMAT)
    assert len(expected) == count
    assert inference.parse_objects(case, cookbook, _FORMAT) == expected
    assert not inference.parse_objects(case, cookbook, _FORMAT, "strict")


@pytest.mark.parametrize("key", _MODELS)
def test_mistral_reports(key: str) -> None:
    """Verify every published arm against the selection, request and subset scores."""
    release, cases = load_release(_ROOT)
    report = json.loads((_ROOT / f"reports/{key}-v2.json").read_text())
    summary = with_report_results(
        BenchmarkSummary(None, (), [], []), _ROOT / "results", None, {key}, {}
    )
    rows = {r["effort"]: r["tasks"] for r in summary_to_dict(summary)["models"]}
    assert rows.keys() == report["arms"].keys()
    assert set(rows) == ({"high"} if key == _LARGE else {"low", "high"})
    for lane, tasks in report["arms"].items():
        detection = tasks["detection"]
        profile = detection["request_profile"]
        assert (
            profile["system_sha256"]
            == hashlib.sha256(mistral.SYSTEM.encode()).hexdigest()
        )
        assert profile["user_template"] == mistral.USER_TEMPLATE
        assert profile["wire"] == report["model"]
        assert profile["format"] == _FORMAT
        encoded = json.dumps(profile, sort_keys=True).encode()
        assert hashlib.sha256(encoded).hexdigest() == detection["configuration_sha256"]
        assert detection["dataset_sha256"] == release["dataset_sha256"]
        groups = detection["subsets"]
        assert {k: s["images"] for k, s in groups.items()} == Counter(
            c["subset"] for c in cases
        )
        tp, fp, fn = (sum(s[k] for s in groups.values()) for k in ("tp", "fp", "fn"))
        assert detection["metrics"] == pytest.approx(
            dict(
                map50=mean(s["map50"] for s in groups.values()),
                precision=tp / (tp + fp),
                recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn),
            )
        )
        if key != _LARGE:
            text = tasks["text"]
            model = load_config(_CONFIGS / "mistral-5.yaml").models[key]
            assert inference_hash(model) == text["configuration_sha256"]
            assert model.detection_v2["format"] == profile["format"]
            policy = json.loads((_CONFIGS / "text_release.json").read_text())
            assert text["selection_sha256"] == policy["selection_hash"]
            assert text["dataset_sha256"] == policy["dataset_hash"]
            weighted = sum(s["score"] * s["pairs"] for s in text["subsets"].values())
            assert weighted / 600 == pytest.approx(text["metrics"]["overall"])
        for task, run in tasks.items():
            result = rows[lane][task]
            assert (
                result["evaluated_sample_count"]
                == sum(run["finish_reasons"].values())
                == 600
            )
            assert result["metrics"] == {
                k: round(v * 100, 2) for k, v in run["metrics"].items()
            }
            assert not run["finish_reasons"].get("error")
            recovery = run.get("recovery")
            assert result["provenance"].get("recovery") == recovery
            expected = _RETRIED.get((key, lane, task))
            assert (recovery is not None) == (expected is not None)
            if recovery:
                field = "sample_index" if task == "text" else "case_id"
                assert recovery[field] == expected
                assert recovery["original_archive_sha256"] != run["archive_sha256"]
                assert recovery["original_finish_reason"] == "error"
                assert recovery["retry_attempts"] == 1
                assert recovery["retry_finish_reason"] == "stop"
                assert recovery["retry_http_status"] == 200
            if task == "detection":
                assert (
                    result["failed_sample_count"]
                    == 600 - run["response_status"]["returned"]
                )


def test_error_is_distinct_from_missing() -> None:
    """Require a recorded error finish and keep missing records ineligible."""
    name = "mistral-5-nano-v2.json"
    report = json.loads((_ROOT / "reports" / name).read_text())
    run = report["arms"]["high"]["detection"]
    run.pop("recovery")
    run["response_status"]["returned"] -= 1
    run["finish_reasons"]["stop"] -= 1
    run["response_status"]["error"] = run["finish_reasons"]["error"] = 1
    result = _task_result(report, "detection", "high", "", name)
    assert result.provenance["finish_reasons"] == run["finish_reasons"]
    run["response_status"]["missing"] = run["response_status"].pop("error")
    with pytest.raises(ValueError, match="finish reasons"):
        _task_result(report, "detection", "high", "", name)
