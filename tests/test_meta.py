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

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from vlm_exam import detection_v2_inference as inference
from vlm_exam.config import load_config
from vlm_exam.detection_v2_runner import validate_request_profile
from vlm_exam.providers import build_model_provider
from vlm_exam.providers.meta import MetaProvider
from vlm_exam.summary_metadata import profile_details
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
