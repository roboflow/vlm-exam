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
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import openai
import pytest
from PIL import Image

from vlm_exam.config import ModelConfig, PricingConfig, RouteConfig, load_config
from vlm_exam.providers import build_model_provider
from vlm_exam.providers.anthropic import stream_message
from vlm_exam.providers.base import Provider, RetryStats, Usage, is_retryable_error
from vlm_exam.providers.fallback import FallbackProvider, is_rate_limit_error
from vlm_exam.tasks.detection import DetectionCoordinateFormat


class _StubProvider(Provider):
    def __init__(
        self,
        model: str,
        *,
        responses: list[tuple[str, Usage] | Exception],
    ) -> None:
        self._model = model
        self._responses = list(responses)
        self.call_count = 0

    @property
    def model(self) -> str:
        return self._model

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        effort: str,
    ) -> tuple[str, Usage, RetryStats]:
        self.call_count += 1
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        answer, usage = outcome
        return answer, usage, RetryStats(attempts=1, inference_seconds=0.0)


def _rate_limit_error() -> anthropic.RateLimitError:
    return anthropic.RateLimitError("limited", response=MagicMock(), body=None)


class TestIsRateLimitError:
    def test_anthropic_rate_limit(self) -> None:
        assert is_rate_limit_error(_rate_limit_error())

    def test_openai_rate_limit(self) -> None:
        error = openai.RateLimitError("limited", response=MagicMock(), body=None)
        assert is_rate_limit_error(error)

    def test_google_quota_message(self) -> None:
        error = Exception(
            "429 RESOURCE_EXHAUSTED. quota exceeded for "
            "generate_requests_per_model_per_day"
        )
        assert is_rate_limit_error(error)

    def test_non_rate_limit_propagates(self) -> None:
        assert not is_rate_limit_error(ValueError("bad request"))


class TestFallbackProvider:
    def test_single_success(self) -> None:
        image = Image.new("RGB", (10, 10))
        primary = _StubProvider(
            "test-model",
            responses=[("answer", Usage(1, 2))],
        )
        provider = FallbackProvider(model="test-model", providers=[primary])
        answer, usage, _ = provider.predict(image, "prompt", "low")
        assert answer == "answer"
        assert usage.output_tokens == 2
        assert primary.call_count == 1

    def test_fails_over_on_rate_limit_and_sticks(self) -> None:
        image = Image.new("RGB", (10, 10))
        primary = _StubProvider(
            "test-model",
            responses=[
                _rate_limit_error(),
                _rate_limit_error(),
            ],
        )
        fallback = _StubProvider(
            "test-model",
            responses=[
                ("first", Usage(1, 1)),
                ("second", Usage(2, 2)),
            ],
        )
        provider = FallbackProvider(model="test-model", providers=[primary, fallback])
        answer_one, _, _ = provider.predict(image, "prompt", "low")
        answer_two, _, _ = provider.predict(image, "prompt", "low")
        assert answer_one == "first"
        assert answer_two == "second"
        assert primary.call_count == 1
        assert fallback.call_count == 2
        assert provider.active_route_index == 1

    def test_non_rate_limit_raises(self) -> None:
        image = Image.new("RGB", (10, 10))
        primary = _StubProvider("test-model", responses=[ValueError("broken")])
        provider = FallbackProvider(model="test-model", providers=[primary])
        with pytest.raises(ValueError, match="broken"):
            provider.predict(image, "prompt", "low")

    def test_last_route_rate_limit_retries_with_backoff(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("vlm_exam.providers.fallback.time.sleep", lambda _: None)
        image = Image.new("RGB", (10, 10))
        primary = _StubProvider(
            "test-model",
            responses=[
                _rate_limit_error(),
                _rate_limit_error(),
                ("recovered", Usage(1, 1)),
            ],
        )
        provider = FallbackProvider(model="test-model", providers=[primary])
        answer, _, _ = provider.predict(image, "prompt", "low")
        assert answer == "recovered"
        assert primary.call_count == 3

    def test_all_routes_exhausted_raises_last_error(self) -> None:
        image = Image.new("RGB", (10, 10))
        primary = _StubProvider(
            "test-model",
            responses=[_rate_limit_error()],
        )
        fallback = _StubProvider(
            "test-model",
            responses=[
                _rate_limit_error(),
                _rate_limit_error(),
                _rate_limit_error(),
                _rate_limit_error(),
            ],
        )
        provider = FallbackProvider(model="test-model", providers=[primary, fallback])
        with pytest.raises(anthropic.RateLimitError):
            provider.predict(image, "prompt", "low")


class TestBuildModelProvider:
    @pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
    @pytest.mark.parametrize("effort", ["low", "high"])
    def test_claude_text_stream(self, model: str, effort: str) -> None:
        """Check that the 5.6 profiles reproduce the direct Messages request."""
        path = Path(__file__).resolve().parents[1] / "src/vlm_exam/configs"
        config = load_config(path / "claude-5-6.yaml").models[model]
        with patch("anthropic.Anthropic") as client:
            client.return_value.base_url = "https://api.anthropic.com/"
            provider = build_model_provider(model, config)
            messages = client.return_value.messages
            stream = messages.stream.return_value.__enter__.return_value
            message = stream.get_final_message.return_value
            message.content = [
                MagicMock(type="thinking"),
                MagicMock(type="text", text="ab"),
                MagicMock(type="text", text="cd"),
            ]
            message.stop_reason = "end_turn"
            message.usage = MagicMock(input_tokens=42, output_tokens=7)
            answer, usage, _ = provider.predict(
                Image.new("RGB", (10, 10)), "read", effort
            )
        messages.create.assert_not_called()
        messages.stream.assert_called_once()
        request = messages.stream.call_args.kwargs
        assert request["model"] == model
        assert request["max_tokens"] == 128000
        assert request["thinking"] == {"type": "adaptive"}
        assert request["output_config"] == {"effort": effort}
        image, text = request["messages"][0]["content"]
        assert image["source"]["media_type"] == "image/png"
        assert text == {"type": "text", "text": "read"}
        assert answer == "abcd"
        assert usage == Usage(42, 7, {"stop_reason": "end_turn"})

    def test_claude_interrupted_stream(self) -> None:
        """Keep partial text from an interrupted stream out of the scorer."""
        client = MagicMock(base_url="https://api.anthropic.com")
        stream = client.messages.stream.return_value.__enter__.return_value
        message = stream.get_final_message.return_value
        message.content = [MagicMock(type="text", text="partial")]
        message.stop_reason = None
        with pytest.raises(httpx.RemoteProtocolError) as error:
            stream_message(client, model="claude-opus-5-6")
        assert is_retryable_error(error.value)

    def test_claude_stream_refusal(self) -> None:
        """Keep terminal refusals as scored responses without retrying."""
        model = "claude-sonnet-5-6"
        path = Path(__file__).resolve().parents[1] / "src/vlm_exam/configs"
        config = load_config(path / "claude-5-6.yaml").models[model]
        with patch("anthropic.Anthropic") as client:
            client.return_value.base_url = "https://api.anthropic.com"
            messages = client.return_value.messages
            stream = messages.stream.return_value.__enter__.return_value
            message = stream.get_final_message.return_value
            message.stop_reason = "refusal"
            message.content = []
            answer, usage, _ = build_model_provider(model, config).predict(
                Image.new("RGB", (10, 10)), "read", "low"
            )
        messages.stream.assert_called_once()
        assert answer == "[model refused to answer]"
        assert usage.metadata == {"stop_reason": "refusal"}

    @pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
    def test_claude_direct_route(self, model: str) -> None:
        """Reject a conflicting endpoint before submitting benchmark images."""
        client = MagicMock(base_url="https://gateway.invalid")
        with pytest.raises(ValueError, match="ANTHROPIC_BASE_URL"):
            stream_message(client, model=model)
        client.messages.stream.assert_not_called()

    def test_claude_legacy_request(self) -> None:
        """Keep existing Claude routes on their original request settings."""
        model = "claude-opus-5-5"
        with patch("anthropic.Anthropic") as client:
            provider = build_model_provider(model, load_config().models[model])
            messages = client.return_value.messages
            messages.create.return_value.content = []
            answer, _, _ = provider.predict(Image.new("RGB", (10, 10)), "read", "low")
        messages.stream.assert_not_called()
        assert messages.create.call_args.kwargs["max_tokens"] == 16384
        assert "thinking" not in messages.create.call_args.kwargs
        assert answer == "[model refused to answer]"

    def test_single_route_returns_concrete_provider(self) -> None:
        model_config = ModelConfig(
            name="GPT",
            lab="openai",
            routes=(RouteConfig("openai"),),
            pricing=PricingConfig(1.0, 2.0),
            detection_coordinate_format=(
                DetectionCoordinateFormat.XYXY_ABSOLUTE_ORIGINAL_IMAGE
            ),
        )
        stub = _StubProvider("gpt-5.5", responses=[("ok", Usage(1, 1))])
        with patch(
            "vlm_exam.providers.create_provider",
            return_value=stub,
        ) as create_provider:
            provider = build_model_provider("gpt-5.5", model_config)
        create_provider.assert_called_once_with(
            "openai",
            model="gpt-5.5",
            api_key=None,
            provider_model_id=None,
            resolution_tier="high",
        )
        assert provider is stub

    def test_multiple_routes_returns_fallback(self) -> None:
        model_config = ModelConfig(
            name="Gemini",
            lab="google",
            routes=(
                RouteConfig("google"),
                RouteConfig("openrouter", "google/gemini-3.1-pro-preview"),
            ),
            pricing=PricingConfig(2.0, 12.0),
            detection_coordinate_format=(
                DetectionCoordinateFormat.YXYX_NORMALIZED_0_TO_1000
            ),
        )
        primary = _StubProvider("gemini-3.1-pro-preview", responses=[])
        fallback = _StubProvider("gemini-3.1-pro-preview", responses=[])
        with patch(
            "vlm_exam.providers.create_provider",
            side_effect=[primary, fallback],
        ):
            provider = build_model_provider("gemini-3.1-pro-preview", model_config)
        assert isinstance(provider, FallbackProvider)

    def test_mixed_resize_routes_raise(self) -> None:
        model_config = ModelConfig(
            name="Claude Mixed",
            lab="anthropic",
            routes=(
                RouteConfig("anthropic"),
                RouteConfig("openrouter", "anthropic/claude"),
            ),
            pricing=PricingConfig(2.0, 12.0),
            detection_coordinate_format=(
                DetectionCoordinateFormat.YXYX_NORMALIZED_0_TO_1000
            ),
        )
        with pytest.raises(ValueError, match="pre-resize"):
            build_model_provider("claude-mixed", model_config)


class TestUploadedImageSize:
    def test_default_provider_returns_none(self) -> None:
        stub = _StubProvider("gpt-5.5", responses=[])
        assert stub.uploaded_image_size(Image.new("RGB", (640, 480))) is None
