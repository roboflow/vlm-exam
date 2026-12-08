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

import os
from copy import deepcopy
from typing import Any

import openai

from vlm_exam.providers.base import REQUEST_TIMEOUT_SECONDS
from vlm_exam.providers.chat_vision import ChatVisionProvider

_BASE_URL = "https://openrouter.ai/api/v1"
_MAX_OUTPUT_TOKENS = 16384
# Mistral Large 4 only offers reasoning "high" or "none"; at "high" its
# thinking trace alone regularly exceeds 16k tokens on OCR and detection
# images and the answer comes back empty, so it gets a larger budget.
_MAX_OUTPUT_TOKENS_BY_MODEL = {"mistralai/mistral-large-4-0": 65536}


def _max_output_tokens(provider_model_id: str) -> int:
    return _MAX_OUTPUT_TOKENS_BY_MODEL.get(provider_model_id, _MAX_OUTPUT_TOKENS)


_REASONING_REQUIRED_MODELS = frozenset(
    {
        "qwen/qwen3.8-max",
        "z-ai/glm-5.3-flash",
    }
)


def _reasoning_config(effort: str, provider_model_id: str) -> dict[str, Any]:
    # Qwen and GLM default to extended reasoning, which at "low" effort
    # bloats latency and truncates the answer inside the reasoning trace;
    # disabling it keeps low-effort runs fast and well-formed.
    # Gemini, Muse Spark, Qwen3.8 Max, and GLM 5.3 Flash on OpenRouter
    # require reasoning and reject enabled=False.
    if (
        provider_model_id.startswith(("google/", "meta/"))
        or provider_model_id in _REASONING_REQUIRED_MODELS
    ):
        return {"effort": effort}
    if effort == "low":
        return {"enabled": False}
    return {"effort": effort}


class OpenRouterProvider(ChatVisionProvider):
    """OpenRouter provider for OpenAI-compatible vision models.

    Serves any OpenRouter model that accepts image input through the
    chat completions API. The vlm-exam model key is decoupled from the
    OpenRouter slug via ``provider_model_id`` so result files and
    leaderboard lookups keep using the short key.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        provider_model_id: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            options: Frozen routing, reasoning and output-token settings.
            model: vlm-exam model key, reported as ``model`` and used in
                result filenames and config lookups.
            api_key: Optional OpenRouter API key. Falls back to the
                ``OPENROUTER_API_KEY`` environment variable.
            provider_model_id: OpenRouter model slug to call (e.g.
                ``"qwen/qwen3.7-plus"``). Defaults to ``model``.
        """
        client = openai.OpenAI(
            base_url=_BASE_URL,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )
        super().__init__(model, provider_model_id, options, client)

    def _completion_options(self, effort: str) -> dict[str, Any]:
        return {
            "max_tokens": self._options.get(
                "max_tokens", _max_output_tokens(self._provider_model_id)
            ),
            "extra_body": self.request_options(effort),
        }

    def request_options(self, effort: str) -> dict[str, Any]:
        """Return explicit settings for an effort, preserving historical defaults."""
        reasoning = self._options.get("reasoning", {}).get(
            effort, _reasoning_config(effort, self._provider_model_id)
        )
        body = {"reasoning": deepcopy(reasoning)}
        if "provider" in self._options:
            body["provider"] = deepcopy(self._options["provider"])
        return body
