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
from typing import Any

import openai

from vlm_exam.providers.base import REQUEST_TIMEOUT_SECONDS
from vlm_exam.providers.chat_vision import ChatVisionProvider


def meta_client(api_key: str | None = None) -> openai.OpenAI:
    """Create a client for the direct Meta Model API using Meta credentials."""
    return openai.OpenAI(
        base_url="https://api.meta.ai/v1",
        api_key=api_key or os.environ["META_API_KEY"],
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )


def meta_completion_options(effort: str, max_tokens: int | None) -> dict[str, Any]:
    """Build the native reasoning, token budget and storage parameters."""
    options: dict[str, Any] = {"reasoning_effort": effort, "store": False}
    if max_tokens is not None:
        options["max_completion_tokens"] = max_tokens
    return options


class MetaProvider(ChatVisionProvider):
    """Call Meta's direct Chat Completions endpoint for image tasks."""

    _provider_name = "Meta"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        provider_model_id: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if options and options.keys() - {"reasoning_effort", "max_completion_tokens"}:
            raise ValueError("Unsupported direct Meta route options")
        super().__init__(model, provider_model_id, options, meta_client(api_key))

    def _completion_options(self, effort: str) -> dict[str, Any]:
        native = self._options.get("reasoning_effort", {}).get(effort, effort)
        return meta_completion_options(
            native, self._options.get("max_completion_tokens")
        )
