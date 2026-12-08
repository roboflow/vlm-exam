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

from abc import abstractmethod
from copy import deepcopy
from typing import Any

import openai
from PIL import Image

from vlm_exam.providers.base import (
    EMPTY_RESPONSE_TEXT,
    Provider,
    RetryStats,
    Usage,
    call_with_retries,
)
from vlm_exam.providers.image_upload import (
    OPENROUTER_JPEG_QUALITY,
    OPENROUTER_MAX_BASE64_BYTES,
    jpeg_data_url_under_max_base64_bytes,
)


class ChatVisionProvider(Provider):
    """Send a JPEG image and prompt through a Chat Completions client."""

    _provider_name: str | None = None

    def __init__(
        self,
        model: str,
        provider_model_id: str | None,
        options: dict[str, Any] | None,
        client: openai.OpenAI,
    ) -> None:
        self._model = model
        self._provider_model_id = provider_model_id or model
        self._options = deepcopy(options or {})
        self._client = client
        self._encoded_cache: tuple[Image.Image, str, tuple[int, int]] | None = None

    @abstractmethod
    def _completion_options(self, effort: str) -> dict[str, Any]: ...

    @property
    def model(self) -> str:
        return self._model

    def _encode_image(self, image: Image.Image) -> tuple[str, tuple[int, int]]:
        # The runner probes uploaded_image_size() and then predict() with
        # the same image object; a one-slot cache avoids encoding twice.
        cached = self._encoded_cache
        if cached is not None and cached[0] is image:
            return cached[1], cached[2]
        data_url, uploaded_size = jpeg_data_url_under_max_base64_bytes(
            image,
            OPENROUTER_MAX_BASE64_BYTES,
            quality=OPENROUTER_JPEG_QUALITY,
        )
        self._encoded_cache = (image, data_url, uploaded_size)
        return data_url, uploaded_size

    def uploaded_image_size(self, image: Image.Image) -> tuple[int, int] | None:
        _, uploaded_size = self._encode_image(image)
        if uploaded_size == image.size:
            return None
        return uploaded_size

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        effort: str,
    ) -> tuple[str, Usage, RetryStats]:
        data_url, _ = self._encode_image(image)

        response, retry_stats = call_with_retries(
            lambda: self._client.chat.completions.create(
                model=self._provider_model_id,
                **self._completion_options(effort),
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
        )

        if not response.choices:
            answer = EMPTY_RESPONSE_TEXT
        else:
            message = response.choices[0].message
            answer = (message.content or EMPTY_RESPONSE_TEXT).strip()

        usage = response.usage
        return (
            answer,
            Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
                metadata={
                    "provider": getattr(response, "provider", None)
                    or self._provider_name,
                    "generation_id": response.id,
                    "model": response.model,
                    "finish_reason": (
                        response.choices[0].finish_reason if response.choices else None
                    ),
                    "reported": usage.model_dump() if usage else {},
                }
                if self._options or self._provider_name
                else {},
            ),
            retry_stats,
        )
