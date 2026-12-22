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
from typing import Any

STYLE = "mistral_cookbook_v1"
"""Mistral Cookbook bounding box instructions and dictionary stream."""

FORMAT = "xyxy_normalized_0_to_1000"
"""Coordinate format used by the Cookbook detection prompt."""

SYSTEM = (
    "You are an object detection vision model tasked with identifying objects "
    "in an image. Given a label and a type of identification, output the list "
    "of objects or entities requested.\n"
    "If the object or entity is not present, reply with None.\n"
    "\n"
    "# Types of Tasks\n"
    "- box_2d: Detect bounding boxes corresponding to the objects requested, "
    "with 4 coordinates: [xmin, ymin, xmax, ymax]\n"
    "- point_2d: Detect and point to the corresponding object, with 2 "
    "coordinates: [x, y]\n"
    "\n"
    "# Response Format\n"
    "Reply only with a list of dictionaries in the following standardized "
    "format:\n"
    '{<type_2d>: [...], "label": <string>}\n'
    '{<type_2d>: [...], "label": <string>}\n'
    "...\n"
    "All coordinates must be normalized between 0 and 1000.\n"
    "\n"
    "## Response Examples\n"
    "### Bounding Boxes\n"
    '{"box_2d": [200, 400, 500, 600], "label": "bird"}\n'
    '{"box_2d": [400, 900, 900, 600], "label": "person"}\n'
    "### Points\n"
    '{"point_2d": [200, 400], "label": "bird"}\n'
    '{"point_2d": [400, 900], "label": "person"}\n'
)
"""System message from mistralai/cookbook at 34edeec, bbox_getstarted.ipynb."""

USER_TEMPLATE = (
    "Generate bounding boxes for all instances of the following objects in this image. "
    "Use only these exact labels: {labels}."
)
"""Multi-class request used in the RF-ODv2 runs."""


def prompt(labels: tuple[str, ...]) -> str:
    """Render the canonical image-level label list."""
    return USER_TEMPLATE.format(
        labels=json.dumps(sorted(set(labels)), ensure_ascii=False)
    )


def parser_input(text: str, *, strict: bool) -> str:
    """Keep recovery input intact and frame complete Cookbook objects for strict V2."""
    if text.strip() == "None":
        return "[]"
    if not strict:
        return text

    text = text.strip()
    decoder = json.JSONDecoder()
    entries = []
    start = 0
    while start < len(text):
        if text[start] != "{":
            return ""
        try:
            _, end = decoder.raw_decode(text, start)
        except ValueError:
            return ""
        # Preserve duplicate keys and numeric literals for shared strict validation.
        entries.append(text[start:end])
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return "[" + ",".join(entries) + "]" if entries else ""


def validate_profile(profile: dict[str, Any]) -> None:
    """Require the measured request shape for the Cookbook adapter."""
    wire = profile["wire"]
    if (
        profile["prompt_style"] != STYLE
        or profile["provider"] != "openrouter"
        or profile["format"] != FORMAT
        or wire
        not in {
            "mistralai/mistral-large-4-0",
            "mistralai/mistral-5-nano",
            "mistralai/mistral-5-flash",
        }
    ):
        raise ValueError("Invalid Mistral Cookbook profile")
