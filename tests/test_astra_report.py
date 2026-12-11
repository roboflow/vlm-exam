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

from vlm_exam.report_results import with_report_results
from vlm_exam.summary import BenchmarkSummary, summary_to_dict


def test_astra_category_repeat_and_efforts() -> None:
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/gpt-6.3-astra-v2.json").read_text())
    selection = report["ocr_low_selection"]
    delta = selection["changed_to_correct"] - selection["changed_to_incorrect"]
    assert selection["repeat_correct"] - selection["original_correct"] == delta
    low = report["arms"]["low"]["text"]
    assert low["metrics"]["single_string"] == pytest.approx(
        selection["repeat_correct"] / selection["pair_count"]
    )
    assert low["metrics"]["overall"] == pytest.approx(
        selection["original_full_score"] + delta / low["responses"]
    )

    summary = with_report_results(
        BenchmarkSummary(None, (), [], []),
        root / "results",
        None,
        {report["model"]},
        {},
    )
    rows = summary_to_dict(summary)["models"]
    assert len(rows) == 2
    for row in rows:
        lane = row["effort"]
        for task, result in row["tasks"].items():
            run = report["arms"][lane][task]
            assert result["sample_count"] == run["responses"] == 600
            assert result["metrics"] == {
                k: round(v * 100, 2) for k, v in run["metrics"].items()
            }
            (profile,) = result["configuration_details"]["variants"]
            expected = "max" if (lane, task) == ("high", "detection") else lane
            assert profile["reasoning"]["value"] == expected
            if (lane, task) == ("low", "text"):
                assert result["provenance"]["selection_note"] == low["selection_note"]
