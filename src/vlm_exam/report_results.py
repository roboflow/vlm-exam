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
from dataclasses import replace
from pathlib import Path
from typing import Any

from vlm_exam import detection_v2_mistral as mistral
from vlm_exam.metrics import RunGroups
from vlm_exam.summary import (
    _TEXT_TASK,
    OVERVIEW_TASKS,
    BenchmarkSummary,
    CostSummary,
    MetricValue,
    ModelProtocolSummary,
    ModelSummary,
    ModelTaskResult,
    SpeedSummary,
    TokenSummary,
    _overall,
)
from vlm_exam.summary_metadata import profile_details


def _task_result(
    report: dict[str, Any], task: str, effort: str, timestamp: str, filename: str
) -> ModelTaskResult:
    row = report["arms"][effort][task]
    count = row["responses"]
    statuses = row["response_status"]
    valid = (
        {"ok", "invalid_response"}
        if task == "text"
        else {"returned", "invalid_json", "truncated", "empty"}
    )
    if task == "detection" and report.get("detection_prompt_style") == mistral.STYLE:
        valid.add("error")
        finishes = row["finish_reasons"]
        if (
            sum(finishes.values()) != count
            or statuses.get("error", 0) != finishes.get("error", 0)
            or statuses.get("truncated", 0) != finishes.get("length", 0)
        ):
            raise ValueError(f"Inconsistent finish reasons in {filename}: {effort}")
    if count != 600 or sum(statuses.values()) != count or statuses.keys() - valid:
        raise ValueError(f"Incomplete {task} run in {filename}: {effort}")
    metrics = {key: value * 100 for key, value in row["metrics"].items()}
    primary = "map50" if task == "detection" else "overall"
    tokens = row["input_tokens"] + row["output_tokens"]
    cost = row["standard_rate_usd"]
    seconds = row["mean_seconds"]
    identity = row["configuration_sha256"]
    profile = profile_details(
        {
            "provider": report["provider"],
            "wire": report["model"],
            "max_output_tokens": report["max_completion_tokens"],
            effort: row.get("native_effort") or report["reasoning_effort"][effort],
            "routing": report.get("routing"),
        },
        effort,
    )
    provenance = {
        "report": f"reports/{filename}",
        "dataset_sha256": row["dataset_sha256"],
        "archive_sha256": row["archive_sha256"],
        "configurations": [identity],
    }
    if "upstream_provider" in report:
        provenance["upstream_provider"] = report["upstream_provider"]
    if "recovery" in row:
        provenance["recovery"] = row["recovery"]
    if row.get("finish_reasons", {}).get("error"):
        provenance["finish_reasons"] = row["finish_reasons"]
    if task == "detection":
        if "detection_prompt_style" in report:
            provenance.update(
                prompt_style=report["detection_prompt_style"],
                coordinate_format=report["coordinate_format"],
            )
        provenance.update(
            protocol="detection-v2",
            native_effort={"low": "minimum", "high": "maximum"}[effort],
            complete=True,
            accepted_failure_count=0,
        )
    else:
        provenance["selection_sha256"] = row["selection_sha256"]
        if "selection_note" in row:
            provenance["selection_note"] = row["selection_note"]
    return ModelTaskResult(
        primary_metric=MetricValue(primary, metrics[primary]),
        metrics=metrics,
        metric_runs={key: (score,) for key, score in metrics.items()},
        run_count=1,
        sample_count=count,
        evaluated_sample_count=count,
        failed_sample_count=count - statuses.get("returned", 0)
        if task == "detection"
        else 0,
        tokens=TokenSummary(
            row["input_tokens"], row["output_tokens"], tokens, tokens / count
        ),
        cost=CostSummary(cost, cost / count),
        speed=SpeedSummary(seconds * count, seconds),
        timestamps=(timestamp,),
        timestamp=timestamp,
        provenance=provenance,
        configuration_details={
            "status": "uniform",
            "record_count": count,
            "variants": [{"id": identity, "record_count": count, **profile}],
        },
        subsets=row["subsets"] if task == "detection" else None,
    )


def with_report_results(
    summary: BenchmarkSummary,
    directory: Path,
    effort: str | None,
    models: set[str] | None,
    groups: RunGroups,
) -> BenchmarkSummary:
    """Apply reviewed aggregate runs to the website's canonical results export."""
    root = directory.resolve().parent
    index = root / "reports/leaderboard.json"
    if directory.resolve() != root / "results" or not index.is_file():
        return summary
    policy = json.loads((root / "datasets/detection/v2/release.json").read_text())
    archives = {(r["model"], r["effort"]): r["sha256"] for r in policy["runs"]}
    entries = {(m.key, m.effort): m for m in summary.models}
    latest = summary.generated_at or ""
    for entry in json.loads(index.read_text()):
        key = entry["key"]
        if models is not None and key not in models:
            continue
        report = json.loads((index.parent / entry["report"]).read_text())
        counts = [
            (
                max(
                    len(groups.get((task, lane, key), [])),
                    int(task in entry["lanes"][lane]),
                ),
                required,
            )
            for lane in summary.protocol.efforts
            for task, required in summary.protocol.repeats_by_task.items()
        ]
        protocol = ModelProtocolSummary(
            "full",
            "complete"
            if all(n == required for n, required in counts)
            else "incomplete",
            sum(n for n, _ in counts),
            summary.protocol.runs_per_model,
        )
        for lane, published in entry["lanes"].items():
            if not published or effort not in (None, lane):
                continue
            model = entries.get((key, lane))
            native = {"low": "minimum", "high": "maximum"}[lane]
            tasks = dict(model.tasks) if model else {}
            for task, source in published.items():
                previous = model.tasks.get(task) if model else None
                if task == "detection":
                    hashes = (
                        [archives[key, native]] if (key, native) in archives else []
                    )
                else:
                    hashes = (
                        [
                            s["sha256"]
                            for s in (previous.provenance or {}).get("result_files", [])
                        ]
                        if previous
                        else []
                    )
                if previous and hashes != [source.get("supersedes_sha256")]:
                    continue
                tasks[task] = _task_result(
                    report, task, lane, source["timestamp"], entry["report"]
                )
                latest = max(latest, source["timestamp"])
            entries[key, lane] = ModelSummary(
                f"{key}:{lane}",
                key,
                entry["name"],
                entry["lab"],
                lane,
                tasks,
                _overall({k: v for k, v in tasks.items() if k in OVERVIEW_TASKS}),
                protocol,
            )
    definitions = summary.tasks
    if not any(t.key == "text" for t in definitions) and any(
        "text" in m.tasks for m in entries.values()
    ):
        definitions = [_TEXT_TASK, *definitions]
    return replace(
        summary,
        models=list(entries.values()),
        tasks=definitions,
        generated_at=latest or None,
        efforts=tuple(sorted({m.effort for m in entries.values()})),
    )
