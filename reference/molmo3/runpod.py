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

"""Create, inspect and stop the isolated Molmo RF-ODv2 RunPod worker."""

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any


def call(query: str) -> dict[str, Any]:
    """Call RunPod without persisting or logging the API credential."""
    request = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": query}).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    if result.get("errors"):
        raise RuntimeError(json.dumps(result["errors"]))
    return result["data"]


def main() -> None:
    """Manage only the pod explicitly named by the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Start a billable RTX A6000 pod")
    create.add_argument("--public-key", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    for name in ("status", "stop"):
        command = commands.add_parser(name)
        command.add_argument("--pod-id", required=True)
    args = parser.parse_args()
    if args.command == "create":
        if args.output.exists():
            parser.error(
                "Output already exists; inspect that pod before creating another"
            )
        key = json.dumps(args.public_key.read_text().strip())
        query = """mutation { podFindAndDeployOnDemand(input: {
            cloudType: SECURE, gpuCount: 1, volumeInGb: 0,
            containerDiskInGb: 100, minVcpuCount: 8, minMemoryInGb: 32,
            gpuTypeId: "NVIDIA RTX A6000", name: "molmo3-4b-rfodv2",
            imageName: "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04",
            ports: "22/tcp", startSsh: true,
            env: [{key: "PUBLIC_KEY", value: PUBLIC_KEY_VALUE}]
        }) { id name desiredStatus costPerHr } }""".replace("PUBLIC_KEY_VALUE", key)
    elif args.command == "status":
        query = """query { pod(input: {podId: POD_ID}) {
            id name desiredStatus costPerHr
            runtime { ports { ip isIpPublic privatePort publicPort type } }
        } }""".replace("POD_ID", json.dumps(args.pod_id))
    else:
        query = """mutation { podStop(input: {podId: POD_ID}) {
            id desiredStatus
        } }""".replace("POD_ID", json.dumps(args.pod_id))
    result = call(query)
    encoded = json.dumps(result, indent=2) + "\n"
    print(encoded, end="")
    if args.command == "create":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)


if __name__ == "__main__":
    main()
