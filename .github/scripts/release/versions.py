# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Read candidate versions without assuming all workspace crates release together."""
import json
import subprocess
import tomllib


def cargo_versions(repo):
    data = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=repo,
    )
    return {p["name"]: p["version"] for p in json.loads(data)["packages"]}


def python_version(repo):
    with (repo / "pyproject.toml").open("rb") as manifest:
        return tomllib.load(manifest)["project"]["version"]
