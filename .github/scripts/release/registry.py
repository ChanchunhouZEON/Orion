# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Exercise the public Rust, CLI and Python packages outside the checkout."""
import re
import shutil
import sys
import tempfile
from pathlib import Path

from common import clean_env, run
from versions import cargo_versions, python_version


def stable_version(value):
    """Accept release tags and bare stable versions, never arbitrary pip specs."""
    value = value.removeprefix("v")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value):
        raise ValueError(f"Expected a stable release version, got {value!r}")
    return value


def release_versions(repo, requested):
    """A Rust release tag does not imply a matching wheel release."""
    rust = requested or cargo_versions(repo)["orion-ann"]
    return stable_version(rust), stable_version(python_version(repo / "orion-py"))


def verify(root, version, wheel_version):
    env = clean_env()
    scripts = Path(__file__).resolve().parent
    (root / "src").mkdir()
    shutil.copy2(scripts / "rust_smoke.rs", root / "src/main.rs")
    (root / "Cargo.toml").write_text(f"""[package]
name = "orion-registry-consumer"
version = "0.0.0"
edition = "2021"
[dependencies]
orion-ann = "={version}"
""")
    run(["cargo", "run"], root, env)
    env["CARGO_TARGET_DIR"] = str(root / "target")
    run(["cargo", "install", "orion-ann-cli", "--locked", "--root", root,
         "--version", f"={version}"], root, env)
    run([root / "bin/orion", "--help"], root, env)

    run([sys.executable, "-m", "venv", root / "venv"], root, env)
    python = root / "venv/bin/python"
    run([python, "-m", "pip", "install", "--only-binary=:all:", "--no-cache-dir",
         "--index-url", "https://pypi.org/simple", f"orion-ann=={wheel_version}"], root, env)
    run([python, "-m", "pip", "check"], root, env)
    run([python, "-I", scripts / "wheel_smoke.py"], root, env)


if __name__ == "__main__":
    requested = sys.argv[1] if len(sys.argv) > 1 else ""
    versions = release_versions(Path(__file__).resolve().parents[3], requested)
    with tempfile.TemporaryDirectory(prefix="orion-registry-") as directory:
        verify(Path(directory), *versions)
