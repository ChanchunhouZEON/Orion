# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Verify all public packaged crates and an external consumer. Never uploads."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import tomllib

from versions import cargo_versions
from common import PACKAGES, audit_names, checksums, clean_env, extract, run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--archives", type=Path, help="Reuse an already cargo-verified set of archives"
)
parser.add_argument("--allow-dirty", action="store_true")
args = parser.parse_args()
repo = Path(__file__).resolve().parents[3]
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
env = clean_env()
versions = cargo_versions(repo)
with tempfile.TemporaryDirectory(prefix="orion-crate-validation-") as temporary:
    scratch = Path(temporary)
    if args.archives:
        package_dir = args.archives.resolve()
    else:
        target = scratch / "package-target"
        # Validate extracted archives together below, including the CLI installation.
        # The registry may have the same version but different code.
        command = [
            "cargo",
            "package",
            "--locked",
            "--no-verify",
            "--workspace",
            "--exclude",
            "adsampling",
            "--exclude",
            "orion-ann-python",
            "--exclude",
            "orion-ann-wasm",
            "--target-dir",
            target,
        ]
        if args.allow_dirty:
            command.append("--allow-dirty")
        run(command, repo, env)
        package_dir = target / "package"
    archives = sorted(package_dir.glob("*.crate"))
    assert len(archives) == len(PACKAGES), [p.name for p in archives]
    extracted = scratch / "extracted"
    extracted.mkdir()
    packages = {}
    for archive in archives:
        names = extract(archive, extracted)
        audit_names(names)
        root = extracted / names[0].split("/")[0]
        manifest = tomllib.loads((root / "Cargo.toml").read_text())
        package = manifest["package"]
        name = package["name"]
        assert name in PACKAGES and package["version"] == versions[name], package
        assert (root / "LICENSE").is_file() and (root / "README.md").is_file(), name
        packages[name] = root
        shutil.copy2(archive, output / archive.name)
    assert set(packages) == PACKAGES, packages
    assert (packages["orion-ann-parlay"] / "cpp/bridge.cpp").is_file()
    assert (packages["orion-ann-parlay"] / "vendor/algorithms/vamana/index.h").is_file()
    assert not (
        packages["orion-ann"] / "configs"
    ).exists(), "dataset presets belong to benchmark"

    # Resolve the candidate from extracted archives, even after publication.
    # The consumer has no dependency on the checkout, scripts, or its .cargo flags.
    patches = "[patch.crates-io]\n" + "".join(
        f"{name} = {{ path = {json.dumps(str(path))} }}\n"
        for name, path in sorted(packages.items())
    )
    consumer = scratch / "consumer"
    (consumer / "src").mkdir(parents=True)
    (consumer / "Cargo.toml").write_text(
        f"""[package]
name = "orion-release-consumer"
version = "0.0.0"
edition = "2021"
[dependencies]
orion-ann = "={versions['orion-ann']}"
"""
        + patches
    )
    shutil.copy2(Path(__file__).with_name("rust_smoke.rs"), consumer / "src/main.rs")
    env["CARGO_TARGET_DIR"] = str(scratch / "consumer-target")
    run(["cargo", "run", "--manifest-path", consumer / "Cargo.toml"], consumer, env)
    metadata = json.loads(
        run(["cargo", "metadata", "--format-version", "1"], consumer, env, capture=True)
    )
    for package in metadata["packages"]:
        if package["name"] in PACKAGES:
            assert Path(package["manifest_path"]).is_relative_to(extracted), package
    patch_file = scratch / "patches.toml"
    patch_file.write_text(patches)
    installed = scratch / "installed"
    run(
        [
            "cargo",
            "install",
            "--path",
            packages["orion-ann-cli"],
            "--debug",
            "--root",
            installed,
            "--config",
            patch_file,
        ],
        consumer,
        env,
    )
    run([installed / "bin/orion", "--help"], scratch, env)
    report = {
        "status": "passed",
        "packages": sorted(packages),
        "consumer": "f32/u8 default ParlayANN; calibration/search/snapshot",
        "cli_install": "passed",
        "artifacts": checksums(output),
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
