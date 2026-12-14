# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Optional real CLI coverage; set ORION_BINARY to the freshly built orion-sweep executable."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

BINARY = os.environ.get("ORION_BINARY")


@unittest.skipUnless(BINARY, "set ORION_BINARY to exercise native-byte sweeps")
class NativeByteCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = [bytes(i * 7 + j % 3 for j in range(128)) for i in range(16)]
        records = [struct.pack("<I", 128) + row for row in rows]
        (self.root / "base.bvecs").write_bytes(b"".join(records))
        (self.root / "query.bvecs").write_bytes(b"".join(records[:4]))
        (self.root / "gt.ivecs").write_bytes(
            b"".join(struct.pack("<II", 1, i) for i in range(4))
        )
        with (self.root / "graph.staged").open("wb") as graph:
            graph.write(struct.pack("<6I", 0x53544147, 3, 16, 15, 0, 0))
            for i in range(16):
                graph.write(
                    struct.pack("<18I", 15, 0, 0, *(j for j in range(16) if j != i))
                )
        self.options = [
            "--base",
            self.root / "base.bvecs",
            "--query",
            self.root / "query.bvecs",
            "--groundtruth",
            self.root / "gt.ivecs",
            "--staged-file",
            self.root / "graph.staged",
            "--cache-dir",
            self.root / "cache",
            "--graph-degree",
            15,
            "--max-extra",
            0,
            "--k",
            1,
            "--search-list-sizes",
            16,
            "--threads",
            2,
            "--trials",
            1,
        ]

    def run_cli(self, dataset, *extra, success=True):
        result = subprocess.run(
            [str(Path(BINARY).resolve()), dataset, *map(str, self.options), *extra],
            text=True,
            capture_output=True,
            timeout=90,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_nonpreset_dimension_search_and_reload(self):
        for name in ("base.bvecs", "query.bvecs"):
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(
                b"".join(
                    struct.pack("<I", 31) + original[i + 4 : i + 35]
                    for i in range(0, len(original), 132)
                )
            )
        for storage in ("u8", "f32"):
            flags = ["--dimension", "31", "--vector-storage", storage]
            if storage == "f32":
                flags += ["--admission", "l2-u8", "--rerank", "f32"]
            for _ in range(2):
                result = self.run_cli("sift10m", *flags)
                self.assertRegex(result.stdout + result.stderr, r"R@1=1\.0000")

    def test_all_large_presets_use_one_byte_base(self):
        for dataset in ["sift10m", "sift100m", "sift1b"]:
            with self.subTest(dataset=dataset):
                report = json.loads(self.run_cli(dataset, "--preflight").stdout)
                self.assertEqual(report["vector_storage"], "u8")
                self.assertEqual(report["base_u8_bytes"], 16 * 128)
                self.assertEqual(report["base_f32_bytes"], 0)
                self.assertEqual(report["l2_u8_admission_bytes"], 0)

    def test_import_reload_and_search_have_no_f32_rerank_or_sidecar(self):
        self.run_cli("sift10m", "--prepare-only")
        (self.root / "graph.staged").unlink()
        result = self.run_cli("sift10m")
        log = result.stdout + result.stderr
        self.assertIn('"vector_storage": "u8"', log)
        self.assertIn('"admission": "NativeL2U8"', log)
        self.assertIn('"rerank": "None"', log)
        self.assertRegex(log, r"R@1=1\.0000")
        self.assertRegex(log, r"f32=0\)")
        self.assertEqual(list((self.root / "cache").glob("*.qds*")), [])

    def test_explicit_f32_cascade_still_runs(self):
        result = self.run_cli(
            "sift10m",
            "--vector-storage",
            "f32",
            "--admission",
            "l2-u8",
            "--rerank",
            "f32",
        )
        log = result.stdout + result.stderr
        self.assertIn('"admission": "L2U8"', log)
        self.assertIn('"vector_storage": "f32"', log)
        self.assertRegex(log, r"R@1=1\.0000")

    def test_storage_and_admission_mismatches_fail_before_loading(self):
        for override in [("--vector-storage", "f32"), ("--admission", "l2-u8")]:
            with self.subTest(override=override):
                result = self.run_cli("sift10m", *override, success=False)
                self.assertIn("native-l2-u8", result.stderr)
                self.assertFalse((self.root / "cache").exists())

    def test_incompatible_override_fails_before_loading(self):
        result = self.run_cli("sift100m", "--rerank", "f32", success=False)
        self.assertIn("native u8 requires", result.stderr)
        self.assertFalse((self.root / "cache").exists())


if __name__ == "__main__":
    unittest.main()
