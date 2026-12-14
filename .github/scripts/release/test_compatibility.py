# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Regression tests for the public-release checks."""
import tempfile
import unittest
from pathlib import Path

from compatibility import compatible, signature
from registry import release_versions, stable_version
from versions import python_version


def method(fn):
    return {"kind": "function", "params": signature(fn)}


class CompatibilityTests(unittest.TestCase):
    def test_keyword_order_and_optional_additions(self):
        old = method(lambda rows, *, k=10, scores=False: None)
        new = method(lambda rows, *, scores=False, k=10, labels=None: None)
        self.assertTrue(compatible(old, new))

    def test_breaking_calls(self):
        old = method(lambda rows, dim, *, k=10: None)
        for candidate in [
            None,
            {"kind": "property"},
            method(lambda dim, rows, *, k=10: None),
            method(lambda rows, dim, *, k=20: None),
            method(lambda rows, dim, *, limit=10: None),
            method(lambda rows, dim, *, k=10, labels: None),
        ]:
            with self.subTest(candidate=candidate):
                self.assertFalse(compatible(old, candidate))

    def test_rust_tag_does_not_override_python_version(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "orion-py").mkdir()
            (repo / "orion-py/pyproject.toml").write_text('[project]\nversion = "0.1.0"\n')
            self.assertEqual(release_versions(repo, "v0.1.1"), ("0.1.1", "0.1.0"))

    def test_registry_version_is_exact(self):
        for value in ["v1.2.3", "1.2.3"]:
            self.assertEqual(stable_version(value), "1.2.3")
        for value in ["", "main", "1.2", "^1.2.3", "1.2.3 --no-deps", "1.2.3\n"]:
            with self.assertRaises(ValueError):
                stable_version(value)

    def test_version_follows_project_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pyproject.toml").write_text('[project]\nversion = "2.3.4"\n')
            self.assertEqual(python_version(root), "2.3.4")
