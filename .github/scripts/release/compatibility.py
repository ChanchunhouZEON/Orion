# Copyright (c) Chanchunhou. All rights reserved.
# Licensed under the MIT License.

"""Write a contract with the published wheel, then check it in a candidate venv."""
import argparse
import inspect
import json
from pathlib import Path


def signature(obj):
    """Record call conventions independently of annotation spelling."""
    return [
        [p.name, p.kind.name, None if p.default is p.empty else repr(p.default)]
        for p in inspect.signature(obj).parameters.values()
    ]


def contract(module):
    api = {}
    for name in module.__all__:
        cls = getattr(module, name)
        # PyO3 exceptions do not expose a Python constructor signature.
        if issubclass(cls, BaseException):
            api[name] = {"kind": "exception"}
            continue
        api[name] = {"kind": "constructor", "params": signature(cls)}
        for attr, member in vars(cls).items():
            if attr.startswith("_"):
                continue
            key = f"{name}.{attr}"
            if isinstance(member, property):
                api[key] = {"kind": "property"}
            elif callable(getattr(cls, attr)):
                api[key] = {"kind": type(member).__name__, "params": signature(getattr(cls, attr))}
    return api


def compatible(old, new):
    """Allow optional additions without changing existing positional calls."""
    if new is None or old["kind"] != new["kind"]:
        return False
    before, after = old.get("params", []), new.get("params", [])
    positional = {"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"}
    previous = [p for p in before if p[1] in positional]
    current = [p for p in after if p[1] in positional]
    if previous != current[:len(previous)]:
        return False
    if any(p not in after for p in before):
        return False
    return all(p in before or p[2] is not None or p[1].startswith("VAR_") for p in after)


def check_snapshot(root, write):
    import numpy as np
    from orion_ann import GraphConfig, Index

    for dtype in (np.float32, np.uint8):
        base = (np.arange(96 * 13) % 251).reshape(96, 13).astype(dtype)
        queries = base[:8].copy()
        folder = root / np.dtype(dtype).name
        snapshot = folder / "snapshot"
        if write:
            folder.mkdir()
            index = Index.from_array(base, threads=2, cache_dir=folder / "cache",
                                     graph=GraphConfig(degree=8, build_l=24, max_extra=4))
            index.calibrate(queries, k=3, search_list_size=24)
            index.save(snapshot)
        else:
            # Keep the original object store in place. No rebuild or recalibration.
            index = Index.open(snapshot, base=base, threads=1)
        result = index.search(queries, k=3, search_list_size=24)
        assert np.all(result.counts == 3)
        if write:
            np.save(folder / "ids.npy", result.ids)
        else:
            np.testing.assert_array_equal(np.load(folder / "ids.npy"), result.ids)


if __name__ == "__main__":
    import orion_ann
    from importlib.metadata import version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "check"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(args.mode, version("orion-ann"), orion_ann.__file__)
    current = contract(orion_ann)
    path = args.directory / "api.json"
    write = args.mode == "record"
    if write:
        args.directory.mkdir()
        path.write_text(json.dumps(current, indent=2))
    else:
        for key, old in json.loads(path.read_text()).items():
            if not compatible(old, current.get(key)):
                raise ValueError(f"Incompatible {key}: {old} -> {current.get(key)}")
    check_snapshot(args.directory, write)
