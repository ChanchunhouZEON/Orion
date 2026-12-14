<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->

# Local vector search with Orion (orion-ann)

Use Orion to retrieve document IDs from embeddings inside a Python or Rust
process. No database server, model download, training labels or ground truth
are required. For local RAG, your application embeds the text, stores the
documents and passes query vectors to Orion. Use the returned IDs to fetch
passages for the prompt.

| Task | Entry point |
| --- | --- |
| Search NumPy embeddings and restore a calibrated index | [Python](#python) · [PyPI 0.1.0](https://pypi.org/project/orion-ann/0.1.0/) |
| Search borrowed query rows in a native application | [Rust](#rust) · [API 0.1.1](https://docs.rs/orion-ann/0.1.1/orion_ann/) |
| Plan memory before loading a file | [CLI](#cli) · [orion-ann-cli](https://crates.io/crates/orion-ann-cli/0.1.1) |
| Resolve missing calibration, bad shapes or snapshot errors | [Troubleshooting](#troubleshooting) |

These examples target the versions above. The package name is `orion-ann`
and the import is `orion_ann`. Install just the interface you need.

## Python

In a fresh virtual environment with CPython 3.9+ on Linux x86-64 or Apple
Silicon macOS, install the wheel and NumPy:

```sh
python -m pip install --only-binary=:all: orion-ann==0.1.0 numpy
```

This self-contained example indexes synthetic embeddings with cosine similarity,
maps row numbers to application IDs, then reopens the index without recalibrating.
The temporary directory is removed on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from orion_ann import Index

rng = np.random.default_rng(42)
base = rng.standard_normal((1024, 64), dtype=np.float32)
warmup = rng.standard_normal((32, 64), dtype=np.float32)
query = base[42:43]  # One query, still two-dimensional.
doc_ids = np.arange(10000, 11024, dtype=np.uint64)

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    index = Index.from_array(base, metric="cosine", external_ids=doc_ids,
                             cache_dir=root / "work", threads=2)
    index.calibrate(warmup, k=10)
    snapshot = index.save(root / "snapshot")
    restored = Index.open(snapshot, base=base, threads=2)
    assert 10 in restored.calibrated_ks

    result = restored.search(query, k=10, search_list_size=100, scores=True)
    count = int(result.counts[0])
    assert 0 < count <= 10
    rows = result.ids[0, :count]
    keys = result.external_ids[0, :count]
    np.testing.assert_array_equal(keys, doc_ids[rows])
    for key, score in zip(keys, result.scores[0, :count]):
        print(int(key), float(score))
```

The output is one document ID and one similarity per valid hit. Row 42 maps
to document 10042. Its similarity to itself is approximately 1 if retrieved.
The assertion checks ID mapping without assuming a particular ANN ranking.

For real documents, replace `base` and `query` with embeddings from the same
model and preprocessing pipeline. Preserve the row order of `doc_ids`.
Use representative queries for `warmup`. Keep the index open across requests.
For restarts, choose a durable directory, retain the base and `work.objects/`,
and store `snapshot.to_json()` in trusted application configuration.
See [Python inputs](../orion-py/README.md) and [snapshot storage](../orion-runtime/src/guide/cache.md).

## Rust

Start in a fresh project directory. The default graph builder needs a C++17
compiler. Use Rust 1.92 or newer.

```sh
cargo new --bin orion-demo
cd orion-demo
cargo add orion-ann@=0.1.1
```

Replace `src/main.rs` with the following code. It uses squared L2, returns
internal row IDs and writes a working cache under the current directory.

```rust
use orion_ann::{BaseInput, Index, IndexOptions, QueryBatch, SearchOptions};

fn main() -> orion_ann::Result<()> {
    let dim = 64;
    let base: Vec<f32> = (0..1_024 * dim)
        .map(|i| ((i * 73 + i / dim * 11) % 1_031) as f32)
        .collect();
    let mut index = Index::new(BaseInput::from_f32(&base, dim)?, IndexOptions::default())?;
    index.calibrate(base[..32 * dim].to_vec(), 10, None)?;

    let query = QueryBatch::from_f32(&base[32 * dim..33 * dim], dim)?;
    let result = index.search(query, &SearchOptions::new(10, 100))?;
    let hits = &result.ids[..result.counts[0] as usize];
    assert!(!hits.is_empty());
    println!("{hits:?}");
    Ok(())
}
```

Run `cargo run`. Expect a nonempty list of up to ten row IDs. The example
uses base rows for a smoke test. Calibrate with real query samples before
measuring performance. See [search options](../orion-runtime/src/guide/search.md)
and the [file-based business ID example](../orion-runtime/examples/business_search.rs).

## CLI

Estimate the memory for one million 128-dimensional byte vectors before
downloading the file. Run in an empty directory.

```sh
cargo install orion-ann-cli --version '=0.1.1' --locked
orion --base base.u8bin --dimension 128 --max-points 1000000 --preflight --preflight-format json
```

Check `base_storage_bytes` (128000000) and `accounted_lower_bound_bytes`
(includes other index components). Neither predicts peak RSS.
See [CLI flags](cli.md) and [placement options](../orion-runtime/src/guide/configuration.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python import fails | Run `python -m pip show orion-ann` with the same interpreter. Import `Index` from `orion_ann`. |
| A NumPy row is rejected | Supply a 2-D, native-endian, C-contiguous array. Use `base[i:i+1]` for one query. Convert float embeddings with `np.ascontiguousarray(x, dtype=np.float32)`. Do not pad rows yourself. |
| Search returns `ORION_INVALID_STATE` for a missing calibration | Prepare that exact `k` before serving. Inspect `index.calibrated_ks` in Python. A working cache hit alone does not restore calibration. |
| Unexpected IDs or scores | Slice each row to its valid count. Internal IDs index the base. External IDs index your application data. Request scores explicitly. |
| Snapshot fails after a move | Keep the original base, manifest and shared object store. Use the documented relocation options if paths changed. |
| A dataset name is rejected | The production CLI takes explicit input paths. Dataset presets belong to the benchmark runner. |

Choose the metric used by your embedding model. Lower squared L2 is better.
Higher inner product or cosine similarity is better. Avoid zero vectors for
cosine. Exact scores describe the returned candidates. Approximate selection
can miss true neighbors and the scores can be out of order.
