<h1 align="center"><img src="orion-core/assets/orion-astraeus-heading.svg" alt="" width="72" align="middle" /> Orion Astraeus: Admission-Aware Graph Search</h1>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md" lang="zh-CN">简体中文</a> · <a href="README.yue.md" lang="yue">粵語</a></p>

<p align="center">
  <a href="https://crates.io/crates/orion-ann"><img alt="crates.io" src="https://img.shields.io/crates/v/orion-ann?label=crates.io&amp;color=377EAD&amp;labelColor=17263D" /></a>
  <a href="https://pypi.org/project/orion-ann/"><img alt="PyPI" src="https://img.shields.io/pypi/v/orion-ann?color=377EAD&amp;labelColor=17263D" /></a>
  <a href="https://docs.rs/orion-ann/"><img alt="docs.rs" src="https://img.shields.io/docsrs/orion-ann?label=docs.rs&amp;color=377EAD&amp;labelColor=17263D" /></a>
</p>

<p align="center">
  <a href=".github/workflows/ci.yml"><img alt="Safety tests: Miri and adversarial inputs" src="https://img.shields.io/badge/safety-Miri_%2B_adversarial_tests-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="orion-runtime/src/guide/cache.md"><img alt="Verified persistence: SHA-256" src="https://img.shields.io/badge/integrity-SHA--256-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="docs/platforms.md#native-ci-matrix"><img alt="OS targets: Linux and macOS" src="https://img.shields.io/badge/OS-Linux_%7C_macOS-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="docs/platforms.md#native-ci-matrix"><img alt="CPU targets: x86-64 and ARM64" src="https://img.shields.io/badge/CPU-x86__64_%7C_ARM64-377EAD?style=flat&amp;labelColor=17263D" /></a>
</p>

<p align="center">
  <a href="#examples"><img alt="Rust and Python APIs" src="https://img.shields.io/badge/API-Rust_%2B_Python-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="docs/platforms.md"><img alt="Automatic runtime SIMD dispatch" src="https://img.shields.io/badge/SIMD-auto_dispatch-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="rust-toolchain.toml"><img alt="Rust 1.92" src="https://img.shields.io/badge/Rust-1.92-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-377EAD?style=flat&amp;labelColor=17263D" /></a>
</p>

<p align="center">
  <a href="docs/testing.md#readme-validation-snapshot"><img alt="Rust tests: 667 passed" src="https://img.shields.io/badge/Rust_tests-667_passed-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="docs/testing.md#readme-validation-snapshot"><img alt="Doctests: 64 passed" src="https://img.shields.io/badge/doctests-64_passed-377EAD?style=flat&amp;labelColor=17263D" /></a>
  <a href="docs/testing.md#readme-validation-snapshot"><img alt="Rust line coverage: 90.48%" src="https://img.shields.io/badge/Rust_line_coverage-90.48%25-A77A2E?style=flat&amp;labelColor=17263D" /></a>
</p>

<p align="center">
  <a href="https://orion-ann.com/"><img alt="Homepage: Orion Astraeus" src="https://img.shields.io/badge/homepage-Orion_Astraeus-377EAD?style=flat&amp;labelColor=17263D" /></a>
</p>

<p align="center">
  <a href="https://github.com/ChanchunhouZEON/Orion/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ChanchunhouZEON/Orion/actions/workflows/ci.yml/badge.svg?branch=main" /></a>
  <a href="https://github.com/ChanchunhouZEON/Orion/actions/workflows/coverage.yml"><img alt="Coverage check" src="https://github.com/ChanchunhouZEON/Orion/actions/workflows/coverage.yml/badge.svg?branch=main" /></a>
  <a href="https://github.com/ChanchunhouZEON/Orion/actions/workflows/release-check.yml"><img alt="Release validation" src="https://github.com/ChanchunhouZEON/Orion/actions/workflows/release-check.yml/badge.svg?branch=main" /></a>
</p>

Orion Astraeus (**Orion**) is a **Vamana-style graph algorithm and in-memory
approximate nearest neighbor engine**, with Rust and Python APIs. Its
admission-aware search tracks which candidates enter the search queue, adapts
graph traversal as the neighborhood converges, and uses a distance cascade to
spend less work on unpromising candidates.

Give Orion your vectors: it builds a graph with bundled ParlayANN, selects a
search recipe from the metric and dimension, and dispatches to the SIMD backend
your CPU supports. Calibrate with representative queries, then search through a
shared index. No dataset preset, prebuilt graph, ground truth or manual SIMD
flags are needed for the library APIs.

**Built for embedded search:** f32 and native-u8 inputs, dynamic dimensions,
concurrent queries, structured errors, and verified snapshots that reuse cached
graph and sidecar objects.

[Local vector search quickstart](docs/quickstart.md) · [Performance](#performance) · [Examples](#examples) ·
[Support](#support) · [CLI](#cli) · [Benchmarks and development](#benchmarks-and-development)

## Performance

Explore the search method, admission diagnostics, QPS–recall curves, and cascade comparisons on the [Orion Astraeus homepage](https://orion-ann.com/).

These datasets span image descriptors, learned visual features, word embeddings
and passage embeddings, covering low- and high-dimensional search as well as
million- to billion-vector scale. All columns use **8 threads, k=10, and
Recall@10 ≥ 0.95**; we select the fastest measured median QPS meeting the
target, without interpolation. The Wiki-Ada-1M cells also show the actual
Recall@10 in parentheses; the selected points do not have identical recall.

| Engine · QPS | SIFT1M | GloVe-25 | GloVe-100 | GIST | Deep10M | MS-MARCO | SIFT1B | Wiki-Ada-1M<br>QPS (Recall@10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Orion** | **349K** | **360K** | **48K** | **52K** | **175K** | **59K** | **34K** | **136K** (0.98433) |
| ParlayANN | 257K | 247K | 37K | 29K | 143K | 38K | 33K | 151K (0.95378) |
| Microsoft Vamana (DiskANN) | 91K | 151K | 12K | 7K | 39K | — | 10K | 40K (0.98470) |
| USearch HNSW | 59K | 102K | — | — | 21K | 8K | Not tested | Not tested |
| LanceDB HNSW (native) | 1K | 1K | — | — | — | — | Not tested | Not tested |
| HNSW (hnswlib) | 51K | 139K | — | — | 21K | 6K | Not tested | Not tested |
| FAISS HNSW+SQ | 54K | — | — | — | 15K | 5K | Not tested | 18K (0.95508) |
| FAISS IVF-Flat | 9K | 33K | 3K | — | 2K | — | Not tested | Not tested |
| Annoy | 1K | 3K | — | — | — | — | Not tested | Not tested |

SIFT1B runs on an Intel Xeon Platinum 8358P (Linux/AVX-512); the other seven
datasets run on Apple M4 Max (macOS/NEON).

`Not tested` marks combinations without retained measurements. `—` marks
measured curves below the target or a non-comparable result. Microsoft Vamana
is the DiskANN in-memory implementation; its MS-MARCO result is excluded for
metric mismatch. FAISS IVF-PQ stays below 0.62 recall on the six-dataset panel
and is omitted. **Bold highlights Orion.** [Experiment protocols](docs/benchmarks.md) · [SIFT1B resource planning](docs/large-datasets.md).

### Request latency

At **Recall@10 ≥ 0.95**, Orion's request latency relative to these baselines is
summarized below. Values are geometric means of **baseline / Orion latency**;
above 1 means lower latency for Orion. Dataset counts differ, so the rows are
not a ranking across baselines.

| Baseline | Datasets · 1 client | P50 / P95 / P99 | Datasets · 8 clients | P50 / P95 / P99 |
|---|---:|---:|---:|---:|
| ParlayANN | 6 | 1.18× / 1.19× / 1.25× | 6 | 1.49× / 1.62× / 1.72× |
| DiskANN / Vamana | 6 | 3.41× / 3.64× / 3.66× | 6 | 3.57× / 3.86× / 3.97× |
| hnswlib | 6 | 5.28× / 5.24× / 5.15× | 7 | 4.65× / 4.00× / 3.75× |
| USearch native (no GIL) | 3 | 5.71× / 5.64× / 5.56× | 3 | 4.05× / 3.46× / 3.29× |

Apple M4 Max · k=10 · three rounds · 1 or 8 concurrent clients.
[P99 results](https://orion-ann.com/paper/#sec:tail) · [Full curves and methodology](https://orion-ann.com/paper/#app:latency) · [Interactive latency charts](https://orion-ann.com/benchmarks/#latency)

## Examples

Source builds require **Rust 1.92 and a C++17 compiler** for the bundled graph
builder.

### Rust: one dependency, build and search

Add [orion-ann](https://crates.io/crates/orion-ann) to your application’s `Cargo.toml`.

```toml
[dependencies]
orion-ann = "0.1.1"
```

```rust
use orion_ann::{BaseInput, Index, IndexOptions, QueryBatch, SearchOptions};

fn main() -> orion_ann::Result<()> {
    // Replace this small example with your row-major embeddings.
    let base: Vec<f32> = (0..1_024 * 128)
        .map(|i| ((i * 73 + i / 128 * 11) % 251) as f32)
        .collect();
    let queries = &base[..32 * 128];
    let mut index = Index::new(
        BaseInput::from_f32(&base, 128)?,
        IndexOptions::default(),
    )?;

    // Use representative application queries in production; no ground truth needed.
    index.calibrate(queries.to_vec(), 10, None)?;
    let result = index.search(
        QueryBatch::from_f32(queries, 128)?,
        &SearchOptions::new(10, 100),
    )?;
    for neighbors in result.rows() {
        println!("{neighbors:?}");
    }
    Ok(())
}
```

Use `BaseInput::from_file("base.fbin")` for file input, or
`BaseInput::from_u8(&bytes, dimension)?` for native bytes. Orion handles row
padding internally. Search borrows Rust queries and takes `&self`, so an
`Arc<Index>` can serve concurrent requests through its shared worker pool.
Calibrate once per requested `k`; missing calibration returns `InvalidState`.
[More Rust examples](orion-runtime/README.md) · [Configuration guide](orion-runtime/src/guide/configuration.md).

### Python: NumPy in, neighbor IDs out

Install [orion-ann](https://pypi.org/project/orion-ann/) in a Python 3.9+ virtual environment. Prebuilt wheels cover macOS ARM64 and Linux x86_64.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install orion-ann==0.1.0
```

```python
import numpy as np
from orion_ann import Index

rng = np.random.default_rng(42)
base = rng.random((1_024, 128), dtype=np.float32)
queries = rng.random((32, 128), dtype=np.float32)

index = Index.from_array(base, metric="l2", threads=8)
index.calibrate(queries, k=10)
result = index.search(queries, k=10, search_list_size=100)
print(result.ids[0, :result.counts[0]])
```

Use `metric="cosine"` for embeddings that need normalization, or `metric="ip"`
for raw inner product. Base arrays accept C-contiguous `float32` or `uint8`;
both support squared L2, inner product and cosine. Queries additionally accept
`int8`, `uint16` and `uint32`, independently of base dtype. Python copies inputs
before releasing the GIL, and
concurrent searches share the configured Rust worker pool.

### Load files and keep a calibrated snapshot

```python
index = Index.from_file("base.fbin", metric="l2", cache_dir="cache/build")
index.calibrate("queries.fbin", k=10)
result = index.search("queries.fbin", k=10, search_list_size=100)

snapshot = index.save("snapshots/k10")  # Choose a new directory.
restored = Index.open(snapshot, base="base.fbin", threads=8)
result = restored.search("queries.fbin", k=10, search_list_size=100)
```

A snapshot is a small manifest: the graph and sidecars stay in a shared,
SHA-256-addressed object store. Calibration is restored on open. Keep the
external base and object store with the manifest; base vectors are not embedded
in the snapshot. Rust offers the same `Index::save` / `Index::open` workflow.
[Persistence guide](orion-runtime/src/guide/cache.md) · [Python guide](orion-py/README.md).

### Bring your own graph — experimental

Import your supplier’s named, ordered `local / remote / extra` partitions from memory or a portable STAG file. Orion validates IDs, capacities and partition disjointness, preserves the supplied entry, and uses its existing search engine. Enable `experimental-graph`; the default builder is unchanged. Calibrate, search and save through the ordinary `Index` API. Snapshots reopen without the supplier feature.

```toml
orion-ann = { version = "0.1.1", features = ["experimental-graph"] }
```

[Import guide](orion-runtime/src/guide/supplier.md) · [Staged format](docs/supplier-staged.md)

## Support

| Capability | Available today |
|---|---|
| Native CI matrix | Linux and macOS × x86-64 and ARM64; [validation status](docs/platforms.md#native-ci-matrix) |
| APIs | Rust `Index`; Python 3.9+ / NumPy; standalone CLI |
| Metrics | Squared L2, cosine and inner product for both f32 and native u8 |
| Dimensions | Runtime dimensions with automatic row padding |
| SIMD | Automatic scalar, NEON/dot-product, AVX2/FMA and AVX-512 selection, subject to CPU support and row layout |
| Graph construction | Bundled in-memory ParlayANN by default; f32 Rust DiskANN builder; STAG import; opt-in third-party partition suppliers |
| Inputs | Packed Rust slices, NumPy arrays, `fvecs`, `bvecs`, `fbin`, `u8bin`; CLI query streams |
| Persistence | SHA-256-verified graph/sidecar objects and calibrated snapshots |
| Error handling | Shared error codes and details across Rust, Python and CLI; Python converts unwinding panics into exceptions |
| Safety validation | Miri, malformed-input tests, randomized stress and cross-interface consistency checks |
| Large allocations | Best-effort Linux transparent huge-page advice |
| Browser tooling | WebAssembly trace replay through `orion-wasm` |

No application ISA flags are needed for runtime SIMD dispatch. Explicit
architecture flags remain available for a fixed deployment target; see
[Platforms](docs/platforms.md). For a lean f32 Rust build without the C++ builder,
use `default-features = false`. [Graph selection](docs/graph-sources.md) explains
cache/import precedence and explicit backend selection.

For usage questions or reproducible bug reports, use
[GitHub Issues](https://github.com/ChanchunhouZEON/Orion/issues).
Include the platform, package revision, metric/dimension and structured error
report when relevant.

## CLI

Install the CLI to search files directly.

```bash
cargo install orion-ann-cli --version 0.1.1 --locked
orion \
  --base /data/base.fbin --query /data/query.fbin --metric l2 \
  --k 10 --search-l 100 --output results.jsonl
```

The CLI builds or reuses a graph and calibrates from the query stream.
CLI, Rust and Python share the same defaults; ground truth is optional. Add `--snapshot DIR` to restore
calibration, `--groundtruth /data/gt.ivecs` to evaluate recall, or
`--query - --query-format bvecs` to read stdin. `--prepare-only` builds the working
graph cache; `--preflight` estimates memory. [CLI guide](docs/cli.md).

## Benchmarks and development

The experiment harness has its own Cargo workspace and opts into the
`benchmark` feature. From the repository root:

```bash
cargo build --locked --release --target-dir target \
  --manifest-path benchmark/Cargo.toml --bin orion-sweep
./target/release/orion-sweep sift --graph-source parlayann \
  --k 10 --threads 8 --trials 3
```

Configure dataset paths in [sweep.yaml](benchmark/configs/sweep.yaml).
The sweep loads once and runs its L schedule and trials in one process.
Record hardware, CPU placement, graph source, build flags and timing settings
when reproducing a comparison. [Benchmark scripts](benchmark/scripts/README.md) ·
[Measurement protocols](docs/benchmarks.md).

```bash
cargo test --locked -p orion-ann -p orion-ann-cli
cargo test --locked -p orion-ann-vector --release
cargo doc --locked -p orion-ann --no-deps --open
```

[Architecture](docs/architecture.md) · [Optimizations](docs/optimizations.md) ·
[Testing and CI](docs/testing.md) · [Code structure](docs/code-structure.md) ·
[Ablation studies](docs/ablation-study.md) · [Historical figures](docs/historical-benchmarks.md).

[Contributing](CONTRIBUTION.md) · [Changelog](CHANGELOG.md).

## Citation

[Read the technical report](https://orion-ann.com/paper/) · [Download BibTeX](https://orion-ann.com/paper/orion.bib)

```bibtex
@techreport{chen2026orion,
  title = {{Orion}: Admission-Aware Cascades for Graph-Based Approximate Nearest Neighbor Search},
  author = {Chen, Junhao},
  institution = {Orion Project},
  type = {Technical Report},
  year = {2026},
  url = {https://orion-ann.com/paper/}
}
```

## License

[MIT](LICENSE). Copyright Chanchunhou; inherited Microsoft DiskANN files retain
their original Microsoft copyright notices.
