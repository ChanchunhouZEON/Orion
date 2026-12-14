<!--
Copyright (c) Chanchunhou. All rights reserved.
Licensed under the MIT License.
-->

# <img src="../orion-core/assets/orion-astraeus-heading.svg" alt="" width="72" align="middle" /> Testing and CI

[README](../README.md)

Run checks with the pinned toolchain from the repository root:

```bash
cargo test --locked -p orion-ann-cli
cargo check --locked --manifest-path benchmark/Cargo.toml --bins
cargo test --locked -p orion-ann-vector --release
cargo test --locked -p orion-ann --release --lib
```

The CLI suite includes real small-data import/build/cache-reload tests, input
format and stream checks, optional-GT behavior, native-u8 compatibility, offline
preflight, and budget enforcement. Automatic graph selection tests cover:

- PA cache/export priority over a Rust cache;
- default in-memory ParlayANN construction and explicit Rust construction;
- explicit CLI, environment and YAML source strictness;
- native-u8 construction, input validation and offline estimates;
- malformed exports and incomplete caches without silent fallback;
- default/custom cache roots, source provenance and older manifests.

These tests use temporary fixtures, not the large experimental datasets.
SIMD tests need CPUs supporting the compiled feature set. Compilation is a
separate check from execution.

[The Orion CI workflow](../.github/workflows/ci.yml) compiles all x86 variants,
runs supported variants, and records skipped runtime coverage. It also includes
Apple Silicon and Python/CLI consistency checks. The AVX2 Python job runs
byte-distance regressions in debug mode with integer overflow checks enabled.
Review the job summaries rather than treating a green
compile as evidence that an unsupported instruction path executed.

## README validation snapshot

The numeric badges were refreshed on **2026-11-20** for `2be06e0`.
Rust test counts and line coverage come from the successful
[2026-11-19 coverage run](https://github.com/ChanchunhouZEON/Orion/actions/runs/44492008728)
on macOS/AArch64 with Rust 1.92. Doctests come from the local all-feature
workspace run on the identical source tree (`9ce8413`, before the merge).
These are measured snapshots; the separate GitHub Actions badges show live
`main`-branch status, including checks outside coverage.

| Check | Result | Scope |
|---|---:|---|
| Rust tests | 667 passed, 6 ignored | Workspace, all features, excluding the Python extension |
| Doctests | 64 passed, 1 ignored | Same workspace; counted separately from Rust tests |
| Rust line coverage | 90.48% (33,307 / 36,810 lines) | 301 compiled Rust files; test/example/vendor paths excluded |

The same 90% coverage gate and reporting exclusions remain in effect. Counts do
not add together repeated debug/release, feature-variant or coverage runs.
Separately, local validation checks minimal features, benchmark regressions,
Python/CLI parity, Miri, randomized safety, native/WASM replay, strict Clippy and
documentation, and clean crate/wheel/sdist installation. AVX2, AVX-512 and
AVX-512-popcount cross-checks validate compilation, not x86 runtime behavior;
that still requires the corresponding CI hosts.

Coverage uses `cargo-llvm-cov 0.6.21`. It includes the Rust DiskANN code and
inline unit tests within source files, but not C++, Python, doctest execution or
x86-only paths absent from this ARM build. The native WASM wrapper is included;
actual WebAssembly execution is checked separately by `wasm-replay`.
Coverage measures executed lines, not correctness or memory safety.

Reproduce from the repository root, running the commands sequentially. Some
legacy DiskANN tests share output filenames within a checkout:

```bash
cargo +1.92 test --locked --workspace --exclude orion-ann-python --all-features
cargo +1.92 test --locked --workspace --exclude orion-ann-python --all-features --doc
rustup component add llvm-tools-preview --toolchain 1.92
RUSTFLAGS='' CARGO_ENCODED_RUSTFLAGS='' cargo +1.92 llvm-cov \
  --locked --workspace --exclude orion-ann-python --all-features \
  --summary-only --json --ignore-filename-regex '/(tests|examples|vendor)/' \
  --fail-under-lines 90 --output-path coverage.json
```

[Machine-readable results, per-module coverage and evidence hashes](results/2026-11-20/validation.json).
Refresh the numeric badges and this snapshot together when rerunning the same
scope. Compiler/platform changes or a different feature set can change counts.
Benchmark timing regressions require controlled repeated experiments separately.

The [coverage workflow](../.github/workflows/coverage.yml) repeats this scope on
an AArch64 runner for pushes and pull requests. It requires at least **90%** line
coverage and retains the JSON report with a per-module job summary. The native
OS/CPU matrix also runs DiskANN integration and platform I/O tests. These checks do not
shrink the reporting scope to meet the threshold.

The [earlier coverage expansion](results/2026-11-05/validation.json) added small-data lifecycle and contract tests for:

- DiskANN file/memory builds, insertion, deletion, search, mmap exports and
  graph/candidate cache round trips;
- all scalar quantization codecs, sparse JL, Hadamard, kernel-trick and RaBitQ
  decoding, malformed metadata, truncated readers and sidecar restoration;
- interruption-aware query streams, ground-truth validation and decoding across
  batch boundaries;
- CLI snapshot restoration against Rust search results, persisted calibration
  and non-overwriting result output;
- benchmark baseline parity and diagnostic counters.

These tests caught and fixed little-/big-endian disagreement in deletion files,
out-of-range deletion requests, reused IDs after graph extension, an overlapping
copy in the naive benchmark baseline, overflow in mmap read bounds, and corrupted
UTF-8 paths during preset substitution. SIMD kernels and prefetch scheduling are
unchanged. The baseline copy fix only affects benchmark index preparation.

## Python / shared runtime

```bash
cargo test --locked -p orion-ann -p orion-ann-cli
python3 orion-py/tests/run.py
```

The Python suite uses generated small STAG graphs and NumPy data. It compares
file/array inputs and CLI IDs/calibration for L2, inner product, cosine and native
u8, then checks strict cache reopening, invalid inputs and concurrent mixed-k/beam
searches. The runner builds a local extension and CLI; no wheel is published.

Release preparation additionally checks executable Rust configuration/build/cache/
search examples, CLI/Python error-report consistency and panic-boundary recovery.
The `portable-api` CI job compiles without global AVX flags and exercises automatic
L2 dispatch. [Release validation](../.github/workflows/release-check.yml) checks the ten
public crates and the private `orion-ann-ssd` archive on every push and pull
request. It resolves an external Rust consumer against the extracted archives,
installs the CLI, checks f32/u8 graph construction with the installed wheels
and independently rebuilds the sdist. Package versions come from Cargo metadata
and the Python project manifest.

[API compatibility](../.github/workflows/compatibility.yml) runs on pushes and
pull requests to main. It checks the default Rust API against crates.io and
reports changes to internal libraries without blocking the public API check.
A separate Python environment records the latest stable PyPI wheel's call
signatures and saves calibrated f32 and u8 snapshots. The candidate must accept
the existing calls and return the same IDs after opening both snapshots on the
same machine. This check does not cover cross-architecture migration.

[Public installation](../.github/workflows/registry-check.yml) runs when a
GitHub Release is published or on manual dispatch. The tag selects the Rust version.
PyPI follows the version in `orion-py/pyproject.toml`. To repeat it locally, run
`python3 .github/scripts/release/registry.py v0.1.1` with Python 3.11 or newer.
It installs from crates.io and PyPI in a temporary directory without local
patches. None of these workflows publishes packages.

DiskANN CSR stride/capacity boundary regressions are included in `portable-api`.

## Diagnostics and WASM

`trace_search` regression tests compare f32/u8 adaptive traces with public search
across beam widths. They also exercise uncalibrated diagnostic traces and, with
the `benchmark` feature, compare their IDs with the non-adaptive baseline.
They check real admission scores,
peel/beam events, budget truncation and error contracts. The pure diagnostics
configuration (`--no-default-features`) tests schema validation and replay limits.
The `wasm-replay` CI job builds the browser module and executes it in Node's real
WebAssembly VM against a freshly generated native trace. Windows and browser-side
graph search are not covered by that job.


The root manifest and lockfile describe the production workspace. The
experiments use their own workspace and `benchmark/Cargo.lock`, and depend on
the local Orion crates with the `benchmark` feature. Open the repository root
in the editor to work with production features; open `benchmark/` as a separate
project for the experimental build. To use the usual ParlayANN default as well,
leave rust-analyzer's Cargo default features enabled.
