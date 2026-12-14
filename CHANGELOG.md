<!--
Copyright (c) Chanchunhou. All rights reserved.
Licensed under the MIT License.
-->

# <img src="orion-core/assets/orion-astraeus-heading.svg" alt="" width="72" align="middle" /> Changelog

[README](README.md) · [简体中文](README.zh-CN.md) · [Contributing](CONTRIBUTION.md)

## 0.1.1 — Rust

- Fix a concurrent Rust graph build panic when a reverse edge arrives between
  publishing a node and reading it back. Both insertion paths now share the
  same temporary degree limit. Final pruning still enforces the requested degree.
- Raise the minimum fixed dependency versions for the Rust library and CLI.
  The PyPI distribution remains at 0.1.0.

## 0.1.0

### Experimental storage

- Add opt-in, owner-checked file-page reclamation on Linux and macOS. Completed
  private mapped/file output is synchronously written back before invalidation;
  shared views and allocation leases retain their original lifetime. Accepted
  advice is not advertised as a hard RSS guarantee.
- Enable bounded 32 MiB writeback/reclaim checkpoints for the storage experiment's
  base, graph and sidecar loading. Preserve warmup and all timed SIMD/prefetch
  paths. Production cache policy remains unchanged by default.
- Bound graph payload reads to 8 MiB, record preparation memory phases and provide
  isolated load-only validation. Exclude telemetry from query summaries so one
  completed measurement cannot abort later arms with a missing-schema error.

- Keep `StorageGraph` alongside `PhasedGraph` in the model layer, with an internal
  graph-access contract. A separate `SearchDriver` owns suspendable query
  execution; graph models no longer depend on traversal modules.

- Add a lease-aware bounded page cache with coalesced misses, LRU eviction and
  separately accounted cross-page assembly buffers.
- Share graph traversal between resident reads and suspendable SSD graph reads;
  preserve distance sessions, SIMD streams, partition order and prefetch policy.
- Validate page lifetime, cancellation, failed-load recovery and exact search
  parity against the previous resident loop. SSD graph search remains experimental.


### Unified object reads (experimental)

- Add runtime-independent `ReadRequest`, `ReadLease` and `ObjectReader` contracts
  for existing resident and mapped regions, with immediate zero-copy borrowed
  reads, explicit shared ownership, and checked typed views.
- Add the unpublished `orion-ann-ssd` foundation with bounded Tokio-driven
  positioned file reads. Running I/O retains its buffer and in-flight permit
  after caller cancellation; allocation accounting follows the returned backing.
- Preserve existing search SIMD and prefetch paths. Explicit asynchronous reads
  currently cover graph records; base and sidecars still use synchronous mappings.
  Direct I/O, io_uring and object authentication are not part of this foundation.


### Object placement and allocation accounting

- Add per-object resident, mapped and automatic placement overrides across Rust,
  Python and CLI. Mandatory resident objects reserve their share before remaining
  automatic objects are placed by search priority; partial overrides retain the
  policy for unspecified objects.
- Account actual resident and mapped payloads with atomic allocation leases owned
  by their buffers. Shared views retain one charge until the final owner drops;
  failed preparation and replacement release their allocations automatically.
- Share graph-only and search-ready requirements between preflight and preparation.
  Validate already-bound plans before reuse; separate preparation sections for
  base, graph, sidecars, snapshot extras and native norms.
- Remove the fixed 64 MiB mapping allowance. Report mapped payload separately from
  resident bounds; neither those bounds nor auto pin guarantee peak process RSS
  or verify backing-store quotas.
- Split placement and preflight into focused planning, accounting, metadata,
  estimation and reporting modules without changing search SIMD/prefetch loops.

### Index configuration

- Restore explicit YAML decoding through `IndexOptions::from_yaml` and CLI
  `--config`. CLI flags override individual YAML fields and per-object choices;
  both resolution and execution consume the same decoded configuration.
- Keep YAML limited to index construction and resource policy. Queries, `k`,
  search list size, scores and execution controls remain separate request inputs.
  Reject unknown fields, duplicate keys, malformed types and multiple documents.
- Add optional dataset display names across Rust, Python and CLI, preserving
  cache identity and snapshot restoration without reintroducing dataset presets.

### Typed query preparation

- Decouple query coordinates from base storage: borrowed Rust queries and NumPy
  batches accept f32, u8, i8, u16 and u32 for both f32 and native-u8 indexes.
- Share typed transport across search, calibration, filtered search and tracing;
  prepare conversions and normalization per row while retaining original values
  for exact scoring. Compatible rows reuse existing SIMD streams; mixed or wide
  exact queries use wider arithmetic without narrowing to the base type.
- Add borrowed `calibrate_batch` / `calibrate_many_batches` and typed query file
  decoding (`i8bin`, `u16bin`, `u32bin`) for CLI and Python. Existing f32 calibration
  convenience methods and persisted base/index formats remain available.

### Core organization and shared execution

- Group graph construction and experimental suppliers under `build`; replace
  `algorithm` and `compressed_index` directories with responsibility-based
  `build`, `index`, `search` and `model` modules.
- Preserve benchmark analysis under `search::diagnostics::analysis`; keep index
  ownership separate from sidecar storage, query plans and adaptive calibration.
- Share validation, query/session lifetime, batch scheduling, traversal and result
  assembly across quantized f32 and native-u8 identity admission. Preserve SIMD,
  prefetch, exact score conventions, graph partitions and persisted formats.
- Prepare byte transport directly in the final padded query and keep cosine norm
  preparation behind input validation. Add representation/observer/score parity
  and failure-recovery regression tests.


- Make cosine cascade dispatch explicit with `cosine-i8`, `cosine-i16`,
  `pq-cosine`, and `cosine-f32`; distinguish raw-IP arms (`ip-i8`/`ip-i16`)
  and reject metric mismatches. Reuse existing codes, SIMD and prefetch paths.
  Preflight explains normalization, admission arithmetic and result scores.
  Explicit cosine configurations using IP stage names must select cosine names;
  resolved recipe signatures now reflect the distinct semantic arms.

### Added

- Native-u8 inner-product and cosine search, calibration and original-metric
  scores across Rust, Python and CLI, including ParlayANN and supplier graphs.
  Cosine squared norms use u32 through 66,051 dimensions and u64 above it,
  with allocation budgets, mmap lifecycle and verified snapshot persistence.
  Unsigned dot kernels reuse runtime SIMD dispatch and existing prefetch scheduling.

- Default-disabled `experimental-graph` supplier API: named partition provenance,
  validated streaming local/remote/extra imports, and portable STAG v4 read/write.
  The importer preserves entry and neighbor order; legacy v3 has an explicit
  metadata adapter. No search SIMD or prefetch changes.
- Shared Rust/Python/CLI supplier import with allocation planning, mmap support,
  content-addressed graph publication, and ordinary snapshots that reopen without
  the supplier feature. Tests cover structural failures, atomic publication,
  source cleanup, feature-disabled restoration and cross-interface results.

- Versioned label membership with atomic batch publication, optimistic revision
  checks, immutable query views and rollback on validation/conflict failures.
  Rust and Python accept distinct internal-u32 and external-u64 update batches;
  runtime resolves business IDs once and publishes only after complete validation.
- Exact filtered-search baseline across Rust/Python and CLI snapshot reads, with
  explicit candidate budgets, original-metric scores and business-ID resolution.
  Existing ANN SIMD, prefetch and adaptive search behavior is unchanged.
- SHA-256-bound label snapshots and relocatable bundles. New manifests use v2;
  unlabelled v1 snapshots remain readable. Updates become durable only on save.
- Label concurrency, failed publication, corruption, identity and cross-interface
  tests, plus an end-to-end `label_updates` example and lifecycle guide.

- Optional exact candidate scores with explicit squared-L2, inner-product and
  cosine semantics across Rust, Python and CLI; IDs-only remains the default.
- Explicit multi-k calibration and calibration inspection, with missing-k errors
  and atomic publication of newly computed calibration records.
- Unique application u64 ID mappings outside the u32 graph, authenticated mapping
  objects in snapshots, and matching NumPy/JSONL result fields.
- Versioned snapshot manifests, explicit object-store relocation and portable
  verified bundles, optionally including a file-built index's original base.
- Nonblocking writer isolation for working-cache construction/calibration and
  snapshot publication. Prepared whole-index generation switching keeps ongoing
  requests on their original index and validates each replacement's contract.
- Application-contract, corruption, relocation, concurrent generation and
  Rust/Python/CLI consistency tests.
- Core result models live under `model`; calibration, convergence and early-exit
  policies are grouped under `search::adaptive`, and counters under search
  diagnostics. Crate-root type exports and SIMD/prefetch scheduling are retained.
- CLI execution fingerprints base vectors during shared Index loading instead
  of scanning them once in argument resolution and again during decoding.


- Allocation-time `Auto` / `Resident` / `Mapped` placement for base vectors,
  graph adjacency/extras and every sidecar payload, including norms, projections
  and PQ codebooks. File loads, STAG import and ParlayANN slab construction use
  the chosen backing directly, preserving SIMD padding and prefetch schedules.
- Shared `StorageOptions` across Rust, Python and CLI (`--storage-mode`), with
  actual mapped base/graph/sidecar bytes reported separately from owned payloads.
- Immutable reference-counted storage regions and checked typed views, plus
  bounded mapped construction, snapshot placement overrides and mapped-byte
  reporting. Automatic pinning excludes mapped large payloads.
- Lifecycle, padding, budget, concurrent-search and cross-interface tests for
  mapped storage. Rust graph-build scratch now uses private files instead of
  a PID-only filename, preventing concurrent builders from truncating each
  other's mappings.

- ADSampling rotation, admission and distance kernels are available only through
  the opt-in `benchmark` feature; production Rust, CLI and Python configurations
  reject ADS aliases with an explicit unsupported-feature error.

- Resource-aware automatic RAM pinning, enabled by default in Rust, Python and
  CLI. Search preparation detects available memory, cgroup limits and OS lock
  allowances, reserves headroom, and applies one bounded budget to the graph,
  base and required sidecars. OS lock denial falls back to pageable memory.
- Index-owned lock guards across searches, with release before recalibration,
  PQ code-storage replacement and index destruction. Calibrated snapshot open
  reapplies the policy; `auto_pin=false` / `--no-auto-pin` disables automatic locks.
- Benchmark-only trusted cache loading and `--cache-file` selection for current
  content-addressed records and compatible V5/V6 standalone graph caches.
  Graph/sidecar SHA-256 verification is skipped for these experiment paths;
  shape, size and edge checks remain. Explicit selection also avoids scanning
  the base for its cache identity. Production verification remains mandatory,
  including when Cargo feature unification enables `benchmark`.
- Regression coverage for resource budgets, lock denial and ownership lifetimes,
  cache-format compatibility, trusted/verified loader isolation, cross-interface
  configuration errors, and stable cache/snapshot identities during refactoring.

- Production prefetch defaults now match the validated benchmark schedule:
  32-cache-line near windows and bursts, with an 8-line group trigger.
  Rust, Python and CLI consumers use it without benchmark environment overrides.

- Independent slice-based PQ training, encoding and L2/IP ADC admission using
  `DistanceStream`; no ndarray dependency in Orion core and no DiskANN PQ reuse.
- Default best-effort PQ codebook pinning, optional private-file code paging,
  explicit code pinning and authenticated PQ sidecar/snapshot round trips.
- Requirements-driven, scoped RAM pinning with per-dataset selection, a bounded
  best-effort default, required/off modes and shared page-lock lifetimes.
- Cascade precision validation rejects quantized reranking after exact/native-u8
  admission and prevents binary sketches from acting as final rerankers.
- Native API CI matrix entries for Linux ARM64 and macOS x86-64 alongside the
  existing Linux x86-64 and macOS ARM64 checks; OS and CPU badges are separate.
- A shared Rust `Index` API for file and in-memory inputs, graph construction,
  calibration, batch search and persistence, with Python/NumPy and CLI adapters.
- Dynamic vector dimensions with row padding, f32 cascades, native-u8 L2 search
  and automatic runtime SIMD selection on supported AArch64 and x86 CPUs.
- Default in-memory ParlayANN construction through an FFI bridge, including
  construction into Orion graph storage and staged graph import.
- Read-only Rust `QueryBatch` inputs, `SearchOptions` and concurrent searches
  through a shared index. Python retains an input copy before releasing the GIL.
- SHA-256-verified persistence with immutable graph/sidecar objects shared by
  working caches and calibrated snapshot manifests.
- Structured errors shared by Rust, Python and CLI, plus diagnostics and
  WebAssembly search-trace replay.
- Regression tests for DiskANN index lifecycles, sidecar codecs and restoration,
  malformed inputs, query streams, snapshot consistency and platform I/O.
- An AArch64 coverage workflow with a 90% line-coverage floor. Existing safety
  and package validation include Miri, randomized stress, SIMD checks,
  cross-interface comparisons, and clean crate/wheel/sdist installation tests.
- A Chinese README, contributor guidance and this change record.

### Changed

- Centralized sidecar preparation and automatic pinning in the shared search
  preparation phase, independent of the `cli` feature. Calibration and snapshot
  restoration invoke it automatically; ordinary searches reuse the retained
  guards. Residency checks use the live graph without reopening source files.
- Split runtime configuration by data, graph, cascade, execution and resource
  properties, sharing validation and parsing across adapters. Service defaults,
  cache identity calculation and snapshot execution signatures remain stable.
- Moved CLI parsing and precedence into `orion-cli`; moved dataset presets,
  legacy benchmark environment handling and `sweep.yaml` into the independent
  benchmark workspace. Public Rust/Python/CLI services use explicit inputs and
  shared service defaults, without dataset shortcuts or YAML dependencies.
- Renamed source directories `platform` and `vector` to `orion-platform` and
  `orion-vector`; package/import names remain unchanged. Updated workspace,
  dependency, CI, packaging and documentation paths.
- Updated benchmark Orion runners to use the shared bounded auto-pin policy;
  removed separate graph/query `mlock` calls and unbounded pin budgets.
- Extended CI/package audits to enforce the production/benchmark boundary and
  exercise benchmark cache compatibility without weakening production checks.

- Quantized datasets are grouped by representation family; exact sessions share
  that organization. Product quantization is available without a separate
  Cargo feature; training and buffer allocation remain on demand.
- Public search uses adaptive traversal and requires calibration for the
  requested `k`; missing calibration reports `InvalidState`.
- Shared configuration and persistence orchestration live in the runtime facade;
  algorithm, platform and language-adapter responsibilities remain separate.
- Research counters and ablation controls require the `benchmark` feature.
  The experiment harness has its own Cargo workspace.
- Large dataset reads and persistent writes use block I/O. Linux large
  allocations request transparent huge pages on a best-effort basis.
- README examples, support information, performance comparisons and centered
  badges now share a bilingual presentation with linked validation evidence.

### Fixed

- A DiskANN PQ regression test now isolates its generated output in a temporary
  directory, preventing ordinary and coverage test processes from overwriting
  the same `validation.bin` file.

- DiskANN deletion-file endianness and deletion bounds, including rejecting an
  invalid deletion batch before mutation.
- Reused vertex IDs when extending an in-memory DiskANN graph.
- An overlapping slab copy during benchmark-baseline construction.
- Overflowing mmap read ranges and corruption of non-ASCII preset paths.
- Process-global environment mutation in a concurrently executed preset test.

### Removed

- Unused core sector-page storage prototype and public utility helpers. PQ
  training keeps its squared-L2 kernel inside the PQ module with the existing
  reduction order; the core `utils` directory is removed.

- Unused JL Hamming cache and experimental async beam search, including their
  exports, dedicated tests and unused core async dependencies.

- The runtime `driver` module, production dataset shortcuts and bundled sweep
  YAML. Experiment-specific parsing now lives only in the benchmark workspace.
- Legacy flat-cache loading from production services. Compatible historical
  caches remain usable through the explicit trusted benchmark path; production
  caches and snapshots retain authenticated content-addressed objects.

- The unused `CacheLineDistanceBuffer` module, public export and dedicated
  tests. Its legacy chunk-size and alignment assumptions caused an AVX-512
  test crash; production search did not use this buffer. Current SIMD kernels
  and prefetch scheduling remain in place.

### Validation

The 2026-11-08 local Rust 1.92/macOS ARM64 validation passed the workspace,
standalone service, benchmark, warning-free documentation and randomized safety
checks (519 Rust tests and 46 doctests passed; 5 explicitly ignored). Python
debug and optimized profiles each passed 20 interface tests.
Actual WASM replay, Miri and AVX2/AVX-512 cross-compilation checks passed.
All 10 packaged crates passed an external-consumer and CLI-install check; the
macOS ARM64 wheel and independently rebuilt sdist passed fresh-environment
installation checks. Artifact SHA-256 records were retained; nothing was published.
Line coverage is **90.17%** (26,428 / 29,308), above the unchanged 90% CI floor.
Linux and macOS Intel native execution remain checks for their respective CI
hosts; cross-compilation is not evidence of runtime execution on those systems.

The 2026-11-08 paired seven-dataset check reused existing graphs and compared
8-thread, k=10 sweeps at identical beam widths. All 254 matched points preserved
recall, node visits and distance counts. Equal-dataset geometric-mean QPS changed
by +0.79%; each version ran one measured trial per point, so this is a regression
smoke check rather than a significance claim. The following trusted-loader check
also reproduced SIFT search counts with both current and V5 caches. SIMD kernels
and prefetch scheduling were unchanged in this round. Paper results and figures
were not updated.

The 2026-11-05 local Rust 1.92/AArch64 snapshot reports **504 passing Rust tests**,
**42 passing doctests**, and **90.20% line coverage** (24,931 / 27,640 lines).
Four ordinary tests and one doctest are explicitly ignored. These are dated
measurements, not a claim of runtime coverage on every supported architecture.
See [the validation scope and evidence](docs/testing.md#readme-validation-snapshot).
