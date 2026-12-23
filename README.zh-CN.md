<h1 align="center"><img src="orion-core/assets/orion-astraeus-heading.svg" alt="" width="72" align="middle" /> 猎户·阿斯特俄斯：面向候选准入的图搜索</h1>

<p align="center"><a href="README.md" lang="en">English</a> · <strong>简体中文</strong> · <a href="README.yue.md" lang="yue">粵語</a></p>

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
  <a href="#使用示例"><img alt="Rust and Python APIs" src="https://img.shields.io/badge/API-Rust_%2B_Python-377EAD?style=flat&amp;labelColor=17263D" /></a>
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

**猎户·阿斯特俄斯（Orion Astraeus，简称 Orion）** 是一种 **Vamana 风格的图算法与内存近似最近邻检索引擎**，提供 Rust 和 Python 接口。其准入感知搜索跟踪候选节点进入搜索队列的过程，在邻域逐渐收敛时调整图遍历，并通过级联距离计算减少在低潜力候选节点上的开销。

只需提供向量：Orion 会使用内置的 ParlayANN 构图，根据距离度量和维度选择搜索方案，并自动选择 CPU 支持的 SIMD 后端。使用有代表性的查询完成校准后，即可通过共享索引执行搜索。使用库接口时，无需数据集预设、预先构建的图、ground truth 或手动设置 SIMD 编译选项。

**面向嵌入式检索：** 支持 f32 和原生 u8 输入、动态维度、并发查询、结构化错误，以及可复用图和 sidecar 缓存对象的校验快照。Sidecar 是索引按需构建的量化等辅助数据。

[本地向量检索快速上手（英文）](docs/quickstart.md) · [性能](#性能) · [使用示例](#使用示例) · [支持范围](#支持范围) · [CLI](#cli) · [基准测试与开发](#基准测试与开发)

## 性能

在 [Orion Astraeus 项目主页](https://orion-ann.com/)了解图搜索与剪枝机制、admission 诊断，并交互比较 QPS–recall 曲线、cascade 组合与消融实验。

这些数据集涵盖图像描述子、学习得到的视觉特征、词向量和段落向量，用于检验低维与高维搜索，以及百万到十亿向量规模下的性能。所有列均使用 **8 线程、k=10、Recall@10 ≥ 0.95**；每个结果取达到目标召回率的最快实测 QPS 中位数，不进行插值。Wiki-Ada-1M 单元格的括号内标出实际 Recall@10；所选测量点的召回率并不相同。

| 引擎 · QPS | SIFT1M | GloVe-25 | GloVe-100 | GIST | Deep10M | MS-MARCO | SIFT1B | Wiki-Ada-1M<br>QPS (Recall@10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Orion** | **349K** | **360K** | **48K** | **52K** | **175K** | **59K** | **34K** | **136K** (0.98433) |
| ParlayANN | 257K | 247K | 37K | 29K | 143K | 38K | 33K | 151K (0.95378) |
| Microsoft Vamana (DiskANN) | 91K | 151K | 12K | 7K | 39K | — | 10K | 40K (0.98470) |
| USearch HNSW | 59K | 102K | — | — | 21K | 8K | 未测试 | 未测试 |
| LanceDB HNSW (native) | 1K | 1K | — | — | — | — | 未测试 | 未测试 |
| HNSW (hnswlib) | 51K | 139K | — | — | 21K | 6K | 未测试 | 未测试 |
| FAISS HNSW+SQ | 54K | — | — | — | 15K | 5K | 未测试 | 18K (0.95508) |
| FAISS IVF-Flat | 9K | 33K | 3K | — | 2K | — | 未测试 | 未测试 |
| Annoy | 1K | 3K | — | — | — | — | 未测试 | 未测试 |

SIFT1B 运行于 Intel Xeon Platinum 8358P（Linux/AVX-512）；其余七个数据集运行于 Apple M4 Max（macOS/NEON）。

「未测试」表示没有保留对应测量结果；「—」表示实测曲线未达到目标召回率，或结果不可比。Microsoft Vamana 指 DiskANN 的内存实现，其 MS-MARCO 结果因距离度量不一致而未纳入比较。FAISS IVF-PQ 在前六个数据集上的 recall 均低于 0.62，故未列入。**粗体用于突出 Orion 的结果。**
[实验方法](docs/benchmarks.md) · [SIFT1B 资源规划](docs/large-datasets.md)。

### 请求延迟

以下为 **Recall@10 ≥ 0.95** 时的请求延迟对比。数值为共同数据集上
**baseline 延迟 / Orion 延迟**的几何平均；大于 1 表示 Orion 延迟更低。
各行覆盖的数据集不同，不能据此对 baseline 排名。

| Baseline | 数据集数 · 1 并发 | P50 / P95 / P99 | 数据集数 · 8 并发 | P50 / P95 / P99 |
|---|---:|---:|---:|---:|
| ParlayANN | 6 | 1.18× / 1.19× / 1.25× | 6 | 1.49× / 1.62× / 1.72× |
| DiskANN / Vamana | 6 | 3.41× / 3.64× / 3.66× | 6 | 3.57× / 3.86× / 3.97× |
| hnswlib | 6 | 5.28× / 5.24× / 5.15× | 7 | 4.65× / 4.00× / 3.75× |
| USearch native (no GIL) | 3 | 5.71× / 5.64× / 5.56× | 3 | 4.05× / 3.46× / 3.29× |

Apple M4 Max · k=10 · 三轮 · 1 或 8 个并发客户端。
[P99 结果](https://orion-ann.com/paper/?lang=zh#sec:tail) · [完整曲线与测量方法](https://orion-ann.com/paper/?lang=zh#app:latency) · [交互式延迟图表](https://orion-ann.com/benchmarks/?lang=zh#latency)

## 使用示例

源码构建需要 **Rust 1.92 和 C++17 编译器**；后者用于内置的图构建器。

### Rust：一个依赖，完成构图与搜索

在应用的 `Cargo.toml` 中添加 [orion-ann](https://crates.io/crates/orion-ann)。

```toml
[dependencies]
orion-ann = "0.1.1"
```

```rust
use orion_ann::{BaseInput, Index, IndexOptions, QueryBatch, SearchOptions};

fn main() -> orion_ann::Result<()> {
    // 将示例数据替换为按行连续存储的向量。
    let base: Vec<f32> = (0..1_024 * 128)
        .map(|i| ((i * 73 + i / 128 * 11) % 251) as f32)
        .collect();
    let queries = &base[..32 * 128];
    let mut index = Index::new(
        BaseInput::from_f32(&base, 128)?,
        IndexOptions::default(),
    )?;

    // 生产环境应使用有代表性的应用查询进行校准，无需 ground truth。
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

文件输入可使用 `BaseInput::from_file("base.fbin")`；原生字节输入可使用 `BaseInput::from_u8(&bytes, dimension)?`。Orion 会在内部处理逐行 padding。Rust 搜索借用查询数据，并通过 `&self` 访问索引，因此可以使用 `Arc<Index>`，通过共享线程池处理并发请求。每个需要使用的 `k` 均需校准一次；缺少对应校准时，搜索返回 `InvalidState`。
[更多 Rust 示例](orion-runtime/README.md) · [配置指南](orion-runtime/src/guide/configuration.md)。

### Python：输入 NumPy 数组，获取邻居 ID

在 Python 3.9+ 虚拟环境中安装 [orion-ann](https://pypi.org/project/orion-ann/)。macOS ARM64 和 Linux x86_64 提供预编译 wheel。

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

需要归一化的嵌入向量可使用 `metric="cosine"`；原始内积可使用 `metric="ip"`。Base 接受 C 连续布局的 `float32` 或 `uint8` 数组，两者均支持平方 L2、内积和余弦。Query 还支持 `int8`、`uint16` 和 `uint32`，与 base 类型独立。Python 接口在释放 GIL 前复制输入；并发搜索共享配置好的 Rust 线程池。

### 读取文件并保存已校准的快照

```python
index = Index.from_file("base.fbin", metric="l2", cache_dir="cache/build")
index.calibrate("queries.fbin", k=10)
result = index.search("queries.fbin", k=10, search_list_size=100)

snapshot = index.save("snapshots/k10")  # 请选择尚不存在的目录。
restored = Index.open(snapshot, base="base.fbin", threads=8)
result = restored.search("queries.fbin", k=10, search_list_size=100)
```

快照是一个小型 manifest：图和 sidecar 保存在共享的、按 SHA-256 寻址的对象库中，打开快照时会恢复校准状态。请同时保留 manifest、外部 base 数据和对象库；快照不内嵌 base 向量。Rust 提供相同的 `Index::save` / `Index::open` 工作流。
[持久化指南](orion-runtime/src/guide/cache.md) · [Python 指南](orion-py/README.md)。

### 导入自定义图（实验性）

通过默认关闭的 `experimental-graph` feature，从内存或 STAG 文件导入 supplier 命名的 `local / remote / extra` 分区。Orion 校验 ID、容量和分区间重复边，保留原始入口及邻居顺序，复用现有搜索引擎。默认构图行为不变；导入后使用普通 `Index` 接口校准、搜索和保存，恢复快照不需要该 feature。

```toml
orion-ann = { version = "0.1.1", features = ["experimental-graph"] }
```

[Import guide](orion-runtime/src/guide/supplier.md) · [Staged format](docs/supplier-staged.md)

## 支持范围

| 能力 | 当前支持 |
|---|---|
| 原生 CI 矩阵 | Linux、macOS × x86-64、ARM64；[验证状态](docs/platforms.md#native-ci-matrix) |
| 接口 | Rust `Index`；Python 3.9+ / NumPy；独立 CLI |
| 距离度量 | f32 和原生 u8 均支持平方 L2、余弦和内积 |
| 维度 | 运行时维度，自动逐行 padding |
| SIMD | 根据 CPU 能力与行布局，自动选择 scalar、NEON/dot-product、AVX2/FMA 或 AVX-512 |
| 构图 | 默认内置 ParlayANN 内存构图；f32 Rust DiskANN 构图；STAG 导入；实验性第三方分区 supplier |
| 输入 | 连续 Rust 切片、NumPy 数组、`fvecs`、`bvecs`、`fbin`、`u8bin`；CLI 查询流 |
| 持久化 | SHA-256 校验的图与 sidecar 对象，以及已校准快照 |
| 错误处理 | Rust、Python、CLI 共享错误码与详情；Python 将可展开的 panic 转换为异常 |
| 安全验证 | Miri、畸形输入测试、随机压力测试、跨接口一致性检查 |
| 大块内存分配 | 尽力启用 Linux 透明大页建议 |
| 浏览器工具 | 通过 `orion-wasm` 回放 WebAssembly 搜索轨迹 |

运行时 SIMD 分派无需应用手动设置指令集编译选项。面向固定部署环境时，仍可显式指定架构参数，详见[平台支持](docs/platforms.md)。若只需不含 C++ 构图器的精简 f32 Rust 构建，可设置 `default-features = false`。[图来源选择](docs/graph-sources.md)说明了缓存、导入的优先级与显式后端选择规则。

使用问题或可复现的缺陷报告，请提交至 [GitHub Issues](https://github.com/ChanchunhouZEON/Orion/issues)。请尽量附上平台、包版本或提交号、距离度量与维度，以及相关的结构化错误信息。

## CLI

安装 CLI 后可直接搜索文件。

```bash
cargo install orion-ann-cli --version 0.1.1 --locked
orion \
  --base /data/base.fbin --query /data/query.fbin --metric l2 \
  --k 10 --search-l 100 --output results.jsonl
```

CLI 会构建或复用图，并使用查询流进行校准。CLI、Rust 和 Python 共用默认配置，ground truth 为可选项。使用 `--snapshot DIR` 恢复校准，使用 `--groundtruth /data/gt.ivecs` 评估召回率，或使用 `--query - --query-format bvecs` 从标准输入读取查询。`--prepare-only` 仅准备工作图缓存，`--preflight` 估算内存需求。详见 [CLI 指南](docs/cli.md)。

## 基准测试与开发

实验程序使用独立的 Cargo workspace，并启用 `benchmark` feature。在仓库根目录执行：

```bash
cargo build --locked --release --target-dir target \
  --manifest-path benchmark/Cargo.toml --bin orion-sweep
./target/release/orion-sweep sift --graph-source parlayann \
  --k 10 --threads 8 --trials 3
```

在 [sweep.yaml](benchmark/configs/sweep.yaml) 中配置数据集路径。Sweep 在单个进程中仅加载一次索引，然后完成各个 L 值及重复轮次。复现实验时，请记录硬件、CPU 绑定、图来源、编译选项和计时设置。
[基准测试脚本](benchmark/scripts/README.md) · [测量方法](docs/benchmarks.md)。

```bash
cargo test --locked -p orion-ann -p orion-ann-cli
cargo test --locked -p orion-ann-vector --release
cargo doc --locked -p orion-ann --no-deps --open
```

[架构](docs/architecture.md) · [优化](docs/optimizations.md) · [测试与 CI](docs/testing.md) · [代码结构](docs/code-structure.md) · [消融实验](docs/ablation-study.md) · [历史图表](docs/historical-benchmarks.md)。

[贡献指南](CONTRIBUTION.md) · [变更记录](CHANGELOG.md)。

## 引用

[阅读技术报告](https://orion-ann.com/paper/?lang=zh) · [下载 BibTeX](https://orion-ann.com/paper/orion.bib)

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

## 许可证

[MIT](LICENSE)。Copyright Chanchunhou；继承自 Microsoft DiskANN 的文件保留其原有 Microsoft 版权声明。
