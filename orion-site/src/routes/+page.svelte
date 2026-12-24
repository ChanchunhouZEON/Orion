<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import SocialCard from "$lib/SocialCard.svelte";
  import { base } from "$app/paths";
  import { onMount } from "svelte";
  import { tr } from "../app/locale.svelte";
  import Network from "../lib/Network.svelte";
  import Lessons from "../lib/Lessons.svelte";
  import catalog from "../../public/data/catalog.json";
  import type { PageData } from "./$types";
  let { data }: { data: PageData } = $props();
  let selected = $state(0);
  let panel = $derived(data.panel[selected]);
  let max = $derived(Math.max(...panel.rows.map((r) => r.p.qps)));
  const engines: Record<string, string> = catalog.engines;
  onMount(() => {
    const anchor = location.hash;
    if (["#atlas", "#latency"].includes(anchor))
      location.replace(base + "/benchmarks/" + location.search + anchor);
    if (
      [
        "#graph-search",
        "#admission",
        "#mechanism",
        "#cascade",
        "#evidence",
      ].includes(anchor)
    )
      location.replace(base + "/research/" + location.search + anchor);
  });
</script>

<svelte:head>
  <title>Orion Astraeus · {tr("Adaptive graph search", "自适应图检索")}</title>
</svelte:head>
<SocialCard
  page="home"
  title="Orion Astraeus · Adaptive graph search"
  description="Search vectors in Rust and Python with Orion. Explore adaptive Vamana-style graph search through interactive lessons and measured benchmarks."
  alt="Orion follows a gold path through a vector graph. Search smarter. Explore less. One billion vectors, eight CPU threads."
/>
<section class="space">
  <Network />
  <div class="lead">
    <small>ORION ASTRAEUS &nbsp; / &nbsp; ANNS</small>
    <h1>
      {tr("Search smarter.", "少探索，")}<br /><em
        >{tr("Explore less.", "快一步。")}</em
      >
    </h1>
    <p>
      {tr(
        "Orion is a Vamana-style vector search library for Rust and Python. It adapts how many neighbors to explore as the search converges.",
        "Orion 是面向 Rust 和 Python 的 Vamana 风格向量检索库。随着搜索逐渐收敛，它会调整每一步要探索的邻居。",
      )}
    </p>
    <div>
      <a href={base + "/docs/"}>{tr("Get started", "快速开始")} ↗</a><a
        href={base + "/paper/"}>{tr("Read the paper", "阅读论文")} →</a><a
        href={base + "/learn/"}>{tr("Watch the series", "观看课程")} →</a
      >
    </div>
  </div>
</section>
<section class="book">
  <small>01 / {tr("METHOD", "方法")}</small>
  <h2>
    {tr("When should a search change course?", "搜索应该在什么时候改变策略？")}
  </h2>
  <div class="trio">
    {#each [["admission", tr("Read the signal", "观察准入率"), tr("Track how often a step adds a candidate to the search beam.", "观察最近的搜索步骤中，有多少步让新候选进入了队列。")], ["mechanism", tr("Revisit pruned edges", "重访被剪掉的边"), tr("See when a discarded shortcut can help with local refinement.", "看看建图时舍弃的连接，怎样帮助搜索在局部找到更好的结果。")], ["cascade", tr("Choose the precision", "选择计算精度"), tr("Compare exact scoring with optional quantization at each stage.", "逐阶段比较精确计算和可选的量化组合。")]] as item, i}
      <a href={base + "/research/#" + item[0]}
        ><small>0{i + 1} ───</small>
        <h3>{item[1]} ↗</h3>
        <p>{item[2]}</p></a
      >
    {/each}
  </div>
</section>
<section class="book">
  <small>02 / {tr("BENCHMARKS", "实验")}</small>
  <h2>{tr("Throughput at ≥ 95% recall", "召回率至少 95% 时的吞吐量")}</h2>
  <nav>
    {#each data.panel as p, i}<button
        aria-pressed={i === selected}
        onclick={() => (selected = i)}>{p.label}</button
      >{/each}
  </nav>
  <p>{panel.hardware} · k = 10 · {tr("8 threads", "8 线程")}</p>
  {#each panel.rows as row}
    <div class="meter">
      <span>{engines[row.engine]}</span><i
        style:width={(row.p.qps / max) * 100 + "%"}
      ></i><b>{Math.round(row.p.qps).toLocaleString("en-US")} QPS</b><span
        >{(row.p.recall * 100).toFixed(2)}%</span
      >
    </div>
  {/each}
  <p>
    {tr(
      "Fastest measured median meeting the recall floor. Each row shows its actual recall.",
      "取达到门槛的最高实测 QPS 中位数。每行最右侧为实际召回率。",
    )}
  </p>
  <nav>
    <a href={base + "/benchmarks/"}>{tr("All experiments", "完整实验")} ↗</a><a
      href={base + "/benchmarks/#latency"}
      >{tr("Request latency", "请求延迟")} ↗</a
    >
  </nav>
</section>
<section class="book">
  <small>03 / {tr("LEARN", "课程")}</small>
  <h2>
    {tr("Explore the graph, one hop at a time.", "从一张照片开始理解图检索")}
  </h2>
  <Lessons />
</section>
<section class="book">
  <small>04 / {tr("DEVELOPERS", "开发者")}</small>
  <h2>{tr("Run Orion locally", "在本地运行 Orion")}</h2>
  <div class="twins">
    <code>cargo add orion-ann</code><code>python -m pip install orion-ann</code>
  </div>
  <nav>
    <a href={base + "/docs/"}
      >{tr("Build your first index", "构建第一个索引")} →</a
    >
  </nav>
</section>
