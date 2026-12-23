<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import Research from "../../Research.svelte";
  import { tr } from "../../app/locale.svelte";
</script>

<svelte:head><title>{tr("Research", "研究")} · Orion</title></svelte:head>
<div class="book">
  <small>ORION / RESEARCH</small>
  <h1>{tr("Inside graph search", "走进图检索")}</h1>
  <p>
    {tr(
      "Follow a candidate from the first graph hop to the final ranking.",
      "跟随一个候选点，看看它怎样从图上的第一跳走到最终排名。",
    )}
  </p>
  <nav>
    <a href="#graph-search">{tr("Graph search", "图搜索")}</a><a
      href="#admission">{tr("Admission rate", "准入率")}</a
    ><a href="#mechanism">{tr("Adaptation", "自适应")}</a><a href="#cascade"
      >{tr("Cascades", "级联")}</a
    ><a href="#evidence">{tr("Measurements", "实测")}</a><a href="#reports"
      >{tr("Technical reports", "技术报告")}</a
    ><a href="#reading">{tr("Reading notes", "论文解读")}</a>
  </nav>
</div>
<Research />
<section class="book" id="reports">
  <small>{tr("TECHNICAL REPORT", "技术报告")} / 2026</small>
  <h2>Orion: Admission-Aware Cascades for Graph-Based Approximate Nearest Neighbor Search</h2>
  <nav>
    <a href={base + "/paper/"}>{tr("Read the full report", "阅读完整报告")} →</a>
    <a href={base + "/paper/#citation"}>{tr("Cite Orion", "引用 Orion")} ↗</a>
  </nav>
</section>
<section class="book">
  <small>{tr("CONTROLLED EXPERIMENT", "对照实验")} / 01</small>
  <h2>
    {tr(
      "What changes after the same search prefix?",
      "从相同的搜索状态出发，能少算多少？",
    )}
  </h2>
  <p>
    {tr(
      "We continued 200 queries per dataset from matched checkpoints with early exit disabled, k = 10 and a beam of 256. Changing neighbor selection reduced total distance evaluations by 17.21% on SIFT and 6.92% on GIST. Recall dropped by 0.05 and 0.35 percentage points respectively. The table above separates savings after the checkpoint from savings over the whole query.",
      "每个数据集选取 200 条查询，从相同的检查点继续搜索。关闭提前退出，设 k = 10、候选队列宽度为 256。调整邻居选择后，SIFT 和 GIST 的全程距离计算量分别减少 17.21% 和 6.92%，召回率分别下降 0.05 和 0.35 个百分点。上方表格区分了检查点之后和全程的节省比例。",
    )}
  </p>
  <a href={base + "/data/mechanism-evidence.json"} download
    >{tr("Download the measurements", "下载实测数据")} ↓</a
  >
</section>
<section class="book" id="reading">
  <small>READING NOTES / 01</small>
  <h2>{tr("Two ways to take a shortcut", "两种不同的捷径")}</h2>
  <div class="twins">
    <article>
      <a href="https://arxiv.org/abs/1603.09320"
        >HNSW · Malkov &amp; Yashunin ↗</a
      >
      <p>
        {tr(
          "Upper layers contain a sample of the nodes. A short walk there can cover a large distance. Descending keeps the location and adds finer choices.",
          "上层只保留部分节点，少数几跳就可以跨过较远的距离。下到更密的一层时，从已经找到的位置开始细找。",
        )}
      </p>
    </article>
    <article>
      <a
        href="https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html"
        >DiskANN · Vamana ↗</a
      >
      <p>
        {tr(
          "Vamana uses one layer. RobustPrune selects a nearby neighbor and tests which other candidates it can cover, leaving room for edges in other directions.",
          "Vamana 只用一层图。RobustPrune 先保留近邻，再判断它能覆盖哪些候选点，给其他方向的边留下位置。",
        )}
      </p>
    </article>
  </div>
</section>
