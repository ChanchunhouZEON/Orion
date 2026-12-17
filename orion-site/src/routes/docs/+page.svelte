<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { tr } from "../../app/locale.svelte";
  const repo = "https://github.com/ChanchunhouZEON/Orion/blob/main/";
</script>

<svelte:head><title>{tr("Documentation", "文档")} · Orion</title></svelte:head>
<section class="book">
  <small>ORION / DOCS</small>
  <h1>{tr("Search your embeddings locally", "在本地搜索向量")}</h1>
  <p>
    {tr(
      "Build an index, calibrate for each k, then query it in the same process.",
      "先构建索引，按需要的 k 分别校准，再在同一进程里查询。",
    )}
  </p>
  <div class="twins">
    {#each ["Rust", "Python"] as lang, i}
      <article>
        <h3>{lang}</h3>
        <code
          >{i
            ? "python -m pip install orion-ann numpy"
            : "cargo add orion-ann"}</code
        >
        <nav>
          <a href={repo + "docs/quickstart.md#" + lang.toLowerCase()}
            >{tr("Runnable example", "完整示例")} ↗</a
          ><a
            href={i
              ? repo + "orion-py/README.md"
              : "https://docs.rs/orion-ann/latest/orion_ann/"}>API ↗</a
          >
        </nav>
      </article>
    {/each}
  </div>
  <h2>{tr("Working with an index", "使用索引")}</h2>
  <nav>
    {#each [["configuration", tr("Graph and memory configuration", "图来源与内存配置")], ["search", tr("Search contract", "查询约定")], ["cache", tr("Snapshots and cache", "快照与缓存")], ["labels", tr("Label filters", "标签过滤")]] as item}
      <a href={repo + "orion-runtime/src/guide/" + item[0] + ".md"}
        >{item[1]} ↗</a
      >{/each}
    <a href={repo + "docs/cli.md"}>CLI ↗</a>
    <a href="https://github.com/ChanchunhouZEON/Orion-Explorer">Explorer ↗</a>
  </nav>
</section>
