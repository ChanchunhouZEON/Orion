<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import { tr } from "../../../app/locale.svelte";
  import type { PageData } from "./$types";
  let { data }: { data: PageData } = $props();
  let first = $derived(data.id === "ep01");
  let title = $derived(
    first
      ? tr("From images to graph search", "从相似图片到图检索")
      : tr("Five open questions in search", "向量检索的五个研究方向"),
  );
</script>

<svelte:head><title>{title} · Orion</title></svelte:head>
<section class="book">
  <a href={base + "/learn/"}>← {tr("All episodes", "全部课程")}</a>
  <h1>{title}</h1>
  <div class="watch">
    {#key data.id}
      <video
        controls
        preload="none"
        playsinline
        poster={base + "/learn/" + data.id + ".jpg"}
        src={base + "/learn/" + data.id + ".mp4"}
        ><track
          kind="captions"
          src={base + "/learn/" + data.id + ".vtt"}
          srclang="zh"
          label="中文"
        /></video
      >
    {/key}
    <article lang="zh-CN">
      <small>{data.id.toUpperCase()} / 中文讲稿</small>
      {#each data.lines as line}<p>{line}</p>{/each}
    </article>
  </div>
  <nav>
    <a href={base + "/learn/#pruning"}>{tr("Try pruning", "动手剪枝")} →</a><a
      href={base + (first ? "/learn/ep02/" : "/research/")}
      >{first
        ? tr("Next episode", "下一集")
        : tr("How Orion works", "了解 Orion 的原理")} →</a
    >
  </nav>
</section>
