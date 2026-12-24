<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import SocialCard from "$lib/SocialCard.svelte";
  import { base } from "$app/paths";
  import { onMount, tick } from "svelte";
  import { tr } from "../../app/locale.svelte";
  import report from "../../content/report.html?raw";
  import type { PageData } from "./$types";
  let { data }: { data: PageData } = $props();
  const bib = $derived(data.bib);
  import "./paper.css";

  const title =
    "Orion: Admission-Aware Cascades for Graph-Based Approximate Nearest Neighbor Search";
  const url = "https://orion-ann.com/paper/";
  const contents = Array.from(
    report.matchAll(/<section id="([^"]+)"><h2>(.*?)<\/h2>(.*?)<\/section>/gs),
    ([, id, text, body]) => ({
      id,
      text,
      children: Array.from(
        body.matchAll(/<h3 id="([^"]+)">(.*?)<\/h3>/gs),
        ([, id, title]) => ({ id, text: title.replace(/<[^>]*>/g, "") }),
      ),
    }),
  );
  const html = report
    .replaceAll("FIGROOT/", base + "/paper/figures/")
    .replaceAll(
      "https://orion-ann.com/benchmarks/#latency",
      base + "/benchmarks/#latency",
    )
    .replace(
      /(<section id="([^"]+)"><h2>|<h3 id="([^"]+)">)(.*?)(<\/h[23]>)/gs,
      (_, opening, section, sub, name, close) =>
        opening +
        name +
        ' <a class="permalink" aria-label="Link to this heading" href="#' +
        (section || sub) +
        '">#</a>' +
        close,
    );
  let active = $state("abstract");
  let chapter = $state("abstract");
  let sidebar: HTMLElement;
  let mobileMenu: HTMLDetailsElement;
  let copied = $state<"idle" | "done" | "failed">("idle");

  async function copyCitation() {
    try {
      await navigator.clipboard.writeText(bib.trim());
      copied = "done";
    } catch {
      copied = "failed";
    }
  }

  onMount(() => {
    const headings = Array.from(
      document.querySelectorAll<HTMLElement>(
        ".paper-body > section, .paper-body h3, #citation",
      ),
    );
    let frame = 0;
    function update() {
      frame = 0;
      // Images and math can reflow while reading. Look up live positions.
      let lo = 0,
        hi = headings.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (headings[mid].getBoundingClientRect().top <= 100) lo = mid + 1;
        else hi = mid;
      }
      const current = headings[Math.max(0, lo - 1)];
      active = current.id;
      chapter = current.closest("section")?.id ?? active;
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    const resize = new ResizeObserver(schedule);
    resize.observe(document.querySelector(".paper-body")!);
    window.addEventListener("scroll", schedule);
    update();
    return () => {
      resize.disconnect();
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
    };
  });
  $effect(() => {
    const id = active;
    tick().then(() => {
      const link = sidebar?.querySelector<HTMLElement>('a[href="#' + id + '"]');
      if (!link || !sidebar.clientHeight) return;
      const top = link.offsetTop;
      if (
        top < sidebar.scrollTop ||
        top + link.offsetHeight > sidebar.scrollTop + sidebar.clientHeight
      )
        sidebar.scrollTop = top - sidebar.clientHeight / 3;
    });
  });
</script>

<svelte:head>
  <title>{title}</title>
  <meta name="citation_title" content={title} />
  <meta name="citation_author" content="Chen, Junhao" />
  <meta name="citation_publication_date" content="2026" />
  <meta name="citation_technical_report_institution" content="Orion Project" />
  <meta name="citation_abstract_html_url" content={url} />
</svelte:head>
<SocialCard
  page="paper"
  {title}
  description="Junhao Chen's technical report on admission-aware graph search. Read the algorithm, proofs, benchmarks and appendices."
  alt="Orion technical report by Junhao Chen with the first page of the paper and its abstract."
/>

{#snippet index()}
  <nav aria-label={tr("Report contents", "报告目录")}>
    {#each contents as item}
      {#if item.id === "app:zones"}<small>{tr("Appendices", "附录")}</small
        >{/if}
      <a
        href={"#" + item.id}
        aria-current={active === item.id ? "location" : undefined}
        onclick={() => {
          if (mobileMenu) mobileMenu.open = false;
        }}
      >
        {item.text}
      </a>
      {#if chapter === item.id}
        {#each item.children as sub}
          <a
            class="subheading"
            href={"#" + sub.id}
            aria-current={active === sub.id ? "location" : undefined}
            onclick={() => (mobileMenu.open = false)}>{sub.text}</a
          >
        {/each}
      {/if}
    {/each}
    <a
      aria-current={active === "citation" ? "location" : undefined}
      href="#citation"
      onclick={() => {
        if (mobileMenu) mobileMenu.open = false;
      }}>{tr("Citation", "引用")}</a
    >
  </nav>
{/snippet}

<div class="paper-reader" id="report">
  <a class="paper-back" href={base + "/research/"}
    >← {tr("Back to research", "返回研究")}</a
  >
  <div class="paper-layout">
    <header class="paper-heading">
      <h1 lang="en">{title}</h1>
      <div class="byline">
        <strong>Junhao Chen</strong> · {tr(
          "Sun Yat-sen University, China",
          "中山大学，中国",
        )}
        · {tr("Technical report", "技术报告")} · 2026
      </div>
    </header>
    <details class="paper-mobile" bind:this={mobileMenu}>
      <summary>{tr("On this page", "本页目录")}</summary>
      {@render index()}
    </details>
    <aside bind:this={sidebar}>
      <strong>{tr("On this page", "本页目录")}</strong>{@render index()}
    </aside>
    <div class="paper-column">
      <p class="paper-lead">
        {tr(
          "Can an edge pruned during graph construction still speed up a search? Orion tracks how often new candidates enter the beam, then uses that signal to revisit discarded neighbors and decide when to stop. A cascade of distance estimates reduces the cost of scoring candidates.",
          "建图时剪掉的边，能否让搜索更快？Orion 观察新候选进入搜索队列的频率，借此判断何时重新探索被剪掉的近邻、何时结束搜索。多级距离估计进一步降低了候选评分的计算成本。",
        )}
      </p>
      <div class="paper-actions">
        <a href="#sec:tail">{tr("Request latency", "请求延迟")} ↓</a>
        <a href="#citation">{tr("Cite", "引用")} · BibTeX</a>
        <a href={base + "/benchmarks/"}
          >{tr("Interactive benchmarks", "交互式基准测试")} ↗</a
        >
        <a href="https://github.com/ChanchunhouZEON/Orion">GitHub ↗</a>
      </div>
      <!-- Only the checked-in, offline export is rendered here. -->
      <article class="paper-body" lang="en">{@html html}</article>
      <section id="citation" class="citation-card">
        <h2>{tr("Cite this report", "引用这份报告")}</h2>
        <pre><code>{bib.trim()}</code></pre>
        <div class="paper-actions">
          <button onclick={copyCitation}
            >{tr("Copy BibTeX", "复制 BibTeX")}</button
          >
          <a href={base + "/paper/orion.bib"} download
            >{tr("Download", "下载")} .bib ↓</a
          >
          <a href="#report">{tr("Back to top", "回到顶部")} ↑</a>
        </div>
        <span role="status"
          >{copied === "done"
            ? tr("Copied", "已复制")
            : copied === "failed"
              ? tr(
                  "Select the entry above to copy it manually.",
                  "请选中上面的条目手动复制。",
                )
              : ""}</span
        >
      </section>
    </div>
  </div>
</div>
