<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import { tr, locale, t } from "../app/locale.svelte";
  import type { Snippet } from "svelte";
  let { children }: { children: Snippet } = $props();
  $effect(() => {
    document.documentElement.lang = locale.current;
  });
</script>

<header class="masthead">
  <a class="brand" href={base + "/"}
    ><img
      src={`${base}/orion-astraeus.svg`}
      alt={t("Orion dragon emblem")}
    /><span>ORION <span class="brand-sub">ASTRAEUS</span></span></a
  >
  <nav aria-label={t("Project")}>
    <a href={base + "/research/"}>{tr("Research", "研究")}</a>
    <a href={base + "/paper/"}>{tr("Paper", "论文")}</a>
    <a href={base + "/learn/"}>{tr("Learn", "课程")}</a>
    <a href={base + "/benchmarks/"}>{tr("Benchmarks", "实验")}</a>
    <a href={base + "/docs/"}>{tr("Docs", "文档")}</a>
    <a href="https://github.com/ChanchunhouZEON/Orion">GitHub ↗</a>
  </nav>
  <button
    class="language"
    type="button"
    lang={locale.current === "en" ? "zh-CN" : "en"}
    onclick={() => locale.toggle()}
    >{locale.current === "en" ? "中文" : "English"}</button
  >
</header>
<main>
  {@render children()}
  <footer>
    <div class="footer-signature">
      <svg class="footer-stars" viewBox="0 0 104 40" aria-hidden="true">
        <path
          d="M12 29 52 20 92 11"
          fill="none"
          stroke="currentColor"
          opacity=".45"
        />
        <path
          d="m12 21 2.5 5.5L20 29l-5.5 2.5L12 37l-2.5-5.5L4 29l5.5-2.5ZM52 10l3 7 7 3-7 3-3 7-3-7-7-3 7-3ZM92 3l2.5 5.5L100 11l-5.5 2.5L92 19l-2.5-5.5L84 11l5.5-2.5Z"
          fill="currentColor"
        />
      </svg>
      <span>ORION <span class="footer-astraeus">ASTRAEUS</span></span>
    </div>
    <div class="footer-info">
      <p class="footer-motto">{t("Navigate the vector universe.")}</p>
      <small>
        © 2026 Chan Chunhou ·
        <a href="https://github.com/ChanchunhouZEON/Orion/blob/pages/LICENSE"
          >{t("MIT License")}</a
        >
      </small>
    </div>
  </footer>
</main>
