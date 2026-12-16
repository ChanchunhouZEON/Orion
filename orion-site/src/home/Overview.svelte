<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { t } from "../app/locale.svelte";
</script>

<section class="home-hero" aria-labelledby="home-title">
  <div>
    <p class="eyebrow">{t("ADMISSION-AWARE GRAPH SEARCH")}</p>
    <h1 id="home-title">
      {t("Find the frontier.")}<br /><span
        >{t("Spend less getting there.")}</span
      >
    </h1>
    <p class="hero-description">
      {t(
        "Orion is a Vamana-style approximate nearest neighbor search engine. It adapts where to explore and how precisely to score, focusing work on candidates that matter.",
      )}
    </p>
    <div class="hero-actions">
      <a class="primary-link" href="#atlas"
        >{t("Explore the benchmarks")} <span aria-hidden="true">↗</span></a
      >
      <a href="#graph-search"
        >{t("How Orion works")} <span aria-hidden="true">↓</span></a
      >
    </div>
    <p class="hero-footnote">
      Rust + Python <span>·</span>
      {t("Runtime SIMD dispatch")} <span>·</span>
      {t("Billion-vector evaluation")}
    </p>
  </div>
  <aside class="hero-thesis" aria-label={t("Two opportunities to save work")}>
    <div>
      <span class="thesis-index">{t("01 / TRAVERSAL")}</span>
      <h2>{t("Explore with a signal.")}</h2>
      <p>
        {t(
          "As new candidates become scarce, shift from broad navigation to local refinement.",
        )}
      </p>
    </div>
    <div>
      <span class="thesis-index">{t("02 / PRECISION")}</span>
      <h2>{t("Score with a purpose.")}</h2>
      <p>
        {t(
          "Screen cheaply, rank promising candidates, and reserve exact scoring for finalists.",
        )}
      </p>
    </div>
    <a href="#evidence"
      >{t("Follow the evidence")} <span aria-hidden="true">↓</span></a
    >
  </aside>
</section>
