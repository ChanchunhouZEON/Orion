<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import {base} from "$app/paths";
  import { t } from "../app/locale.svelte";
  import { sections, type AtlasState } from "../app/state.svelte";
  import { supports } from "../model/selection.mjs";
  import { fmt } from "../model/presentation";
  let { atlas }: { atlas: AtlasState } = $props();
  let dataset = $derived(atlas.dataset);
</script>

<nav class="sections" aria-label={t("Experiment section")}>
  {#each sections as s}<button
      class:active={atlas.section === s.id}
      aria-pressed={atlas.section === s.id}
      onclick={() => atlas.selectSection(s.id)}>{t(s.label)}</button
    >{/each}
</nav>
<div class="dataset-strip" aria-label={t("Dataset")}>
  {#each atlas.datasets as d}<button
      class:active={d.id === atlas.datasetId}
      disabled={!supports(d, atlas.section)}
      title={!supports(d, atlas.section)
        ? t("Not measured in this study")
        : `${fmt(d.count)} ${t("vectors")} · ${d.dimension} ${t("dimensions")}`}
      aria-pressed={d.id === atlas.datasetId}
      onclick={() => atlas.selectDataset(d.id)}>{d.label}</button
    >{/each}
</div>
<div class="dataset-heading">
  <div>
    <h2>{dataset.label}</h2>
    <p>
      {fmt(dataset.count)}
      {t("vectors")} <span>·</span>
      {dataset.dimension}
      {t("dimensions")} <span>·</span>
      {dataset.hardware}
    </p>
  </div>
  <a
    class="download"
    href={`${base}/data/${dataset.id}.json`}
    download>{t("Dataset JSON ↓")}</a
  >
</div>
