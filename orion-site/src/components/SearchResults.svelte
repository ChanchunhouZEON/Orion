<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { t } from "../app/locale.svelte";
  import type { AtlasState } from "../app/state.svelte";
  import type { SearchCurve } from "../types";
  import { bestMeasured } from "../model/selection.mjs";
  import { engineName, fmt } from "../model/presentation";
  let {
    atlas,
    curves,
    configurationLabels = false,
  }: {
    atlas: AtlasState;
    curves: SearchCurve[];
    configurationLabels?: boolean;
  } = $props();
</script>

<section class="results-card">
  <div class="results-heading">
    <div>
      <h3>{t("At your recall target")}</h3>
      <p>{t("Fastest measured point meeting the target. No interpolation.")}</p>
    </div>
    <div class="segmented" aria-label={t("Recall target")}>
      {#each [0.95, 0.98, 0.99] as threshold}<button
          class:active={atlas.target === threshold}
          aria-pressed={atlas.target === threshold}
          onclick={() => (atlas.target = threshold)}
          >≥ {threshold.toFixed(2)}</button
        >{/each}
    </div>
  </div>
  <div class="table-scroll">
    <table>
      <thead
        ><tr
          ><th>{t("Engine / variant")}</th><th>QPS ↑</th><th>Recall@10</th><th
            >{t("Search setting")}</th
          ></tr
        ></thead
      >
      <tbody
        >{#each curves as c}{@const p = bestMeasured(c.points, atlas.target)}<tr
            class:orion-row={c.engine === "orion"}
            ><td
              >{configurationLabels && c.engine === "orion"
                ? `Orion · ${t(c.label)}`
                : engineName(atlas.catalog, c.engine)}</td
            ><td>{p ? fmt(p.qps) : t("Not reached")}</td><td
              >{p ? p.recall.toFixed(5) : "—"}</td
            ><td class="search-setting"
              >{p?.L !== undefined
                ? `L = ${p.L}`
                : p?.Q !== undefined
                  ? `Q = ${p.Q}`
                  : p?.setting || "—"}</td
            ></tr
          >{/each}</tbody
      >
    </table>
  </div>
</section>
