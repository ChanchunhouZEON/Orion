<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { t } from "../../app/locale.svelte";
  import type { AtlasState } from "../../app/state.svelte";
  import type { Series } from "../../types";
  import EnginePanel from "../../components/EnginePanel.svelte";
  import ChartPanel from "../../components/ChartPanel.svelte";
  import ProtocolNotes from "../../components/ProtocolNotes.svelte";
  import { fmt, engineName, engineColor } from "../../model/presentation";
  let { atlas }: { atlas: AtlasState } = $props();
  let profile = $derived(atlas.dataset.build!);
  let series: Series[] = $derived(
    (["orion", "diskann"] as const)
      .filter((e) => !atlas.hidden.includes(e))
      .map((e) => ({
        id: e,
        engine: e,
        label: engineName(atlas.catalog, e),
        color: engineColor(atlas.catalog, e),
        points: [{ x: 1, y: profile[e].totalSeconds }],
      })),
  );
</script>

<div class="workspace">
  <EnginePanel
    {atlas}
    mark="bar"
    engines={["orion", "diskann"]}
    count={series.length}
  />
  <ChartPanel
    {atlas}
    {series}
    title={t("Index construction")}
    subtitle={t("Mean of three construction trials")}
    plot={{
      mode: "bars",
      logarithmic: false,
      xMinimum: 0,
      target: null,
      yLabel: t("Construction time (s) ↓"),
      inlineLabel: null,
    }}
  />
</div>
<section class="results-card">
  <div class="results-heading">
    <div>
      <h3>{t("Measurements")}</h3>
      <p>{t("Retained measurements from this study.")}</p>
    </div>
  </div>
  <div class="table-scroll">
    <table>
      <thead
        ><tr
          ><th>{t("Engine")}</th><th>{t("Graph (s)")}</th><th
            >{t("Additional work (s)")}</th
          ><th>{t("Total (s) ↓")}</th></tr
        ></thead
      >
      <tbody
        >{#each series as s}<tr class:orion-row={s.engine === "orion"}
            ><td>{t(s.label)}</td><td
              >{s.engine === "orion"
                ? fmt(profile.orion.graphSeconds, 2)
                : "—"}</td
            ><td
              >{s.engine === "orion"
                ? fmt(profile.orion.overheadSeconds, 2)
                : "—"}</td
            ><td>{fmt(s.points[0].y, 2)}</td></tr
          >{/each}</tbody
      >
    </table>
  </div>
</section>
<ProtocolNotes catalog={atlas.catalog} studies={[profile.study]} />
