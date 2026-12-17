<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import { t } from "./app/locale.svelte";
  import { onMount } from "svelte";
  import { loadAtlas } from "./app/load";
  import { AtlasState } from "./app/state.svelte";
  import AtlasNavigation from "./components/AtlasNavigation.svelte";
  import DefaultSection from "./catalogs/default/DefaultSection.svelte";
  import CascadesSection from "./catalogs/cascades/CascadesSection.svelte";
  import AblationSection from "./catalogs/ablation/AblationSection.svelte";
  import BuildSection from "./catalogs/build/BuildSection.svelte";
  import MemorySection from "./catalogs/memory/MemorySection.svelte";
  import ThreadsSection from "./catalogs/threads/ThreadsSection.svelte";
  let atlas = $state<AtlasState | null>(null);
  let error = $state("");
  // Keep the latency archive in its own chunk; the explanatory landing page
  // does not need to download every measured setting before it can render.
  let LatencySection = $state<
    typeof import("./latency/LatencySection.svelte").default | null
  >(null);
  let latencyError = $state("");
  onMount(async () => {
    try {
      LatencySection = (await import("./latency/LatencySection.svelte"))
        .default;
    } catch (e) {
      latencyError = e instanceof Error ? e.message : String(e);
    }
  });
  onMount(async () => {
    try {
      const { catalog, datasets } = await loadAtlas(base + "/");
      atlas = new AtlasState(catalog, datasets);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  });
</script>

<section id="atlas" aria-labelledby="atlas-title">
  <div class="home-heading atlas-intro">
    <div>
      <p class="eyebrow">{t("PERFORMANCE ATLAS")}</p>
      <h2 id="atlas-title">{t("Explore the measured frontier.")}</h2>
    </div>
    <p>
      {t(
        "Compare engines, compose cascades, and inspect the tradeoffs at your recall target.",
      )}
    </p>
  </div>
  {#if error}<p role="alert" class="error">
      {error}{t(". Reload to try again.")}
    </p>
  {:else if !atlas}<p role="status">{t("Loading measurements…")}</p>
  {:else}
    <AtlasNavigation {atlas} />
    {#if atlas.section === "default"}<DefaultSection {atlas} />
    {:else if atlas.section === "cascades"}<CascadesSection {atlas} />
    {:else if atlas.section === "ablation"}<AblationSection {atlas} />
    {:else if atlas.section === "build"}<BuildSection {atlas} />
    {:else if atlas.section === "memory"}<MemorySection {atlas} />
    {:else}<ThreadsSection {atlas} />{/if}
  {/if}
</section>
{#if LatencySection}<LatencySection />
{:else}<section id="latency" class="home-section">
    <h2>{t("Request latency")}</h2>
    {#if latencyError}<p role="alert">
        {latencyError}{t(". Reload to try again.")}
      </p>
    {:else}<p role="status">{t("Loading latency measurements…")}</p>{/if}
  </section>{/if}
