<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import PageShell from "../components/PageShell.svelte";
  import "../fonts.css";
  import "../style.css";
  import "../home/home.css";
  import "../lib/site.css";
  import { onMount } from "svelte";
  import { locale } from "../app/locale.svelte";
  let { children, data } = $props();
  onMount(() => locale.init());
</script>

<PageShell seed={data.stats}>{@render children()}</PageShell>
