<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import Benchmarks from "../../Benchmarks.svelte";
  import { tr } from "../../app/locale.svelte";
</script>

<svelte:head
  ><title>{tr("Performance Atlas", "性能图谱")} · Orion</title></svelte:head
>
<div class="book">
  <a href="#atlas">01 / {tr("Throughput and resources", "吞吐与资源")}</a> ·
  <a href="#latency">02 / {tr("Request latency", "请求延迟")}</a>
</div>
<Benchmarks />
