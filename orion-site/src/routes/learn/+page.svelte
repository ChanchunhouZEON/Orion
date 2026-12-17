<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import Lessons from "../../lib/Lessons.svelte";
  import Prune from "../../lib/Prune.svelte";
  import { tr } from "../../app/locale.svelte";
</script>

<svelte:head
  ><title>{tr("Learn vector search", "向量检索课程")} · Orion</title
  ></svelte:head
>
<section class="book">
  <small>ORION / SEASON 01</small>
  <h1>{tr("Vector search, visualized", "看得见的向量检索")}</h1>
  <Lessons />
</section>
<Prune />
