<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import { tr } from "../app/locale.svelte";
</script>

<div class="twins">
  {#each [tr("How do you find ten similar photos in a billion?", "十亿张照片，怎么找到最像的十张？"), tr("What if all ten photos are private?", "搜出来的十张照片都不能看，怎么办？")] as title, i}
    <a class="episode" href={base + "/learn/ep0" + (i + 1) + "/"}>
      <img loading="lazy" src={base + "/learn/ep0" + (i + 1) + ".jpg"} alt="" />
      <div>
        <small>S01 · EP0{i + 1}　/　{tr("Mandarin", "中文")}</small>
        <h3>{title}</h3>
        <span>▷　{tr("Watch & read", "观看与阅读")}</span>
      </div>
    </a>
  {/each}
</div>
