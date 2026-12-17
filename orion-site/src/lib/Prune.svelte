<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { tr } from "../app/locale.svelte";
  import { prune } from "./pruning.mjs";
  let height = $state(1.5),
    alpha = $state(1.2);
  let result = $derived(prune(height, alpha));
  let y = $derived(316 - 66 * height);
</script>

<section class="book" id="pruning">
  <small>LAB 01 / VAMANA</small>
  <h2>{tr("Which two edges survive?", "如果只能保留两条边呢？")}</h2>
  <div class="twins">
    <svg
      viewBox="0 0 520 380"
      role="img"
      aria-label={tr(
        "Vamana pruning with two outgoing edges",
        "Vamana 保留两条出边",
      )}
    >
      <rect width="520" height="380" fill="#06172a" rx="14" />
      <g stroke-width="3" stroke="#ffd291">
        <path d="M254 316H386" />
        <path d="M254 316L56 52" opacity={result.discard ? 1 : 0.25} />
        <path
          d={"M254 316L386 " + y}
          opacity={result.discard ? 0.32 : 1}
          stroke-dasharray={result.discard ? "6 6" : "none"}
        />
        <path d={"M386 316V" + y} stroke="#75ebdf" stroke-dasharray="4 5" />
      </g>
      <g fill="white" font-size="19">
        {#each [[254, 316, "A"], [386, 316, "B"], [386, y, "C"], [56, 52, "D"]] as point}
          <circle cx={point[0]} cy={point[1]} r="8" fill="#85e4ff" /><text
            x={Number(point[0]) + 14}
            y={Number(point[1]) - 10}>{point[2]}</text
          >
        {/each}
        <text x="312" y="346">2</text><text x="126" y="197">5</text><text
          x="409"
          y={(316 + y) / 2}>{height.toFixed(2)}</text
        ><text x="271" y={(316 + y) / 2 - 12}>{result.ac.toFixed(2)}</text>
      </g></svg
    >
    <div>
      <h3>{result.discard ? "A → B, A → D" : "A → B, A → C"}</h3>
      <p>
        {tr(
          "Keep B first. If α times the B–C distance is no greater than A–C, drop C. That leaves a slot for D.",
          "先保留 B。如果 B 到 C 的距离乘以 α 后不超过 A 到 C 的距离，就剪掉 C，留下的位置可以给 D。",
        )}
      </p>
      <label
        >α = {alpha.toFixed(2)}<input
          type="range"
          min="1"
          max="2.4"
          step=".05"
          bind:value={alpha}
        /></label
      >
      <label
        >d(B,C) = {height.toFixed(2)}<input
          type="range"
          min=".75"
          max="3"
          step=".05"
          bind:value={height}
        /></label
      >
      <p>
        {alpha.toFixed(2)} × {height.toFixed(2)}
        {result.discard ? "≤" : ">"}
        {result.ac.toFixed(2)}
      </p>
      <button
        onclick={() => {
          alpha = 1.2;
          height = 1.5;
        }}>{tr("Reset", "重置")} ↺</button
      >
    </div>
  </div>
</section>
