<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import {base} from "$app/paths";
  import { t } from "../app/locale.svelte";
  let selected = $state(0);
  const recipes = [
    {
      label: "Quantized + exact",
      note: "Use compact scores throughout traversal, then refine the retained finalists with full-precision distances.",
      stages: [null, "Scalar-quantized vectors", "Full-precision vectors"],
    },
    {
      label: "High-dimensional + filter",
      note: "Read a compact sketch first. Rejected candidates avoid the more expensive admission representation; exact reranking resolves the finalists.",
      stages: [
        "Compact JL sketch",
        "Quantized vectors",
        "Full-precision vectors",
      ],
    },
    {
      label: "Native u8",
      note: "When admission already computes exact distances on native byte vectors, a second representation and exact rerank are unnecessary.",
      stages: [null, "Native u8 vectors · exact L2", null],
    },
  ];
  const stages = [
    {
      name: "Prefilter",
      question: "Is this candidate worth scoring?",
      decision:
        "Reject noncompetitive candidates using a compact representation.",
      saving:
        "Avoid admission computation and vector reads for rejected candidates.",
    },
    {
      name: "Admission",
      question: "Should it enter the beam?",
      decision:
        "Supply distance scores for beam maintenance and continued exploration.",
      saving:
        "Use the selected representation for the repeated scoring work of traversal.",
    },
    {
      name: "Rerank",
      question: "How should finalists be ordered?",
      decision: "Recompute exact distances for the retained finalist set.",
      saving: "Reserve full-precision evaluation for a small retained set.",
    },
  ];
  let recipe = $derived(recipes[selected]);
</script>

<section id="cascade" class="home-section" aria-labelledby="cascade-title">
  <div class="home-heading">
    <div>
      <p class="eyebrow">{t("MATCH PRECISION TO PURPOSE")}</p>
      <h2 id="cascade-title">{t("Three roles. A workload-aware cascade.")}</h2>
    </div>
    <p>
      {t(
        "Different representations can serve different decisions within the same search.",
      )}
    </p>
  </div>
  <div
    class="phase-control recipe-control"
    role="group"
    aria-label={t("Illustrative cascade recipe")}
  >
    {#each recipes as r, i}<button
        aria-pressed={i === selected}
        onclick={() => (selected = i)}>{t(r.label)}</button
      >{/each}
  </div>
  <p class="recipe-description" aria-live="polite">{t(recipe.note)}</p>
  <div class="cascade-cards">
    {#each stages as stage, i}<article
        class="story-card cascade-stage"
        class:bypassed={!recipe.stages[i]}
      >
        <span class="story-kicker"
          >0{i + 1} / {t(stage.name).toUpperCase()}</span
        >
        <h3>{t(stage.question)}</h3>
        <span class="representation"
          >{t(recipe.stages[i] ?? "Bypassed in this recipe")}</span
        >
        {#if recipe.stages[i]}<dl class="term-list">
            <div>
              <dt>{t("Decision")}</dt>
              <dd>{t(stage.decision)}</dd>
            </div>
            <div>
              <dt>{t("Work saved")}</dt>
              <dd>{t(stage.saving)}</dd>
            </div>
          </dl>{:else}<p>
            {i === 0
              ? t("Candidates proceed directly to admission scoring.")
              : t(
                  "Admission scores already provide exact ordering of the retained candidates.",
                )}
          </p>{/if}
        <p class="stage-output">
          {i === 0
            ? t("Survivors → admission")
            : i === 1
              ? t("Scores → beam → continued search")
              : t("Finalists → top-k results")}
        </p>
      </article>{/each}
  </div>
  <div class="cascade-takeaway">
    <p>
      <strong>{t("Exact reranking acts on retained candidates.")}</strong>
      {t(
        "It cannot recover a vector missed during traversal or discarded before the finalist set. Exact native-u8 scoring likewise does not make graph traversal exhaustive.",
      )}
    </p>
    <a href={base+"/benchmarks/#atlas"}>{t("Explore measured cascade combinations ↓")}</a>
  </div>
  <p class="schematic-label">
    {t(
      "Illustrative recipes · stage roles and representations, not a measured candidate funnel",
    )}
  </p>
</section>
