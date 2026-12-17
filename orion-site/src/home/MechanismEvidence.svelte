<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import {base} from "$app/paths";
  import { t } from "../app/locale.svelte";
  // The curated evidence is independent of the throughput catalog: these are
  // instrumented diagnostic studies, not extra repetitions of its QPS runs.
  import evidence from "../../public/data/mechanism-evidence.json";
</script>

<section id="evidence" class="home-section" aria-labelledby="evidence-title">
  <div class="home-heading">
    <div>
      <p class="eyebrow">{t("BEHIND THE SPEEDUP")}</p>
      <h2 id="evidence-title">{t("Measure the work. Explain the gain.")}</h2>
    </div>
    <p>{t("Controlled diagnostics isolate what changes inside a query.")}</p>
  </div>
  <div class="evidence-grid">
    <article class="story-card">
      <span class="story-kicker">{t("EVIDENCE 01 / MATCHED SEARCH STATE")}</span
      >
      <h3>{t("Same starting state. Different continuation.")}</h3>
      <p>
        {t(
          "Replay an identical search prefix, then change only neighbor selection. Early exit stays off.",
        )}
      </p>
      <div
        class="checkpoint-flow"
        aria-label={t(
          "A shared, verified checkpoint branches into full-neighbor and local-plus-extra continuations",
        )}
      >
        <div>{t("Shared prefix")} <span>{t("Verified checkpoint")}</span></div>
        <span aria-hidden="true">↗<br />↘</span>
        <div class="branches">
          <span>{t("Full neighbors")}</span><span>{t("Local + extra")}</span>
        </div>
      </div>
      <div class="evidence-stats">
        {#each evidence.checkpoint.rows as row}
          <div>
            <span>{row.dataset}</span><strong
              >−{row.tailSavingsPercent.toFixed(1)}<small>%</small></strong
            >
            <p>{t("post-checkpoint NDC")}</p>
            <span class="recall-tradeoff"
              >−{row.recallLossPp.toFixed(2)} {t("pp recall")}</span
            >
          </div>
        {/each}
      </div>
      <p class="evidence-caption">
        {t(
          "Relative to full-neighbor continuation · deployed cascade · L=256 · k=10 · 200 queries per dataset",
        )}
      </p>
      <details class="evidence-details">
        <summary>{t("Read the comparison & exact values")}</summary>
        <p>
          {t(
            "Beam contents, expansion flags, pending buffer, visited IDs, convergence history, prefilter state, and flush counters match before branching. Means include all 200 queries; tail NDC excludes final reranking.",
          )}
        </p>
        <div class="table-scroll">
          <table>
            <caption>{t("Local + extra relative to full neighbors")}</caption
            ><thead
              ><tr
                ><th>{t("Dataset")}</th><th>{t("Total NDC saved")}</th><th
                  >{t("Tail NDC saved")}</th
                ><th>{t("Recall loss (pp)")}</th></tr
              ></thead
            ><tbody
              >{#each evidence.checkpoint.rows as row}<tr
                  ><td>{row.dataset}</td><td
                    >{row.totalSavingsPercent.toFixed(2)}%</td
                  ><td>{row.tailSavingsPercent.toFixed(2)}%</td><td
                    >{row.recallLossPp.toFixed(2)}</td
                  ></tr
                >{/each}</tbody
            >
          </table>
        </div>
        <p>
          {t(
            "NDC counts executed scoring-kernel calls, whose costs differ. These fixed-L measurements demonstrate a work–recall tradeoff, not equal-recall throughput or a guarantee of lossless switching.",
          )}
        </p>
      </details>
    </article>
    <article class="story-card">
      <span class="story-kicker"
        >{t("EVIDENCE 02 / FILTERING LATE IN SEARCH")}</span
      >
      <h3>{t("Close to the query. Still worth filtering.")}</h3>
      <p>
        {t(
          "The query-relative cutoff continues to reject candidates before admission scoring, even in the final quarter of expansions.",
        )}
      </p>
      <div class="rejection-legend">
        <span><i class="whole-swatch"></i>{t("Whole search")}</span><span
          ><i class="late-swatch"></i>{t("Final quarter")}</span
        >
      </div>
      <div
        class="rejection-chart"
        aria-label={t(
          "Median per-query prefilter rejection rates, on a shared zero to 100 percent scale",
        )}
      >
        {#each evidence.prefilter.rows as row}
          <div class="rejection-group">
            <h4>{row.dataset}</h4>
            {#each ["whole", "late"] as window}
              {@const value = row[window as "whole" | "late"].median}
              <div class="rejection-row">
                <span class="sr-only"
                  >{window === "whole"
                    ? t("Whole search")
                    : t("Final quarter")}:</span
                >
                <div class="bar-track" aria-hidden="true">
                  <div
                    class:late={window === "late"}
                    style:width={`${value}%`}
                  ></div>
                </div>
                <strong>{value.toFixed(1)}%</strong>
              </div>
            {/each}
          </div>
        {/each}
        <div class="rejection-scale" aria-hidden="true">
          <span>0%</span><span>50%</span><span>100%</span>
        </div>
      </div>
      <p class="evidence-caption">
        {t(
          "Median across queries · L=256 · k=10 · JL-enabled cascades · adaptive search and early exit enabled",
        )}
      </p>
      <details class="evidence-details">
        <summary>{t("Read the protocol & distributions")}</summary>
        <p>
          {t(
            "Each query’s rejection rate is rejected / tested candidates after visited-set deduplication. Late means its final quarter of expansions. Bypassed steps do not count as filter tests. These are per-query medians, not pooled candidate percentages.",
          )}
        </p>
        <div class="table-scroll">
          <table>
            <caption>{t("Median rejection % [25th, 75th percentile]")}</caption
            ><thead
              ><tr
                ><th>{t("Dataset")}</th><th>{t("Whole search")}</th><th
                  >{t("Final quarter")}</th
                ><th>Recall@10</th></tr
              ></thead
            ><tbody
              >{#each evidence.prefilter.rows as row}<tr
                  ><td
                    >{row.dataset}<br /><small
                      >{row.queries.toLocaleString("en-US")}
                      {t("queries")}</small
                    ></td
                  ><td
                    >{row.whole.median.toFixed(1)} [{row.whole.q25.toFixed(1)}, {row.whole.q75.toFixed(
                      1,
                    )}]</td
                  ><td
                    >{row.late.median.toFixed(1)} [{row.late.q25.toFixed(1)}, {row.late.q75.toFixed(
                      1,
                    )}]</td
                  ><td>{row.recall.toFixed(5)}</td></tr
                >{/each}</tbody
            >
          </table>
        </div>
        <p>
          {t(
            "Sequential diagnostic runs produce the same result lists as the uninstrumented observer path. Rejection rates measure avoided admission evaluations; throughput benefits are measured separately.",
          )}
        </p>
      </details>
    </article>
  </div>
  <div class="evidence-footer">
    <p>
      {t(
        "Mechanism diagnostics and throughput sweeps answer different questions. Explore recall–QPS tradeoffs below.",
      )}
    </p>
    <a href={`${base}/data/mechanism-evidence.json`} download
      >{t("Evidence JSON ↓")}</a
    >
  </div>
</section>
