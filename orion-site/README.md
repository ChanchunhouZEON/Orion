<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->

# Orion Astraeus Website

A statically prerendered SvelteKit site with a Three.js camera, interactive lessons and performance charts.
The curve colors and white chart background follow the Python plotting style.
A single visible Orion curve is labeled **Ours** at its screen-space midpoint,
without an arrow. Ablations call the complete configuration **Default**;
multiple Orion curves use their recipe or variant names in the legend.

The landing page summarizes measured throughput. The research route hosts method explanations and the benchmarks route loads the Atlas on demand.
`src/home` separates the graph primer, phase-selection and cascade schematics, and
controlled evidence panels. The schematics are illustrative, not query traces.
The explanatory sections remain readable while Atlas measurements load or fail.

`public/data/mechanism-evidence.json` records two independent diagnostic studies:
the deployed-cascade, L=256 rows from **Matched-State Continuations / Work,
Recall, and Violations**, and the complete table from **Prefilter Activity
Throughout a Query**. Matched-state results include recall loss beside NDC
savings; prefilter results retain per-query medians, quartiles, query counts,
and recall. Both use k=10. They are not extra throughput trials and do not enter
the engine catalog, QPS curves, or speedup selection. Expandable protocols state
the denominators and distinguish fixed-L work savings from matched-recall QPS.

The method narrative starts with an interactive beam-search walkthrough and
an α-occlusion pruning schematic. It then introduces the admission signal,
phase-specific neighbor selection, and three illustrative cascade recipes.
The dashed w–v segment in the pruning diagram denotes a distance comparison,
not a guaranteed graph edge. Recipe cards are explanatory, not new benchmarks.

`public/data/search-diagnostics.json` curates the historical calibration and
zone-admission records for SIFT, GIST, GloVe-25, and GloVe-100. Calibration files
record 100K base subsets; their admission curves are already smoothed by the
diagnostic producer, and the website adds no smoothing. The producer aggregates
admission-positive fractions over queries still active at each step. These are
not individual sliding-window controller traces. The zone files retain mean
admitted/unseen counts and L=100, but do not record base counts. Their candidate
eligibility denominator is distinct from the controller's step denominator.

```sh
cd orion-site
npm ci
npm test
npm run build
npm run dev
```

Open http://127.0.0.1:8079/ for local development. The public homepage is
https://chanchunhouzeon.github.io/Orion/.

This directory and its curated JSON live only on the independent `pages`
branch. Run `SITE_BASE=/Orion npm run build` to reproduce the project-site
asset paths locally. The production output is `dist/` and is not committed.

The Orion Website Pages workflow runs `npm ci`, `npm test` and the production
build on Ubuntu with Node 24. A push to `pages` deploys only after these checks
pass; pull requests targeting `pages` build without publishing. Manual runs
must select `pages`. Website data updates do not enter `main`.

## Reader controls

Choose a section, dataset, then an engine's configuration. The Default section
shows one curve per engine. Cascades starts with other engines hidden and one
Orion recipe per admission method, preserving the default's other stages where
possible. This is not a fastest-run selection. The combination form has separate
prefilter, admission and rerank selectors. **Add to chart** appends a measured
recipe without changing the existing curves. Each submitted combination has a
**Remove** button; **Clear all** removes the current set. Duplicate submissions
and unmeasured stage combinations are disabled. Editing the draft alone does
not change the chart. Baselines can be enabled separately.
Cascades defaults to recall 0.90–1.00, with narrower 0.95 and 0.98 views and a
full-range option. The QPS axis uses only visible points. The default line joins
measured Pareto points; it never introduces interpolated observations. **All
measured points** switches to a scatter plot, preserving nonmonotonic recall
without misleading connectors. Curves below the zoom range are listed explicitly.

PQ + exact means exact reranking of at most 20 candidates at k=10, not a full
search in exact distance. The PQ training/code size and rerank budget were not
tuned in this screen; poor recall here is not a tuned PQ baseline.
Ablation curves offer an explicit **Compare all variants** overlay.

SIFT and GIST also include adaptive × early-stop diagnostics. Grouped bars show
NDC per query, NDC reduction, QPS change or recall change at L=64/128/256/512/1024.
The reference is Full neighbors (both switches off); Default enables both.
A permanently visible Full neighbors reference table provides absolute NDC,
QPS and recall at every displayed L, including when the bars show percentages.
The reference itself is the zero line in change views, not a zero-cost result.
These are same-L comparisons, not matched recall. The table retains actual
recall and signed changes. The QPS–recall curves remain available in that study.
No arrows appear on bars or curves.

The sections are Default, Cascades, Ablation, Build, Memory and Thread scaling.
Unavailable dataset/section combinations are disabled. The table selects the
fastest observed QPS meeting the recall target, without interpolation. A curve
that does not reach the target is reported as such, rather than as zero.

## Curated data

`public/data/catalog.json` defines engines, colors, datasets and study protocols.
One JSON file per dataset stores:

- One baseline curve per engine.
- Orion's default cascade ID and every measured cascade (168 configurations,
  6,896 points across seven datasets); SIFT1B has a standalone Orion curve.
- Within-study ablation variants, without repeated raw runs.
- Build, memory and thread-scaling aggregates where measured.

Each point stores recall and queries/second; search settings are retained when
recorded. Study IDs resolve within the catalog. The public archive contains no
references to external workspace JSON files, local run directories or input
datasets. Original experiment files and figures are unchanged.

The default selections match the README measurements. Baselines retain their
selected historical measurements. No experiments were rerun or repooled.
Connecting lines guide the eye; they do not invent observations. Native
ParlayANN recall can include boundary ties; historical values are not silently
recalibrated. Protocol details are available in the page's measurement notes.

Build profiles describe the historical Rust/DiskANN construction path, not the
current default ParlayANN builder. Memory profiles measure allocator-accounted
index bytes above loaded inputs, **not process RSS**. Thread scaling uses a
fixed search list and each engine's own one-thread normalization, not matched
recall. Missing metrics are not inferred.

To refresh data, explicitly review the selected study and its protocol, then
replace the corresponding aggregate JSON. Do not auto-select the latest or
fastest run. `npm test` checks the selection rules, curve coverage, public-data
references and README threshold values. `npm run build` includes Svelte and
TypeScript checks.

## Source layout

`Benchmarks.svelte` loads the catalog and composes the selected section. Each catalog
owns its measurement transforms, controls and result tables:

```text
src/
  routes/                  # Home, research, courses, benchmarks and docs
  content/                 # Episode transcripts
  lib/                     # Scene, lessons and pruning lab
  Benchmarks.svelte
  app/
    load.ts                 # Public JSON loading and load errors
    state.svelte.ts         # Shared selections and navigation transitions
  catalogs/
    default/DefaultSection.svelte
    cascades/               # Cascade view and combination form
    ablation/               # Ablation view and same-L metrics
    build/BuildSection.svelte
    memory/MemorySection.svelte
    threads/ThreadsSection.svelte
  components/               # Shell, navigation, engine panel, chart and tables
  model/
    selection.mjs           # Pure measurement-selection and plotting rules
    presentation.ts         # Shared labels, colors and curve conversion
  types.ts
  style.css
```

The shared state survives section switches; catalog components derive views
without changing the archived measurements. Chart and panel components accept
series, plot options and snippets rather than inspecting every catalog type.
There are no re-export-only wrapper modules. Component-rendering tests cover all
six catalogs, selection transitions, the cascade form's selection state,
ablation display modes and the subdirectory-aware loader.

`public/orion-astraeus.svg` is a vector redrawing of the dragon and three-star
emblem. It uses a transparent background and blue/gold colors for the light
page, and is shared by the header and favicon.

## Typography

Geist Sans is used for the interface, prose and charts; table measurements and
axis labels use lining, tabular numerals. Geist Mono is reserved for code and
configuration values. The normal variable faces and the Sans italic face use
Latin WOFF2 subsets from pinned Fontsource packages. Vite emits content-hashed
font files alongside the site, so readers make no third-party font requests.
`font-display: swap` keeps text visible while fonts load; unsupported characters
use the system fallback. Font licenses are included under `public/licenses/`.

## Request latency

[Section 7.12](https://orion-ann.com/paper/#sec:tail) reports P99.
[Appendix P](https://orion-ann.com/paper/#app:latency) includes the full curves and
measurement protocol. Explore the [interactive charts](https://orion-ann.com/benchmarks/#latency)
to compare individual datasets.

`src/latency/` keeps request latency separate from the QPS catalog. The public
`data/request-latency.json` is generated by main's
`benchmark/latency_baselines/plot.py`; it includes qualified measured points,
excluded sampling points, coverage, threshold aggregates, and source JSON hashes.
No local run paths or raw latency sample files are published.

The plotter uses `visualizations/chart_style.py` and the QPS–recall panel's engine
colors. Copy its curated JSON to `public/data/` and `latency-p99-c8.pdf` to
`public/latency/`. Use the frozen per-job input JSONs and the verified USearch
control analysis, as documented in the benchmark harness. Re-running this step
does not rebuild graphs or rerun searches.

The viewer shows P50/P95/P99 side by side on desktop and stacked on narrow
screens. A shared toggleable legend starts with Orion, ParlayANN, DiskANN and
hnswlib; additional engines are available in a disclosure. The high-recall switch
changes all three x ranges to 0.95–1.00 and rescales each percentile's log y axis
using only visible points. It does not change the comparison threshold.

The compact comparison table shows actual recall and all three latencies with
baseline/Orion ratios. Cross-dataset geometric means stay in a separate collapsed
section so an aggregate cannot be mistaken for a dataset-specific gain.

A curve shows raw qualified measurements, not a fitted/interpolated frontier.
Threshold comparisons select by pooled P50 and retain that setting for P95/P99.
The recall floor is shared between the table and all three panels. Rings mark
the selected measured setting at its actual recall, which can exceed the floor;
they do not imply interpolation at the target. Selections outside the zoom are
reported rather than moved to the chart boundary. An aside explains the selection
rule and how Python/GIL scheduling can contribute to non-monotonic request
latency, without attributing every dip to that mechanism.
Native USearch remains a separate three-dataset, single-effort control with serial
kernels. Its no-GIL point never extends the stock Python curve. Dataset-specific
ratios and cross-dataset geometric means are labeled separately.

`npm test` checks portable data, sampling requirements, coverage, shared parameter
selection, no extrapolation, aggregate parity with the Python exporter, legend
toggling, zoom bounds, empty states, and SSR rendering of the triptych and table. `npm run build` runs Svelte/TypeScript validation and a production build.

## Text-only documentation

Vite copies [public/llms.txt](public/llms.txt) unchanged to
`/Orion/llms.txt`. The index links to the library guides on `main` so that
clients without JavaScript can read the same examples as repository users.
Keep links under the project subpath for site assets. Check new library links
against the published branch before deploying. The install examples and their
version pins live in `docs/quickstart.md` on `main`.

## Language and hosting

The header switches between English and Simplified Chinese without reloading
the page or resetting the current chart. Share a specific view using
`?lang=zh-CN#atlas` or `?lang=en#latency`. An explicit query parameter takes
priority over the saved language, followed by the host default (Chinese on
`cn.` hosts, English elsewhere). Only a manual selection changes the saved
preference. Storage is local to each origin.

Keep English UI copy and the keys in `src/app/zh-CN.json` in sync. Translate
presentation labels only. Dataset identifiers, measurements and download files
are shared across languages.

The production build serves scripts, fonts, stylesheets, the logo, chart data
and the latency PDF from the same origin. Source and Explorer links navigate
to GitHub on demand. The external documentation references in `public/llms.txt`
are not loaded by the page. Use `npm run build` for a standalone
domain or the existing Pages workflow for project subpaths.

## Project counters

The Pages repository variable `ORION_STATS_URL` supplies the public
`VITE_STATS_URL` at build time. The site prerenders a dated snapshot and
subscribes to the public endpoint while visible. It checks on mount, when
the tab becomes visible and every ten minutes. Without that variable it
reads the local snapshot. Run `node scripts/project-stats.mjs --refresh`
to generate one locally. Missing values appear as dashes.

The Cloudflare Worker in `worker/` reads GitHub stars hourly, cumulative
crates.io downloads every six hours and rolling monthly PyPI downloads
daily. If the GitHub API fails, only an exact integer from the Shields.io
star badge is accepted as a fallback. Each failed source keeps its previous timestamp and count. Visitors
read only the cached KV document. Run `npx wrangler@4 deploy` inside
`worker/` after changing the service. Site deployments are independent.

- Public snapshot at `https://orion-project-stats.orion-ann.workers.dev/v1/stats`.
- Administrators can run `./scripts/refresh-stats.sh` from this directory.
  The response lists successful sources. KV replication and the tab polling
  interval can delay visibility. Reload the page to check sooner.
- Keep the bearer token in `~/.config/orion/stats-refresh` with mode 600.
  To rotate it, update that file and run
  `npx wrangler@4 secret put REFRESH_TOKEN < ~/.config/orion/stats-refresh`
  inside `worker/`. Never put this value in a Vite variable.

## Technical report

The paper route serves the full English report as prerendered HTML. The
introduction and navigation follow the site language. The checked-in article
uses native MathML and local SVG figures exported from the original vector PDFs. No PDF or TeX tools are needed by CI.

To refresh from the reviewed single-column sources, use Python 3.12, pdfLaTeX,
Pandoc 3.5 and Poppler. Run the exporter only on trusted Orion sources.

    python3 scripts/export-paper.py /path/to/arxiv-v2/source
    npm test
    SITE_BASE=/Orion npm run build

The citation page reads public/paper/orion.bib at build time. Keep the
chen2026orion key and the /paper/ permalink when adding an arXiv ID. Update the
README citations and the paper metadata in the same change.
