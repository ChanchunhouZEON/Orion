<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { base } from "$app/paths";
  import { tr, locale, t } from "../app/locale.svelte";
  import { projectStats } from "../lib/project-stats.mjs";
  import type { Snippet } from "svelte";
  let { children, seed = {} }: { children: Snippet; seed?: object } = $props();
  const stats = $derived(
    projectStats(
      seed,
      import.meta.env.VITE_STATS_URL || base + "/data/project-stats.json",
    ),
  );
  let menuOpen = $state(false);
  const compact = new Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: 1,
  });
  const counters = $derived([
    {
      id: "stars",
      label: "GitHub",
      description: tr("GitHub stars", "GitHub 星标"),
      href: "https://github.com/ChanchunhouZEON/Orion",
      ...$stats.stars,
    },
    {
      id: "crate",
      label: "crates.io",
      description: tr("Total crate downloads", "Rust 包累计下载"),
      href: "https://crates.io/crates/orion-ann",
      ...$stats.crate,
    },
    {
      id: "pypi",
      label: tr("PyPI · 1mo", "PyPI · 近月"),
      description: tr("PyPI downloads in the last month", "PyPI 近一个月下载"),
      href: "https://pypistats.org/packages/orion-ann",
      ...$stats.pypi,
    },
  ]);
  $effect(() => {
    document.documentElement.lang = locale.current;
  });
</script>

<header class="site-bar" class:expanded={menuOpen}>
  <a class="brand" href={base + "/"}
    ><img
      src={`${base}/orion-astraeus.svg`}
      alt={t("Orion dragon emblem")}
    /><span>ORION <span class="brand-sub">ASTRAEUS</span></span></a
  >
  <nav id="project-nav" aria-label={t("Project")}>
    <a onclick={() => (menuOpen = false)} href={base + "/research/"}
      >{tr("Research", "研究")}</a
    >
    <a onclick={() => (menuOpen = false)} href={base + "/paper/"}
      >{tr("Paper", "论文")}</a
    >
    <a onclick={() => (menuOpen = false)} href={base + "/learn/"}
      >{tr("Learn", "课程")}</a
    >
    <a onclick={() => (menuOpen = false)} href={base + "/benchmarks/"}
      >{tr("Benchmarks", "实验")}</a
    >
    <a onclick={() => (menuOpen = false)} href={base + "/docs/"}
      >{tr("Docs", "文档")}</a
    >
  </nav>
  <div class="counters">
    {#each counters as stat}
      {@const info =
        stat.value == null
          ? stat.description
          : stat.description + " · " + stat.value + " · " + stat.date}
      <a class={stat.id} href={stat.href} title={info} aria-label={info}>
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          aria-hidden="true"
          fill="none"
          stroke="currentColor"
          stroke-width="1.8"
          stroke-linejoin="round"
          stroke-linecap="round"
        >
          {#if stat.id === "stars"}
            <path
              d="m12 2 3 6.4 7 1-5 5 1.2 7-6.2-3.3-6.2 3.3 1.2-7-5-5 7-1Z"
            />
          {:else if stat.id === "crate"}
            <path
              d="m12 2 9 5v10l-9 5-9-5V7Z M3 7l9 5 9-5M12 12v10M7.5 4.5l9 5"
            />
          {:else}
            <path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" />
          {/if}
        </svg>
        <span>{stat.label}</span><b
          >{stat.value == null ? "—" : compact.format(stat.value)}</b
        >
      </a>
    {/each}
  </div>
  <button
    class="language"
    type="button"
    lang={locale.current === "en" ? "zh-CN" : "en"}
    onclick={() => locale.toggle()}
    >{locale.current === "en" ? "中文" : "English"}</button
  >
  <button
    class="menu-toggle"
    aria-expanded={menuOpen}
    aria-controls="project-nav"
    aria-label={tr("Menu", "菜单")}
    onclick={() => (menuOpen = !menuOpen)}
  >
    <svg
      width="20"
      height="20"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      stroke-width="1.6"
      aria-hidden="true"
      ><path
        d={menuOpen ? "M3 3l14 14M17 3 3 17" : "M1 4h18M1 10h18M1 16h18"}
      /></svg
    >
  </button>
</header>
<main>
  {@render children()}
  <footer>
    <div class="footer-signature">
      <svg class="footer-stars" viewBox="0 0 104 40" aria-hidden="true">
        <path
          d="M12 29 52 20 92 11"
          fill="none"
          stroke="currentColor"
          opacity=".45"
        />
        <path
          d="m12 21 2.5 5.5L20 29l-5.5 2.5L12 37l-2.5-5.5L4 29l5.5-2.5ZM52 10l3 7 7 3-7 3-3 7-3-7-7-3 7-3ZM92 3l2.5 5.5L100 11l-5.5 2.5L92 19l-2.5-5.5L84 11l5.5-2.5Z"
          fill="currentColor"
        />
      </svg>
      <span>ORION <span class="footer-astraeus">ASTRAEUS</span></span>
    </div>
    <div class="footer-info">
      <p class="footer-motto">{t("Navigate the vector universe.")}</p>
      <small>
        © 2026 Chan Chunhou ·
        <a href="https://github.com/ChanchunhouZEON/Orion/blob/pages/LICENSE"
          >{t("MIT License")}</a
        >
      </small>
    </div>
  </footer>
</main>

<style>
  .site-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    max-width: 1200px;
    width: calc(100% - 48px);
    margin: 22px auto 26px;
    background: #fff;
    border: 1px solid #d6e2ee;
    border-radius: 17px;
    box-shadow:
      0 5px 22px #142d5010,
      0 2px 5px #142d5008;
    padding: 12px 16px;
  }
  .brand {
    gap: 8px;
    font-size: 16px;
    letter-spacing: 2px;
  }
  .brand img {
    width: 38px;
    height: 38px;
  }
  .brand-sub {
    font-size: 9px;
  }
  nav,
  .counters,
  .counters a {
    display: flex;
    align-items: center;
  }
  nav {
    gap: clamp(14px, 1.9vw, 28px);
    font-size: 14px;
    font-weight: 550;
    color: #233c54;
    margin: auto;
  }
  nav a:hover {
    color: var(--blue);
  }
  .counters {
    gap: 7px;
  }
  .counters a,
  .language,
  .menu-toggle {
    border: 1px solid #dce5ef;
    border-radius: 8px;
    background: #f9fbfe;
    font-size: 12px;
    font-weight: 550;
    white-space: nowrap;
    color: #314964;
    padding: 0 10px;
    height: 35px;
    cursor: pointer;
  }
  .counters a {
    gap: 6px;
  }
  .counters b {
    font-variant-numeric: tabular-nums;
    font-weight: 650;
    color: #13273d;
  }
  .counters a:hover {
    border-color: #86b8db;
    background: #ecf6fe;
  }
  .stars svg {
    color: #ac6d08;
    fill: #ffe1a1;
  }
  .crate svg {
    color: #a55535;
  }
  .pypi svg {
    color: #007cae;
  }
  .language {
    color: white;
    background: #0c527b;
    border-color: #0c527b;
  }
  .language:hover {
    background: #0c3b60;
  }
  .menu-toggle {
    display: none;
  }
  @media (max-width: 1120px) {
    .site-bar {
      gap: 10px;
    }
    .menu-toggle {
      display: grid;
      place-items: center;
      padding: 0 7px;
    }
    .counters {
      margin-left: auto;
    }
    nav {
      display: none;
      order: 5;
      width: 100%;
      justify-content: space-evenly;
      flex-wrap: wrap;
      padding: 10px 0;
    }
    .expanded {
      flex-wrap: wrap;
    }
    .expanded nav {
      display: flex;
    }
  }
  @media (max-width: 720px) {
    .site-bar {
      width: calc(100% - 32px);
      padding: 10px 12px;
      margin: 15px auto 18px;
      flex-wrap: wrap;
      gap: 8px;
    }
    .language {
      margin-left: auto;
    }
    .counters {
      order: 6;
      display: none;
      justify-content: space-around;
      width: 100%;
      flex-wrap: wrap;
    }
    .expanded .counters {
      display: flex;
    }
    .counters a {
      padding: 0 7px;
    }
    nav {
      gap: 12px;
      font-size: 13px;
    }
  }
</style>
