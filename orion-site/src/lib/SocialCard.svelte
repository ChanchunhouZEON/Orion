<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  let {
    page,
    title,
    description,
    alt,
  }: {
    page: "home" | "paper";
    title: string;
    description: string;
    alt: string;
  } = $props();

  // Social crawlers need public, absolute URLs in the prerendered HTML.
  const origin = "https://orion-ann.com";
  const url = $derived(page === "home" ? origin + "/" : origin + "/paper/");
  const image = $derived(origin + "/social/" + page + ".png");
</script>

<svelte:head>
  <link rel="canonical" href={url} />
  <meta name="description" content={description} />
  <meta property="og:site_name" content="Orion Astraeus" />
  <meta property="og:type" content={page === "paper" ? "article" : "website"} />
  <meta property="og:url" content={url} />
  <meta property="og:title" content={title} />
  <meta property="og:description" content={description} />
  <meta property="og:image" content={image} />
  <meta property="og:image:type" content="image/png" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content={alt} />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content={title} />
  <meta name="twitter:description" content={description} />
  <meta name="twitter:image" content={image} />
  <meta name="twitter:image:alt" content={alt} />
</svelte:head>
