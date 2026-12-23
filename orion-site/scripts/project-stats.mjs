// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readFile, writeFile } from "node:fs/promises";

import { refresh } from "../worker/sources.mjs";
import { mergeStats } from "../src/lib/project-stats.mjs";

const path = new URL("../public/data/project-stats.json", import.meta.url);
let previous = {};
try {
  previous = mergeStats({}, JSON.parse(await readFile(path, "utf8")));
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}

// Seed prerendered pages from the same snapshot that subscribers receive.
if (
  process.env.GITHUB_ACTIONS === "true" ||
  process.argv.includes("--refresh")
) {
  if (process.env.VITE_STATS_URL) {
    try {
      const response = await fetch(process.env.VITE_STATS_URL, {
        signal: AbortSignal.timeout(7000),
      });
      if (response.ok) previous = mergeStats(previous, await response.json());
    } catch (error) {
      console.warn("Stats service unreachable", error.message);
    }
  }
  const next = await refresh(
    previous,
    fetch,
    new Date(),
    process.argv.includes("--refresh"),
  );
  await writeFile(path, JSON.stringify(next, null, 2) + "\n");
}
