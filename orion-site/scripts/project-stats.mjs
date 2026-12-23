// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readFile, writeFile } from "node:fs/promises";

const sources = {
  stars: [
    "https://api.github.com/repos/ChanchunhouZEON/Orion",
    (data) => data.stargazers_count,
  ],
  crate: [
    "https://crates.io/api/v1/crates/orion-ann",
    (data) => data.crate.downloads,
  ],
  pypi: [
    "https://pypistats.org/api/packages/orion-ann/recent",
    (data) => data.data.last_month,
  ],
};

// Each source can be unavailable independently. Keep the date of any stale count.
export async function refresh(previous, request = fetch) {
  const next = { ...previous };
  await Promise.all(
    Object.entries(sources).map(async ([key, [url, read]]) => {
      try {
        const response = await request(url, {
          headers: {
            "User-Agent":
              "Orion website (https://github.com/ChanchunhouZEON/Orion)",
          },
          signal: AbortSignal.timeout(7000),
        });
        if (!response.ok) throw new Error(String(response.status));
        const value = read(await response.json());
        if (!Number.isSafeInteger(value) || value < 0)
          throw new Error("Invalid count");
        next[key] = { value, date: new Date().toISOString().slice(0, 10) };
      } catch (error) {
        console.warn("Keeping stored " + key + " count:", error.message);
      }
    }),
  );
  return next;
}

if (
  import.meta.main &&
  (process.env.GITHUB_ACTIONS === "true" || process.argv.includes("--refresh"))
) {
  const path = new URL("../src/content/project-stats.json", import.meta.url);
  const previous = JSON.parse(await readFile(path, "utf8"));
  await writeFile(
    path,
    JSON.stringify(await refresh(previous), null, 2) + "\n",
  );
}
