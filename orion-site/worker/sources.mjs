// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.

const hours = { stars: 1, crate: 6, pypi: 24 };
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

async function count(request, url, read) {
  const response = await request(url, {
    headers: {
      "User-Agent": "Orion website (https://github.com/ChanchunhouZEON/Orion)",
    },
    signal: AbortSignal.timeout(7000),
  });
  if (!response.ok) throw new Error(String(response.status));
  const value = read(await response.json());
  if (!Number.isSafeInteger(value) || value < 0)
    throw new Error("Invalid count");
  return value;
}

// Each source can be unavailable independently. Keep the date of any stale count.
export async function refresh(
  previous,
  request = fetch,
  now = new Date(),
  force = true,
) {
  const next = { ...previous };
  await Promise.all(
    Object.entries(sources).map(async ([key, [url, read]]) => {
      const age = now.getTime() - Date.parse(previous[key]?.updatedAt);
      if (!force && age >= 0 && age < hours[key] * 3600000) return;
      try {
        const value = await count(request, url, read).catch((error) => {
          if (key !== "stars") throw error;
          // Public GitHub API quotas can be shared by many edge clients.
          return count(
            request,
            "https://img.shields.io/github/stars/ChanchunhouZEON/Orion.json",
            ({ message }) =>
              typeof message === "string" && /^\d+$/.test(message)
                ? Number(message)
                : NaN,
          );
        });
        next[key] = {
          value,
          date: now.toISOString().slice(0, 10),
          updatedAt: now.toISOString(),
        };
      } catch (error) {
        console.warn("Keeping stored " + key + " count:", error.message);
      }
    }),
  );
  return next;
}
