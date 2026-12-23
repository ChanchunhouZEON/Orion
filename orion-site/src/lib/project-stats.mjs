// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readable } from "svelte/store";

// Counts may decrease. Compare collection times independently for each source.
export function mergeStats(previous, snapshot) {
  const next = { ...previous };
  for (const key of ["stars", "crate", "pypi"]) {
    const item = snapshot?.[key];
    if (!Number.isSafeInteger(item?.value) || item.value < 0) continue;
    const timestamp = Date.parse(item.updatedAt);
    if (!Number.isFinite(timestamp) || timestamp > Date.now() + 60000) continue;
    if (Date.parse(previous[key]?.updatedAt) >= timestamp) continue;
    next[key] = {
      value: item.value,
      updatedAt: item.updatedAt,
      date: new Date(timestamp).toISOString().slice(0, 10),
    };
  }
  return next;
}

// The first subscriber starts polling. Prerendering only reads the seed.
export function projectStats(
  seed,
  url,
  page = globalThis.document,
  request = fetch,
) {
  let snapshot = mergeStats({}, seed);
  return readable(snapshot, (set) => {
    if (!page) return;
    const controller = new AbortController();
    let pending = false;
    async function poll() {
      if (pending || page.hidden) return;
      pending = true;
      try {
        const response = await request(url, {
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(8000),
          ]),
          cache: "no-store",
        });
        if (!response.ok) return;
        const data = await response.json();
        if (controller.signal.aborted) return;
        snapshot = mergeStats(snapshot, data);
        set(snapshot);
      } catch {
        // Keep the last snapshot while offline and retry on the next tick.
      } finally {
        pending = false;
      }
    }
    poll();
    const timer = setInterval(poll, 600000);
    page.addEventListener("visibilitychange", poll);
    return () => {
      clearInterval(timer);
      controller.abort();
      page.removeEventListener("visibilitychange", poll);
    };
  });
}
