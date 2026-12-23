// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import test from "node:test";
import assert from "node:assert/strict";
import { refresh } from "../scripts/project-stats.mjs";

test("counters use repository stars, total crate downloads and monthly PyPI downloads", async () => {
  const result = await refresh({}, async (url) =>
    Response.json(
      url.includes("github")
        ? { stargazers_count: 0 }
        : url.includes("crates.io")
          ? { crate: { downloads: 210, recent_downloads: 72 } }
          : { data: { last_month: 81, last_week: 17 } },
    ),
  );
  assert.deepEqual(
    [result.stars.value, result.crate.value, result.pypi.value],
    [0, 210, 81],
  );
});

test("unavailable counts retain their own snapshot and date", async () => {
  const cached = {
    stars: { value: 18, date: "2026-01-01" },
    pypi: { value: 7, date: "2026-02-01" },
  };
  const result = await refresh(cached, async (url) =>
    url.includes("github")
      ? new Response("", { status: 429 })
      : Response.json({ crate: { downloads: 12 }, data: { last_month: -1 } }),
  );
  assert.equal(result.crate.value, 12);
  assert.deepEqual(result.pypi, cached.pypi);
  assert.deepEqual(result.stars, cached.stars);
});
