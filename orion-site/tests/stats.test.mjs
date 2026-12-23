// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import test from "node:test";
import assert from "node:assert/strict";
import { refresh } from "../worker/sources.mjs";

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

import worker from "../worker/index.mjs";
import { projectStats } from "../src/lib/project-stats.mjs";
import { setImmediate as tick } from "node:timers/promises";

test("scheduled updates respect each source's age and manual runs bypass it", async () => {
  const start = new Date("2025-01-01T00:17:00Z");
  const calls = [];
  const fetcher = async (url) => {
    calls.push(new URL(url).hostname);
    return Response.json({
      stargazers_count: 3,
      crate: { downloads: 10 },
      data: { last_month: 4 },
    });
  };
  const previous = await refresh({}, fetcher, start, false);
  for (const [hours, expected] of [
    [0, 0],
    [1, 1],
    [6, 2],
    [24, 3],
  ]) {
    calls.length = 0;
    await refresh(previous, fetcher, new Date(+start + hours * 3600000), false);
    assert.equal(calls.length, expected);
  }
  calls.length = 0;
  await refresh(previous, fetcher, start, true);
  assert.equal(calls.length, 3);
});

test("public reads never trigger upstream work and missing credentials fail closed", async () => {
  let reads = 0;
  const env = {
    STATS: {
      get: async () => {
        reads++;
        return null;
      },
    },
  };
  const url = "https://example.org/v1/stats";
  const post = new Request(url + "/refresh", { method: "POST" });
  assert.equal((await worker.fetch(post, env)).status, 401);
  assert.equal(
    (await worker.fetch(post, { ...env, REFRESH_TOKEN: "test" })).status,
    401,
  );
  assert.equal(reads, 0);
  const response = await worker.fetch(new Request(url), env);
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("Access-Control-Allow-Origin"), "*");
  assert.equal(reads, 1);
});

test("visible subscribers share one request, accept decreases, reject stale responses and stop on unsubscribe", async () => {
  const page = new EventTarget();
  const visible = () => page.dispatchEvent(new Event("visibilitychange"));
  let calls = 0,
    signal;
  const count = (value, day) => ({
    value,
    updatedAt: "2025-01-0" + day + "T01:00:00Z",
  });
  const stats = projectStats(
    { stars: count(10, 1) },
    "/stats",
    page,
    async (_, options) => {
      signal = options.signal;
      calls++;
      return Response.json({ stars: calls === 1 ? count(0, 3) : count(5, 2) });
    },
  );
  let latest;
  const stop = stats.subscribe((value) => (latest = value));
  const second = stats.subscribe(() => {});
  visible();
  await tick();
  assert.equal(calls, 1);
  assert.equal(latest.stars.value, 0);
  second();
  page.hidden = true;
  visible();
  assert.equal(calls, 1);
  page.hidden = false;
  visible();
  await tick();
  assert.equal(calls, 2);
  assert.equal(latest.stars.value, 0);
  stop();
  assert.equal(signal.aborted, true);
  visible();
  assert.equal(calls, 2);
});

test("GitHub fallback accepts only exact star counts", async () => {
  for (const [message, expected] of [
    ["16", 16],
    ["1.2k", undefined],
    ["unknown", undefined],
  ]) {
    const result = await refresh({}, async (url) =>
      url.startsWith("https://img.shields.io/")
        ? Response.json({ message })
        : new Response(null, { status: 429 }),
    );
    assert.equal(result.stars?.value, expected);
  }
});
