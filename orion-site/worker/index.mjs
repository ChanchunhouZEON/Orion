// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { refresh } from "./sources.mjs";

const key = "project:v1";

async function read(env) {
  return (await env.STATS.get(key, "json")) ?? {};
}

async function update(env, force, now) {
  const previous = await read(env);
  const next = await refresh(previous, fetch, now, force);
  if (JSON.stringify(next) !== JSON.stringify(previous))
    await env.STATS.put(key, JSON.stringify(next));
  return next;
}

const encoder = new TextEncoder();
async function digest(text) {
  return crypto.subtle.digest("SHA-256", encoder.encode(text));
}

async function authorized(request, secret) {
  if (!secret) return false;
  const header = request.headers.get("Authorization");
  if (!header) return false;
  return crypto.subtle.timingSafeEqual(
    await digest(header),
    await digest("Bearer " + secret),
  );
}

export default {
  async scheduled(event, env) {
    await update(env, false, new Date(event.scheduledTime));
  },

  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (request.method === "GET" && path === "/v1/stats") {
      const stats = await read(env);
      return Response.json(stats, {
        status: Object.keys(stats).length ? 200 : 503,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Cache-Control": "no-store",
        },
      });
    }
    if (request.method === "POST" && path === "/v1/stats/refresh") {
      if (!(await authorized(request, env.REFRESH_TOKEN)))
        return new Response(null, { status: 401 });
      const now = new Date();
      const stats = await update(env, true, now);
      const updated = Object.keys(stats).filter(
        (k) => stats[k].updatedAt === now.toISOString(),
      );
      return Response.json(
        { updated, stats },
        { status: updated.length ? 200 : 502 },
      );
    }
    return new Response(null, { status: 404 });
  },
};
