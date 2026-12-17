// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { test } from "node:test";
import assert from "node:assert/strict";
import { prune } from "../src/lib/pruning.mjs";
import { readFileSync, statSync } from "node:fs";
test("pruning agrees with the episode and includes equality", () => {
  assert.deepEqual(prune(1.5, 1.2), { ac: 2.5, discard: true });
  assert.equal(prune(1.5, 2).discard, false);
  assert.equal(prune(1.5, 2.5 / 1.5).discard, true);
});
test("each lesson includes captions, a poster, video and transcript", () => {
  for (const id of ["ep01", "ep02"]) {
    for (const ext of ["jpg", "mp4"])
      assert.ok(statSync("public/learn/" + id + "." + ext).size > 10000);
    assert.match(
      readFileSync("public/learn/" + id + ".vtt", "utf8"),
      /^WEBVTT/,
    );
    assert.ok(readFileSync("src/content/" + id + ".txt", "utf8").length > 500);
  }
});
