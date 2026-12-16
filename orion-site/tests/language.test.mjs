// Copyright (c) Chanchunhou. All rights reserved.
// Licensed under the MIT License.
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync, globSync } from "node:fs";
import { resolveLanguage } from "../src/app/language.mjs";

test("links override preference, then fall back to the host default", () => {
  const resolve = (url, stored) => resolveLanguage(new URL(url), stored);
  assert.equal(resolve("https://example.org/Orion/"), "en");
  assert.equal(resolve("https://cn.example.org/"), "zh-CN");
  assert.equal(resolve("https://cn.example.org/?lang=en", "zh-CN"), "en");
  assert.equal(resolve("https://example.org/?lang=zh#atlas", "en"), "zh-CN");
  assert.equal(resolve("https://example.org/?lang=zh-CN"), "zh-CN");
  assert.equal(resolve("https://example.org/?lang=unknown", "zh-CN"), "zh-CN");
  assert.equal(resolve("https://cn.example.org/", "en"), "en");
});

test("Chinese catalog covers inline messages and every measurement protocol", () => {
  const messages = JSON.parse(readFileSync("src/app/zh-CN.json"));
  for (const file of globSync("src/**/*.svelte")) {
    for (const [, key] of readFileSync(file, "utf8").matchAll(
      /\bt\(\s*"([^"]+)"\s*,?\s*\)/g,
    )) {
      assert.ok(messages[key], file + ": " + key);
    }
  }
  const catalog = JSON.parse(readFileSync("public/data/catalog.json"));
  for (const { protocol, label } of Object.values(catalog.studies)) {
    assert.ok(messages[protocol] && messages[label], label);
  }
});
