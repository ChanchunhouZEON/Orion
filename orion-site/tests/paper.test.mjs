// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const report = read("../src/content/report.html");

test("the HTML report includes the full text, appendices and bibliography", () => {
  assert.equal(report.match(/<section id="sec:/g)?.length, 9);
  assert.equal(report.match(/<section id="app:/g)?.length, 16);
  assert.equal(report.match(/<figure id="fig:/g)?.length, 17);
  assert.equal(report.match(/<table>/g)?.length, 24);
  assert.match(report, /id="alg:fullsearch"/);
  assert.equal(report.match(/<li id="ref-/g)?.length, 46);
  assert.ok(report.match(/<math\b/g)?.length > 1200);
  assert.doesNotMatch(report, /ZZ[A-Z]+ZZ|<iframe|<embed/);
});

test("cross-references resolve uniquely and the figures are local", () => {
  const ids = [...report.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
  const targets = new Set(ids);
  assert.equal(targets.size, ids.length);
  for (const [, id] of report.matchAll(/href="#([^"]+)"/g))
    assert.ok(targets.has(id), id);
  const images = [...report.matchAll(/src="FIGROOT\/([\w.-]+\.svg)"/g)];
  assert.equal(images.length, 32);
  for (const [, name] of images) {
    const svg = read("../public/paper/figures/" + name);
    assert.match(svg, /<svg [^>]*viewBox="/);
    assert.match(svg, /<path /);
    assert.doesNotMatch(svg, /<(?:script|image|foreignObject)\b|href="(?!#)/i);
  }
  assert.ok(images.some(([, name]) => name === "orion_pipeline.svg"));
});

test("the website README shares the downloadable citation", () => {
  const bib = read("../public/paper/orion.bib").trim();
  assert.ok(read("../../README.md").includes(bib));
});

test("the report uses the same recall floor and P50 selection as the latency explorer", () => {
  const data = JSON.parse(read("../public/data/request-latency.json"));
  const engines = ["orion", "parlayann", "diskann", "hnswlib"];
  const rows = (suffix) => {
    const figure = report
      .split('<figure id="tab:tail' + suffix + '">')[1]
      .split("</figure>")[0];
    return [...figure.matchAll(/<tr><td>(.*?)<\/tr>/g)].map(([, row]) =>
      row.split("</td><td>").map((cell) => cell.replace(/<[^>]+>/g, "")),
    );
  };
  // Allow either tie direction at half a tenth of a microsecond.
  const checkLatency = (cell, us) => {
    assert.match(cell, /^\d+\.\d$/);
    assert.ok(
      Math.abs(Math.round(Number(cell) * 1000) - Math.round(us * 1000)) <= 50,
    );
  };
  for (const c of [1, 8]) {
    const appendix = rows(c);
    const summary = rows("");
    for (const [d, name] of Object.entries(data.datasets)) {
      const row = summary.shift();
      assert.equal(row[0], name);
      for (const [index, engine] of engines.entries()) {
        const p = data.points
          .filter(
            (p) =>
              p.dataset === d &&
              p.engine === engine &&
              p.concurrency === c &&
              p.recall >= 0.95,
          )
          .sort((a, b) => a.p50_us - b.p50_us || a.effort - b.effort)[0];
        if (c === 8) {
          if (p) checkLatency(row[index + 1], p.p99_us);
          else assert.equal(row[index + 1], "–");
        }
        if (!p) continue;
        const cells = appendix.shift();
        assert.deepEqual(cells.slice(0, 5), [
          index === 0 ? name : "",
          ["Orion", "ParlayANN", "Vamana", "hnswlib"][index],
          String(p.effort),
          p.recall.toFixed(5),
          String(p.requests),
        ]);
        [p.p50_us, p.p95_us, p.p99_us].forEach((us, i) =>
          checkLatency(cells[i + 5], us),
        );
      }
    }
    assert.equal(appendix.length, 0);
  }
});

test("the P99 discussion links to both appendix figures and the interactive charts", () => {
  const section = report.split('id="sec:tail"')[1].split('id="tab:tail"')[0];
  for (const href of [
    "#app:latency",
    "#fig:latency1",
    "#fig:latency8",
    "https://orion-ann.com/benchmarks/#latency",
  ]) {
    assert.ok(section.includes('href="' + href + '"'), href);
  }
});
