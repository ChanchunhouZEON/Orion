// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readFileSync } from "node:fs";
import { bestMeasured, defaultOrion } from "../model/selection.mjs";
import type { Dataset } from "../types";
export function load() {
  return {
    panel: ["sift", "gist", "wiki_ada_1M", "sift1b"].map((id) => {
      const d: Dataset = JSON.parse(
        readFileSync("public/data/" + id + ".json", "utf8"),
      );
      const curves = [
        { engine: "orion", points: defaultOrion(d) },
        ...d.baselines.filter((b) =>
          ["hnsw", "diskann", "faiss_hnsw_sq"].includes(b.engine),
        ),
      ];
      return {
        label: d.label,
        hardware: d.hardware,
        rows: curves
          .map((c) => ({ engine: c.engine, p: bestMeasured(c.points, 0.95) }))
          .filter((c) => c.p),
      };
    }),
  };
}
