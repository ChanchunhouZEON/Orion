// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readFileSync } from "node:fs";

export function load() {
  return { bib: readFileSync("public/paper/orion.bib", "utf8") };
}
