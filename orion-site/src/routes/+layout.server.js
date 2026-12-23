// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import { readFile } from "node:fs/promises";

export async function load() {
  try {
    return {
      stats: JSON.parse(
        await readFile("public/data/project-stats.json", "utf8"),
      ),
    };
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    return { stats: {} };
  }
}
