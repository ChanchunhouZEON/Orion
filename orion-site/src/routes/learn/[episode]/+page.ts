// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import one from "../../../content/ep01.txt?raw";
import two from "../../../content/ep02.txt?raw";
import { error } from "@sveltejs/kit";
export const entries = () => [{ episode: "ep01" }, { episode: "ep02" }];
export function load({ params }: { params: { episode: string } }) {
  const id = params.episode;
  if (id !== "ep01" && id !== "ep02") error(404);
  return { id, lines: (id === "ep01" ? one : two).trim().split(/\n\n+/) };
}
