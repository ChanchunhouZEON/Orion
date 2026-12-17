// Copyright (c) Chanchunhou. All rights reserved.
// Licensed under the MIT License.
import { defineConfig } from "vite";
import { sveltekit } from "@sveltejs/kit/vite";
import tailwindcss from "@tailwindcss/vite";
export default defineConfig({
  plugins: [sveltekit(), tailwindcss()],
  server: { port: 8079, strictPort: true },
});
