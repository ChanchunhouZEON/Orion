// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
import adapter from "@sveltejs/adapter-static";
export default {
  kit: {
    adapter: adapter({ pages: "dist", assets: "dist" }),
    files: { assets: "public" },
    paths: { base: process.env.SITE_BASE || "", relative: false },
  },
};
