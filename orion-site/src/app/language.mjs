// Copyright (c) Chanchunhou. All rights reserved.
// Licensed under the MIT License.
export function resolveLanguage(url, preference) {
  const requested = url.searchParams.get("lang")?.toLowerCase();
  if (requested === "zh" || requested === "zh-cn") return "zh-CN";
  if (requested === "en") return "en";
  if (preference === "en" || preference === "zh-CN") return preference;
  return url.hostname.startsWith("cn.") ? "zh-CN" : "en";
}
