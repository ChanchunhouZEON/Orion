// Copyright (c) Chanchunhou. All rights reserved.
// Licensed under the MIT License.
import { replaceState } from "$app/navigation";
import { page } from "$app/state";
import messages from "./zh-CN.json";
import { resolveLanguage } from "./language.mjs";

export const chineseName = messages["Simplified Chinese"];
const key = "orion.language";
function initialLanguage() {
  if (typeof window === "undefined") return "en";
  let preference;
  try {
    preference = localStorage.getItem(key);
  } catch {
    /* Storage may be disabled. */
  }
  return resolveLanguage(new URL(location.href), preference);
}

export const locale = {
  get current() {
    return language;
  },
  init() {
    language = initialLanguage();
    try {
      localStorage.setItem(key, language);
    } catch {
      /* Storage is optional. */
    }
  },
  toggle() {
    language = language === "en" ? "zh-CN" : "en";
    if (typeof window === "undefined") return;
    const url = new URL(location.href);
    url.searchParams.set("lang", language);
    replaceState(url, page.state);
    try {
      localStorage.setItem(key, language);
    } catch {
      /* The URL still records the choice. */
    }
  },
};
let language = $state("en");
export const tr = (en: string, zh: string) => (language === "en" ? en : zh);

export function t(message: string): string {
  if (language === "en") return message;
  if (Object.hasOwn(messages, message))
    return messages[message as keyof typeof messages];
  if (message.includes(" → ")) return message.split(" → ").map(t).join(" → ");
  return message;
}
