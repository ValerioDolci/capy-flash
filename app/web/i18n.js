import { setLocale } from "./util.js";
import en from "./locale-en.js";
import es from "./locale-es.js";
import it from "./locale-it.js";
import zhHans from "./locale-zh-Hans.js";

export const languages = new Map([
  ["en", { name: "English", strings: en }],
  ["es", { name: "Español", strings: es }],
  ["it", { name: "Italiano", strings: it }],
  ["zh-Hans", { name: "简体中文", strings: zhHans }],
]);

export function resolveLanguage(setting, browser) {
  if (languages.has(setting)) return setting;
  const locale = new Intl.Locale(browser || "en");
  // An explicit script takes precedence over the region, including zh-Hant-CN.
  if (locale.language === "zh" && locale.maximize().script === "Hans") return "zh-Hans";
  return languages.has(locale.language) ? locale.language : "en";
}

let strings = en;

export function t(key, vars) {
  const text = strings[key] ?? en[key] ?? key;
  if (!vars) return text;
  return text.replace(/\{(\w+)\}/g, (token, name) => Object.hasOwn(vars, name) ? vars[name] : token);
}

export const has = (key) => Object.hasOwn(en, key);
export const units = () => ({ s: t("u_s"), min: t("u_min"), h: t("u_h") });

export function applyLanguage(setting) {
  const lang = resolveLanguage(setting, navigator.language);
  strings = languages.get(lang).strings;
  document.documentElement.lang = lang;
  setLocale(lang);
  document.querySelectorAll("[data-i18n]").forEach((e) => { e.textContent = t(e.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((e) => { e.placeholder = t(e.dataset.i18nPlaceholder); });
  document.querySelectorAll("[data-i18n-aria]").forEach((e) => { e.setAttribute("aria-label", t(e.dataset.i18nAria)); });
  document.querySelectorAll("[data-i18n-title]").forEach((e) => { e.title = t(e.dataset.i18nTitle); });
}
