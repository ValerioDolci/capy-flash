import assert from "node:assert/strict";
import { test } from "node:test";
import { languages, resolveLanguage, t } from "../web/i18n.js";

test("an explicit language overrides the browser", () => {
  for (const id of languages.keys()) assert.equal(resolveLanguage(id, "fr-FR"), id);
});

test("automatic selection respects regions, Chinese scripts and English fallback", () => {
  for (const [locale, expected] of [
    ["es-MX", "es"], ["es-ES", "es"], ["it-CH", "it"], ["fr-FR", "en"],
    ["zh", "zh-Hans"], ["zh-CN", "zh-Hans"], ["zh-SG", "zh-Hans"], ["zh-Hans-TW", "zh-Hans"],
    ["zh-Hant-CN", "en"], ["zh-TW", "en"], ["zh-HK", "en"],
  ]) assert.equal(resolveLanguage("auto", locale), expected, locale);
  assert.equal(resolveLanguage("unknown", "it-IT"), "it");
});

const variables = (text) => (text.match(/\{\w+\}/g) || []).sort();
const english = languages.get("en").strings;
for (const [id, { strings }] of languages) {
  test(id + " has a complete translation with matching placeholders", () => {
    assert.deepEqual(Object.keys(strings).sort(), Object.keys(english).sort());
    for (const [key, text] of Object.entries(strings)) {
      assert.ok(text.trim(), key);
      assert.deepEqual(variables(text), variables(english[key]), key);
    }
  });
}

test("a server name that resembles a placeholder stays literal", () => {
  const name = "server-{n}";
  assert.ok(t("su_found_text", { url: name, n: 2 }).includes(name));
});
