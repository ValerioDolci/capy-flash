import assert from 'node:assert/strict';
import { test } from 'node:test';
import { guide, inline } from '../src/lib/markdown.js';
import { homeGraph, jsonLd, releaseGraph, summary } from '../src/lib/seo.js';
import { releaseCover } from '../src/lib/cover.js';
import { MODELS, commands } from '../src/lib/models.js';
import { LANGS } from '../src/i18n/index.js';

const url = (path = '') => `https://example.org/base/${path}`;
const release = { tag: 'v2.0.0', title: '', date: '2026-02-01T00:00:00Z', url: 'https://example.org/r', author: 'ann', html: '<p>One</p>', markdown: 'One' };

test('structured data cannot close its script element', () => {
  const out = jsonLd([{ name: '</script><b>' }]);
  assert.ok(!out.includes('<'));
  assert.equal(JSON.parse(out)['@graph'][0].name, '</script><b>');
});

test('a summary is the first paragraph as plain text', () => assert.equal(summary('<h2>T</h2><p>A <code>b</code> &amp; c</p><p>d</p>'), 'A b & c'));
test('a long summary ends at a word, within the limit', () => {
  const text = 'word '.repeat(80).trim();
  const out = summary(`<p>${text}</p>`, 50);
  assert.ok(out.length <= 50);
  assert.match(out, /^(word )*word…$/);
});
test('no paragraph, no summary', () => assert.equal(summary(''), ''));

const ids = (graph) => new Set(graph.map((n) => n['@id']).filter(Boolean));
const refs = (v) => Array.isArray(v) ? v.flatMap(refs) : v && typeof v === 'object'
  ? (Object.keys(v).length === 1 && v['@id'] ? [v['@id']] : Object.values(v).flatMap(refs)) : [];
for (const [code, { t, html }] of Object.entries(LANGS)) {
  const graph = homeGraph({ t, html, url, path: code === 'en' ? '' : `${code}/`, latest: release });
  test(`${code}: every reference in the graph resolves`, () => { for (const r of refs(graph)) assert.ok(ids(graph).has(r), r); });
  test(`${code}: every question on the page is in the graph`, () =>
    assert.deepEqual(graph.find((n) => n['@type'] === 'FAQPage').mainEntity.map((q) => q.name), t.faq.items.map(([q]) => q)));
  test(`${code}: the text version has every model with its install command, and no markup`, () => {
    const text = guide({ t, html, url, releases: [release] });
    for (const m of MODELS) for (const part of [m.weights, commands(m).install]) assert.ok(text.includes(part), part);
    assert.doesNotMatch(text, /<\/?(code|a|p)\b/);
  });
}
test('breadcrumbs are numbered from one and end at the release', () => {
  const list = releaseGraph({ r: release, url, description: 'd' }).find((n) => n['@type'] === 'BreadcrumbList').itemListElement;
  assert.deepEqual(list.map((x) => x.position), list.map((_, i) => i + 1));
  assert.ok(list.at(-1).item.includes(release.tag));
});
test('inline code becomes markdown', () => assert.equal(inline('a <code>b --c</code> d'), 'a `b --c` d'));

for (let month = 0; month < 12; month++) {
  const date = new Date(Date.UTC(2027, month, 28)).toISOString();
  test(`a cover can write the date of month ${month + 1}`, () => assert.match(releaseCover('v10.23.4-rc1', date), /^<svg/));
}
test('a longer version is drawn smaller, so that it fits', () => {
  const largest = (tag) => Math.max(...[...releaseCover(tag, '2027-01-01T00:00:00Z').matchAll(/scale\(([\d.]+)/g)].map((m) => Number(m[1])));
  assert.ok(largest('v10.23.45') < largest('v1.0.0'));
});
