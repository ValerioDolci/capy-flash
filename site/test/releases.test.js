import assert from 'node:assert/strict';
import { test } from 'node:test';
import { byLine, contributors, mentions, outline, parseRelease } from '../src/lib/releases.js';

const release = (over) => ({ tag_name: 'v1.2.3', name: 'thing v1.2.3', published_at: '2026-01-02T00:00:00Z', html_url: 'u', body_html: '<p>x</p>', author: { login: 'a' }, assets: [], ...over });

test('a title that only repeats the version is dropped', () => assert.equal(parseRelease(release()).title, ''));
test('the title is what follows the version', () => assert.equal(parseRelease(release({ name: 'thing v1.2.3 — One — two' })).title, 'One — two'));
test('a release without a name or a body still parses', () => {
  const r = parseRelease(release({ name: null, body_html: null, body: null }));
  assert.deepEqual([r.title, r.html, r.markdown], ['', '', '']);
});

test('links that GitHub leaves relative go to GitHub, the others stay', () => assert.equal(
  parseRelease(release({ body_html: '<a href="/o/r/blob/v1/a.md">a</a><a href="#x">b</a><a href="https://e.org/">c</a>' })).html,
  '<a href="https://github.com/o/r/blob/v1/a.md">a</a><a href="#x">b</a><a href="https://e.org/">c</a>'));

test('every section gets its own anchor, even with equal titles', () => {
  const { html, sections } = outline('<h2>A <code>b</code> &amp; c</h2><p>1</p><h2 dir="auto">A <code>b</code> &amp; c</h2>');
  assert.equal(new Set(sections.map((s) => s.id)).size, 2);
  for (const s of sections) assert.ok(html.includes(`id="${s.id}"`));
  assert.equal(sections[0].html, 'A b &amp; c');
});
test('the page keeps the only first-level heading', () => {
  const { html, sections } = outline('<h1 dir="auto">A</h1><h2>B</h2>');
  assert.doesNotMatch(html, /<\/?h1/);
  assert.deepEqual(sections.map((s) => s.html), ['A', 'B']);
});
test('text without sections is left alone', () => assert.deepEqual(outline('<p>x</p>'), { html: '<p>x</p>', sections: [] }));

test('versions are grouped by minor line, in the given order', () => {
  const groups = byLine(['v0.10.1', 'v0.10.0', 'v0.9.0'].map((tag) => ({ tag })));
  assert.deepEqual(groups.map(([line, rs]) => [line, rs.length]), [['v0.10', 2], ['v0.9', 1]]);
});

const at = (login) => `<a href="https://github.com/${login}">@${login}</a>`;
test('mentions are the linked handles, once each', () =>
  assert.deepEqual(mentions(`<p>${at('ann')} and ${at('bob-2')}, ${at('Ann')}, <code>@static</code>, <a href="x">a@b.c</a></p>`), ['ann', 'bob-2']));
test('agents are not contributors', () => assert.deepEqual(mentions(at('claude') + at('Copilot') + at('ann')), ['ann']));
test('contributors are sorted by releases, then by the latest one', () => {
  const people = contributors([
    { tag: 'v3', people: ['new', 'Ann'] },
    { tag: 'v2', people: ['ann', 'old'] },
  ]);
  assert.deepEqual(people, [{ login: 'Ann', tags: ['v3', 'v2'] }, { login: 'new', tags: ['v3'] }, { login: 'old', tags: ['v2'] }]);
});
