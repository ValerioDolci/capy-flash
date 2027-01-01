/** The fields of a GitHub release that the site shows. The title drops the version that release names start with. */
export function parseRelease(r) {
  const name = r.name ?? '';
  const at = name.indexOf(r.tag_name);
  const html = (r.body_html ?? '').replace(/(href|src)="\/(?!\/)/g, '$1="https://github.com/');
  return {
    tag: r.tag_name,
    title: (at < 0 ? name : name.slice(at + r.tag_name.length)).replace(/^[\s—–:-]+/, ''),
    date: r.published_at,
    url: r.html_url,
    author: r.author.login,
    html,
    markdown: r.body ?? '',
    people: mentions(html),
    files: r.assets.map((a) => ({ name: a.name, size: a.size, url: a.browser_download_url })),
  };
}

const AGENTS = new Set(['claude', 'codex', 'copilot', 'dependabot', 'cursoragent']);

/** The GitHub handles linked in a release note, without repetitions and without agents. */
export function mentions(html) {
  const found = new Map();
  for (const [, login] of html.matchAll(/<a [^>]*href="https:\/\/github\.com\/[\w-]+"[^>]*>@([\w-]+)<\/a>/g)) {
    const key = login.toLowerCase();
    if (!found.has(key) && !AGENTS.has(key)) found.set(key, login);
  }
  return [...found.values()];
}

/** Everyone the notes mention, with the releases that do it. Releases go from the newest to the oldest. */
export function contributors(releases) {
  const people = new Map();
  for (const r of releases) {
    for (const login of r.people) {
      const key = login.toLowerCase();
      if (!people.has(key)) people.set(key, { login, tags: [] });
      people.get(key).tags.push(r.tag);
    }
  }
  return [...people.values()].sort((a, b) => b.tags.length - a.tags.length);
}

/** Gives every section heading an anchor and returns the list of them. First-level headings become second-level: the page has its own. */
export function outline(html) {
  const sections = [];
  const out = html.replace(/<(\/?)h1\b/g, '<$1h2').replace(/<h2([^>]*)>([\s\S]*?)<\/h2>/g, (_, attrs, inner) => {
    const id = `s${sections.length + 1}`;
    sections.push({ id, html: inner.replace(/<[^>]+>/g, '').trim() });
    return `<h2 id="${id}"${attrs.replace(/\sid="[^"]*"/, '')}>${inner}</h2>`;
  });
  return { html: out, sections };
}

/** Groups releases by major.minor, keeping their order. */
export function byLine(releases) {
  const groups = new Map();
  for (const r of releases) {
    const line = r.tag.split('.').slice(0, 2).join('.');
    groups.set(line, [...(groups.get(line) ?? []), r]);
  }
  return [...groups];
}
