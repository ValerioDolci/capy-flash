import { LANGS } from '../i18n/index.js';
import { allReleases, url, xml } from '../lib/site.js';

const home = (code) => url(code === 'en' ? '' : `${code}/`);
const alternates = [...Object.entries(LANGS).map(([code, l]) => [l.html, home(code)]), ['x-default', home('en')]]
  .map(([lang, href]) => `<xhtml:link rel="alternate" hreflang="${lang}" href="${href}"/>`).join('');

// Only canonical addresses: the notes are in English, so the other languages of a release page are left out.
export async function GET() {
  const releases = await allReleases();
  const pages = [
    ...Object.keys(LANGS).map((code) => [home(code), releases[0].date, alternates]),
    ...releases.map((r) => [url(`releases/${r.tag}/`), r.date, '']),
  ];
  return xml(`<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${pages.map(([loc, date, links]) => `<url><loc>${loc}</loc><lastmod>${date}</lastmod>${links}</url>`).join('\n')}
</urlset>
`);
}
