import { COLLECTION, ORIGIN, REPO } from './models.js';

const ENTITIES = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'" };

/** The first paragraph of a release note as plain text, cut at a word. */
export function summary(html, max = 155) {
  const first = html.match(/<p\b[^>]*>([\s\S]*?)<\/p>/)?.[1] ?? '';
  const text = first.replace(/<[^>]+>/g, '').replace(/&(?:amp|lt|gt|quot|#39);/g, (e) => ENTITIES[e]).replace(/\s+/g, ' ').trim();
  return text.length <= max ? text : `${text.slice(0, max).replace(/\W*\s\S*$/, '')}…`;
}

/** JSON-LD for a script element: the escape keeps a closing tag in the data from ending it. */
export const jsonLd = (graph) => JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }).replace(/</g, '\\u003c');

const person = (login) => ({ '@type': 'Person', name: login, url: `https://github.com/${login}` });

export function homeGraph({ t, html, url, path, latest }) {
  const page = url(path);
  return [
    { '@type': 'WebSite', '@id': url('#website'), url: url(), name: 'capy-flash', about: { '@id': url('#software') } },
    {
      '@type': 'WebPage', '@id': `${page}#page`, url: page, name: t.title, description: t.description, inLanguage: html,
      isPartOf: { '@id': url('#website') }, mainEntity: { '@id': url('#software') }, dateModified: latest.date,
    },
    {
      '@type': 'SoftwareApplication', '@id': url('#software'), name: 'capy-flash', description: t.description, url: page, image: url('icon.svg'),
      applicationCategory: 'DeveloperApplication', operatingSystem: 'Linux',
      softwareVersion: latest.tag.replace(/^v/, ''), dateModified: latest.date, releaseNotes: url(`releases/${latest.tag}/`), downloadUrl: latest.url,
      softwareRequirements: t.install.needs.slice(0, 3).map(([k, v]) => `${k}. ${v}`).join(' '),
      license: 'https://www.apache.org/licenses/LICENSE-2.0', isAccessibleForFree: true, offers: { '@type': 'Offer', price: 0, priceCurrency: 'USD' },
      author: person('ValerioDolci'), isBasedOn: ORIGIN, sameAs: [REPO, COLLECTION],
    },
    {
      '@type': 'FAQPage', '@id': `${page}#faq`, inLanguage: html,
      mainEntity: t.faq.items.map(([q, a]) => ({ '@type': 'Question', name: q, acceptedAnswer: { '@type': 'Answer', text: a } })),
    },
  ];
}

export function releaseGraph({ r, url, description }) {
  const page = url(`releases/${r.tag}/`);
  const trail = [['capy-flash', url()], ['Releases', url('releases/')], [r.tag, page]];
  return [
    {
      '@type': 'TechArticle', '@id': `${page}#notes`, url: page, headline: `capy-flash ${r.tag}`, description, inLanguage: 'en',
      datePublished: r.date, author: person(r.author), image: url(`social/releases/${r.tag}.png`), sameAs: r.url,
      about: { '@type': 'SoftwareApplication', '@id': url('#software'), name: 'capy-flash', softwareVersion: r.tag.replace(/^v/, ''), applicationCategory: 'DeveloperApplication', operatingSystem: 'Linux' },
    },
    { '@type': 'BreadcrumbList', itemListElement: trail.map(([name, item], i) => ({ '@type': 'ListItem', position: i + 1, name, item })) },
  ];
}
