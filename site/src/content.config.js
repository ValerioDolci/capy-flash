import { defineCollection } from 'astro:content';
import { REPO } from './lib/models.js';
import { contributors, parseRelease } from './lib/releases.js';

const api = 'https://api.github.com';
const releasesUrl = REPO.replace('https://github.com', `${api}/repos`) + '/releases?per_page=100&page=';

function github(url) {
  const headers = { Accept: 'application/vnd.github.full+json' };
  if (process.env.GITHUB_TOKEN) headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  return fetch(url, { headers });
}

// The full media type returns the markdown and the same text rendered and sanitized, with mentions and issue numbers linked.
async function fetchReleases() {
  const all = [];
  for (let page = 1; ; page++) {
    const res = await github(releasesUrl + page);
    if (!res.ok) throw new Error(`GitHub answered ${res.status}`);
    const batch = await res.json();
    all.push(...batch.filter((r) => !r.draft).map(parseRelease));
    if (batch.length < 100) return all.sort((a, b) => b.date.localeCompare(a.date));
  }
}

let pending;
const releasesOnce = () => (pending ??= fetchReleases().finally(() => { pending = undefined; }));

// The address of an avatar follows the account, so a known one is not asked again. A renamed or deleted account has none:
// the page then shows the first letter of the handle.
async function withAvatar(person, known) {
  if (known?.avatar) return { ...person, avatar: known.avatar };
  const res = await github(`${api}/users/${person.login}`);
  if (!res.ok && res.status !== 404) throw new Error(`GitHub answered ${res.status}`);
  return { ...person, avatar: res.ok ? (await res.json()).avatar_url : null };
}

/** Entries built from the GitHub releases. If GitHub does not answer, the last build's are kept; without them the build fails. */
const fromGitHub = (name, entries) => defineCollection({
  loader: {
    name,
    async load({ store, logger }) {
      try {
        const fresh = await entries(await releasesOnce(), store);
        store.clear();
        for (const [id, data] of fresh) store.set({ id, data });
      } catch (error) {
        if (!store.keys().length) throw error;
        logger.warn(`${error.message}; using the data of the last build`);
      }
    },
  },
});

export const collections = {
  releases: fromGitHub('github-releases', (all) => all.map((r) => [r.tag, r])),
  people: fromGitHub('github-people', async (all, store) => (await Promise.all(contributors(all).map((p) => withAvatar(p, store.get(p.login)?.data))))
    .map((p, order) => [p.login, { ...p, order }])),
};
