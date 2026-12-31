import { allReleases, jsonl, url } from '../lib/site.js';

export const GET = async () => jsonl((await allReleases()).map((r) => ({
  version: r.tag, title: r.title, date: r.date, url: url(`releases/${r.tag}/`), github: r.url, people: r.people, notes: r.markdown,
})));
