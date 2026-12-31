import { getCollection } from 'astro:content';

/** The absolute address of a path of the site. */
export const url = (path = '') => new URL(`${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path}`, import.meta.env.SITE).href;

/** Every release, from the newest. */
export const allReleases = async () => (await getCollection('releases')).map((r) => r.data).sort((a, b) => b.date.localeCompare(a.date));

const send = (type) => (body) => new Response(body, { headers: { 'Content-Type': `${type}; charset=utf-8` } });
export const markdown = send('text/markdown');
export const text = send('text/plain');
export const xml = send('application/xml');
export const jsonl = (rows) => send('application/jsonl')(rows.map((r) => `${JSON.stringify(r)}\n`).join(''));
