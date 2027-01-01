import { text, url } from '../lib/site.js';

export const GET = () => text(`User-agent: *\nAllow: /\n\nSitemap: ${url('sitemap.xml')}\n`);
