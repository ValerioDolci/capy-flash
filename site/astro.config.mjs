import { defineConfig } from 'astro/config';
import engineData from './plugins/engine-data.js';

// The address of the site: the GitHub Pages of capy-flash. SITE_URL and SITE_BASE change it for another host.
export default defineConfig({
  site: process.env.SITE_URL ?? 'https://valeriodolci.github.io',
  integrations: [engineData()],
  image: { domains: ['avatars.githubusercontent.com'] },
  base: process.env.SITE_BASE ?? '/capy-flash',
});
