import { readdir, readFile } from 'node:fs/promises';
import { check } from '../src/lib/engine.js';

const file = new URL('../src/data/engine.json', import.meta.url);
const logos = new URL('../src/assets/logos/', import.meta.url);

/** Stops a build whose engine data is wrong or names a logo that is not there, and says what to fix. */
export default () => ({
  name: 'engine-data',
  hooks: {
    'astro:build:start': async () => {
      const data = JSON.parse(await readFile(file, 'utf8'));
      const names = new Set((await readdir(logos)).map((f) => f.replace(/\.\w+$/, '')));
      const errors = check(data);
      for (const m of data.models ?? []) if (m.logo && !names.has(m.logo)) errors.push(`${m.name}: there is no logo "${m.logo}" in src/assets/logos.`);
      if (errors.length) throw new Error(`src/data/engine.json\n${errors.join('\n')}`);
    },
  },
});
