import { LANGS } from '../i18n/index.js';
import { releaseLinks } from '../lib/markdown.js';
import { APP_INSTALL, COLLECTION, MODELS, REPO } from '../lib/models.js';
import { allReleases, text, url } from '../lib/site.js';

const { t } = LANGS.en;
const doc = (path) => `${REPO}/blob/main/${path}`;
const speeds = (m) => m.setups.map((s) => `${s.speed} tok/s on ${s.gpus} GPU${s.gpus > 1 ? 's' : ''} with ${s.ram} GB of RAM`).join(', ');

export async function GET() {
  const releases = await allReleases();
  return text(`# capy-flash

> ${t.description}

${t.lede} Latest version: ${releases[0].tag} (${releases[0].date.slice(0, 10)}). Free, Apache-2.0. Install the app on Linux with \`${APP_INSTALL}\`

## Guide

- [Full guide](${url('index.md')}): models, requirements, commands, clients and questions
- [Guide and latest release notes in one file](${url('llms-full.txt')})
${Object.entries(LANGS).filter(([code]) => code !== 'en').map(([code, l]) => `- [${l.name}](${url(`${code}/index.md`)})`).join('\n')}

## Models

Measured on RTX 5070 Ti cards, one request at a time.

${MODELS.map((m) => `- [${m.name}, ${m.edition}](${m.weights}): ${speeds(m)}`).join('\n')}

## Documentation

- [README](${doc('README.md')}): every model, option and benchmark
- [Serving](${doc('docs/serving.md')}): HTTP API and server options
- [Command line](${doc('docs/cli.md')})
- [App](${doc('app/README.md')})
- [Weights on Hugging Face](${COLLECTION})

## Data

- [Models, one JSON object per line](${url('models.jsonl')})
- [Release notes, one JSON object per line](${url('releases.jsonl')})

## Optional

${releaseLinks(releases, url)}
`);
}
