import { LANGS } from '../i18n/index.js';
import { guide, releaseNotes } from '../lib/markdown.js';
import { allReleases, text, url } from '../lib/site.js';

export async function GET() {
  const releases = await allReleases();
  return text(`${guide({ ...LANGS.en, url, releases })}\n${releases.slice(0, 5).map(releaseNotes).join('\n')}`);
}
