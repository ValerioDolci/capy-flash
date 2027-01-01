import { LANGS } from '../../i18n/index.js';
import { guide } from '../../lib/markdown.js';
import { allReleases, markdown, url } from '../../lib/site.js';

export const getStaticPaths = () => Object.keys(LANGS).map((code) => ({ params: { lang: code === 'en' ? undefined : code }, props: { code } }));
export const GET = async ({ props }) => markdown(guide({ ...LANGS[props.code], url, releases: await allReleases() }));
