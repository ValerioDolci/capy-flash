import { releaseNotes } from '../../lib/markdown.js';
import { allReleases, markdown } from '../../lib/site.js';

export const getStaticPaths = async () => (await allReleases()).map((r) => ({ params: { tag: r.tag }, props: { r } }));
export const GET = ({ props }) => markdown(releaseNotes(props.r));
