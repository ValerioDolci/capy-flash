import sharp from 'sharp';
import { releaseCover } from '../../../lib/cover.js';
import { allReleases } from '../../../lib/site.js';

export const getStaticPaths = async () => (await allReleases()).map((r) => ({ params: { tag: r.tag }, props: { r } }));

export async function GET({ props: { r } }) {
  const png = await sharp('src/assets/covers/release.png').composite([{ input: Buffer.from(releaseCover(r.tag, r.date)) }]).png({ palette: true }).toBuffer();
  return new Response(png, { headers: { 'Content-Type': 'image/png' } });
}
