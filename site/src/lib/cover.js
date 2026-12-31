import font from '../assets/covers/glyphs.json' with { type: 'json' };

const width = (text) => [...text].reduce((sum, c) => sum + font.glyphs[c][0], 0) / font.unitsPerEm;

function line(text, x, y, size) {
  const scale = size / font.unitsPerEm;
  let at = 0;
  const paths = [...text].map((c) => {
    const [advance, d] = font.glyphs[c];
    const path = `<path transform="translate(${at} 0)" d="${d}"/>`;
    at += advance;
    return path;
  });
  return `<g transform="translate(${x} ${y}) scale(${scale.toFixed(5)} ${(-scale).toFixed(5)})">${paths.join('')}</g>`;
}

/** Heading, version and date of a release, to lay over the cover. The letters are outlines, so that no font has to be installed. */
export function releaseCover(tag, date) {
  const day = new Intl.DateTimeFormat('en-GB', { dateStyle: 'long', timeZone: 'UTC' }).format(new Date(date));
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" fill="#3a1d0a">${line('Release notes', 64, 172, 46)}${line(tag, 60, 316, Math.min(160, 640 / width(tag)))}${line(day, 64, 392, 46)}</svg>`;
}
