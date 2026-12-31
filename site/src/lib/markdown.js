import { APP_INSTALL, MODELS, REPO, clients, commands } from './models.js';

export const inline = (html) => html.replace(/<\/?code>/g, '`').replace(/<[^>]+>/g, '');
const block = (text) => '```\n' + text + '\n```';
const day = (iso) => iso.slice(0, 10);

export const releaseLinks = (releases, url) =>
  releases.map((r) => `- [${r.tag}](${url(`releases/${r.tag}.md`)}) (${day(r.date)})${r.title ? `: ${r.title}` : ''}`).join('\n');

export const releaseNotes = (r) => `# capy-flash ${r.tag}\n\n${day(r.date)}, ${r.author}. ${r.url}\n\n${r.markdown.replace(/\r\n/g, '\n').trim()}\n`;

/** The home page as markdown. */
export function guide({ t, html, url, releases }) {
  const num = new Intl.NumberFormat(html, { maximumFractionDigits: 1 });
  const rows = MODELS.flatMap((m) => m.setups.map((s) =>
    `| [${m.name}](${m.source}), ${m.edition} | ${m.maker} | ${s.gpus} | ${s.ram} GB | ${num.format(s.speed)} | [${num.format(m.size)} GB](${m.weights}) |`));
  const term = (m) => {
    const c = commands(m);
    return `### ${m.name}, ${m.edition}\n\n${t.install.get}:\n\n${block(c.install)}\n\n${t.install.run}:\n\n${block(c.serve)}`;
  };
  return [
    `# ${t.title}`, `> ${t.description}`, t.lede,
    `## ${t.models.h}`,
    `| ${t.install.pick} |  | ${t.models.gpus} | ${t.models.ram} | tok/s | ${t.models.weights} |\n|---|---|---|---|---|---|\n${rows.join('\n')}`,
    `${t.models.axis}. ${t.models.cond}`,
    `## ${t.install.h}`, t.install.app, block(APP_INSTALL), t.install.update,
    `### ${t.install.need}`, t.install.needs.map(([k, v]) => `- **${k}**: ${v}`).join('\n'),
    `## ${t.install.term}`, ...MODELS.map(term), inline(t.install.oneGpu),
    `## ${t.app.h}`, t.app.steps.map(([k, v]) => `- **${k}**: ${v}`).join('\n'), t.app.more,
    `## ${t.dash.h}`, t.dash.text, `${inline(t.dash.graf)} [${t.dash.grafLink}](${REPO}/tree/main/examples/monitoring)`,
    `## ${t.connect.h}`, t.connect.intro,
    ...clients(t, MODELS[0].id).map(([, name, code, note]) => `### ${name}\n\n${block(code)}\n\n${inline(note)}`),
    `## ${t.hood.h}`,
    ...t.hood.items.map(([h, d, from, to, unit], i) => `### ${h}\n\n${d}${to ? `\n\n${t.hood.bars[i][0]}: ${from}. ${t.hood.bars[i][1]}: ${to}. (${unit})` : ''}`),
    `## ${t.faq.h}`, ...t.faq.items.map(([q, a]) => `### ${q}\n\n${a}`),
    `## ${t.releases.h}`, releaseLinks(releases, url),
    `## ${t.menu}`, `- ${t.source}: ${REPO}\n- ${t.origin} https://github.com/Neroued/ninfer. Apache-2.0.`,
    t.foot,
  ].join('\n\n') + '\n';
}
