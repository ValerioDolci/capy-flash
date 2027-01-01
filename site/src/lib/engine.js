const setup = (data, key, gpus) => data.models?.find((m) => m.key === key)?.setups?.find((s) => s.gpus === gpus);

/** The figures that the texts mention, by the name used in their {{placeholders}}. */
export const figures = (data) => ({
  modelCount: new Set(data.models?.map((m) => m.name)).size,
  nccl: data.exchangeUs?.nccl, exchange: data.exchangeUs?.capyFlash,
  plain: setup(data, '27b', 2)?.withoutDrafts, drafted: setup(data, '27b', 2)?.speed,
  drafter: data.speculative?.drafter, drafts: data.speculative?.drafts,
  flashNextOneGpu: setup(data, 'flash-next-64gb', 1)?.speed,
  expertsGib: data.expertsGib, mmluThreeBit: data.mmluPro?.threeBit, mmluNvfp4: data.mmluPro?.nvfp4,
  testGpu: data.test?.gpu, testCpu: data.test?.cpu, testMemory: data.test?.memory,
  prompts: data.test?.prompts, answerTokens: data.test?.answerTokens,
  qwen4PromptsTwo: setup(data, 'qwen4-35b', 2)?.prompts, qwen4PromptsOne: setup(data, 'qwen4-35b', 1)?.prompts,
});

/** Writes the figures into every text, in the number format of the language. */
export function fill(texts, values, lang) {
  const num = new Intl.NumberFormat(lang, { maximumFractionDigits: 2 });
  const walk = (v) => typeof v === 'string' ? v.replace(/\{\{(\w+)\}\}/g, (_, k) => [values[k]].flat().map((n) => (typeof n === 'number' ? num.format(n) : n)).join('-'))
    : Array.isArray(v) ? v.map(walk) : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, walk(x)])) : v;
  return walk(texts);
}

const positive = (n) => typeof n === 'number' && Number.isFinite(n) && n > 0;
const text = (s) => typeof s === 'string' && s.trim() !== '';
const https = (s) => typeof s === 'string' && /^https:\/\/[^\s"'<>]+$/.test(s);
// These end up in the commands that readers paste into a shell.
const word = (s) => typeof s === 'string' && /^[\w.-]+$/.test(s);
const flags = (s) => s === undefined || (typeof s === 'string' && /^( [\w.=-]+)*$/.test(s));

// Published for some setups only.
const optional = (s) => [s.withoutDrafts, s.eightClients, s.prompts, s.prefill?.speed, s.prefill?.promptTokens].every((n) => n === undefined || positive(n))
  && (s.prefill === undefined || (positive(s.prefill.speed) && positive(s.prefill.promptTokens)));

/** What is wrong with the data, one line for each problem. */
export function check(data) {
  const errors = [];
  const must = (ok, message) => { if (!ok) errors.push(message); };
  if (!Array.isArray(data?.models) || !data.models.length) return ['There are no models.'];
  const keys = new Set();
  data.models.forEach((m, i) => {
    const who = m.name ? `${m.name}, ${m.edition}` : `Model ${i + 1}`;
    must(!keys.has(m.key), `${who}: the key "${m.key}" is used twice.`);
    keys.add(m.key);
    for (const k of ['name', 'edition', 'maker', 'logo', 'kind']) must(text(m[k]), `${who}: ${k} is missing.`);
    for (const k of ['key', 'launcher', 'artifact', 'id']) must(word(m[k]), `${who}: ${k} takes letters, digits, dots, dashes and underscores.`);
    for (const k of ['source', 'weights']) must(https(m[k]), `${who}: ${k} must be an https address.`);
    must(flags(m.flags), `${who}: flags must be words separated by one space, with a space in front.`);
    must(positive(m.size), `${who}: the download size must be a number above zero.`);
    must(Array.isArray(m.setups) && m.setups.length > 0, `${who}: at least one setup is needed.`);
    for (const s of Array.isArray(m.setups) ? m.setups : []) {
      must([1, 2].includes(s.gpus) && positive(s.ram) && positive(s.speed), `${who}: a setup needs 1 or 2 GPUs, and RAM and speed above zero.`);
      must(optional(s), `${who}: the other figures of a setup must be numbers above zero.`);
    }
    for (const s of m.otherMeasures ?? []) {
      must([1, 2].includes(s.gpus) && positive(s.speed) && optional(s), `${who}: a measure needs 1 or 2 GPUs, and figures above zero.`);
    }
  });
  for (const [name, value] of Object.entries(figures(data))) {
    must([value].flat().every((v) => positive(v) || text(v)), `The texts of the site use the figure "${name}", which is missing or not above zero.`);
  }
  return errors;
}
