import { MODELS, commands } from '../lib/models.js';
import { jsonl } from '../lib/site.js';

const measures = (s) => ({
  gpus_16gb: s.gpus, ram_gb: s.ram, tokens_per_second: s.speed, tokens_per_second_without_drafts: s.withoutDrafts,
  tokens_per_second_8_clients: s.eightClients, prefill_tokens_per_second: s.prefill?.speed, prefill_prompt_tokens: s.prefill?.promptTokens,
});

export const GET = () => jsonl(MODELS.map((m) => ({
  name: m.name, edition: m.edition, maker: m.maker, architecture: m.kind, reads_images: m.vision, download_gb: m.size,
  setups: m.setups.map(measures), other_measures: m.otherMeasures?.map(measures),
  source: m.source, weights: m.weights, install: commands(m).install, serve: commands(m).serve,
})));
