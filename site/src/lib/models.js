import engine from '../data/engine.json' with { type: 'json' };

export const REPO = 'https://github.com/ValerioDolci/capy-flash';
export const RAW = 'https://raw.githubusercontent.com/ValerioDolci/capy-flash/main';
export const COLLECTION = 'https://huggingface.co/collections/Feyd89/capy-flash';
export const ORIGIN = 'https://github.com/Neroued/ninfer';
export const APP_INSTALL = `curl -fsSL ${RAW}/app/install.sh | bash`;

export const MODELS = engine.models;
export const best = (model) => Math.max(...model.setups.map((s) => s.speed));

/** How a model runs on a machine: the GPUs it uses, its speed there, and what is missing ('gpus', 'ram' or null), with the RAM it needs. */
export function fit(model, gpus, ram) {
  const all = model.setups.toSorted((a, b) => a.gpus - b.gpus || a.ram - b.ram);
  const usable = all.filter((s) => s.gpus <= gpus);
  if (!usable.length) return { gpus: all[0].gpus, missing: 'gpus' };
  const running = usable.filter((s) => s.ram <= ram);
  if (running.length) return { ...running.at(-1), missing: null };
  return { ...usable.toSorted((a, b) => a.ram - b.ram)[0], missing: 'ram' };
}

export function commands(model) {
  const path = `~/capy-flash/models/${model.key}/${model.artifact}`;
  return {
    install: `curl -fsSL ${RAW}/install.sh | bash -s -- --model ${model.key}`,
    serve: `~/capy-flash/current/${model.launcher} ${path}${model.flags ?? ''}`,
    test: `curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \\\n  -d '{"model":"${model.id}","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":512}'`,
  };
}

/** The coding agents, how each connects to the server, and the note under it. */
export const clients = (t, id) => [
  ['claudecode', 'Claude Code', 'ANTHROPIC_BASE_URL=http://127.0.0.1:8080 claude', t.connect.claude],
  ['codex', 'Codex', `model = "${id}"\nmodel_provider = "capy"\n\n[model_providers.capy]\nname = "capy-flash"\nbase_url = "http://127.0.0.1:8080/v1"\nwire_api = "responses"`, t.connect.codex],
  ['opencode', 'OpenCode', `baseURL  http://127.0.0.1:8080/v1\nmodel    ${id}`, t.connect.open],
];
