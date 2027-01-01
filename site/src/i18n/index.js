import engine from '../data/engine.json' with { type: 'json' };
import { figures, fill } from '../lib/engine.js';
import en from './en.js';
import it from './it.js';
import es from './es.js';
import zh from './zh.js';

const values = figures(engine);

export const LANGS = {
  en: { name: 'English', short: 'EN', html: 'en', og: 'en_US', t: fill(en, values, 'en') },
  it: { name: 'Italiano', short: 'IT', html: 'it', og: 'it_IT', t: fill(it, values, 'it') },
  es: { name: 'Español', short: 'ES', html: 'es', og: 'es_ES', t: fill(es, values, 'es') },
  zh: { name: '简体中文', short: '中文', html: 'zh-Hans', og: 'zh_CN', t: fill(zh, values, 'zh-Hans') },
};
