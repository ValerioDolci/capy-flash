import engine from '../src/data/engine.json' with { type: 'json' };
import { check, fill } from '../src/lib/engine.js';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fit } from '../src/lib/models.js';
import { LANGS } from '../src/i18n/index.js';

const on = (gpus, ram, speed) => ({ gpus, ram, speed });
const model = { setups: [on(1, 64, 10), on(2, 48, 20), on(2, 64, 30)] };

test('uses every GPU the model supports', () => assert.deepEqual(fit(model, 2, 48), { ...on(2, 48, 20), missing: null }));
test('more RAM can make the same cards faster', () => assert.equal(fit(model, 2, 96).speed, 30));
test('the order of the setups does not matter', () => assert.equal(fit({ setups: model.setups.toReversed() }, 2, 96).speed, 30));
test('one GPU has its own RAM requirement', () => assert.deepEqual(fit(model, 1, 48), { ...on(1, 64, 10), missing: 'ram' }));
test('the RAM asked for is the least that works', () => assert.equal(fit(model, 2, 32).ram, 48));
test('a two-GPU model does not fit one GPU', () => assert.equal(fit({ setups: [on(2, 32, 1)] }, 1, 96).missing, 'gpus'));
test('a one-GPU model still runs on a two-GPU machine', () => assert.equal(fit({ setups: [on(1, 32, 7)] }, 2, 32).speed, 7));

test('the data of the site is valid', () => assert.deepEqual(check(engine), []));
const broken = {
  'a speed of zero': (d) => { d.models[0].setups[0].speed = 0; },
  'a speed written as text': (d) => { d.models[0].setups[0].speed = '447'; },
  'no setups': (d) => { d.models[0].setups = []; },
  'two models with one key': (d) => { d.models[1].key = d.models[0].key; },
  'a script address': (d) => { d.models[0].weights = 'javascript:alert(1)'; },
  'a shell command in a file name': (d) => { d.models[0].artifact = 'x; rm -rf ~'; },
  'a shell command in the flags': (d) => { d.models[0].flags = ' --a 1; reboot'; },
  'a figure that the texts need': (d) => { delete d.expertsGib; },
  'no models': (d) => { d.models = []; },
};
for (const [name, damage] of Object.entries(broken)) {
  test(`rejects ${name}`, () => { const d = structuredClone(engine); damage(d); assert.notEqual(check(d).length, 0); });
}
test('figures are written in the format of the language', () =>
  assert.deepEqual(fill({ a: ['{{x}} {n}', '{{r}}'] }, { x: 1.5, r: [2.25, 3] }, 'it'), { a: ['1,5 {n}', '2,25-3'] }));

const shape = (v) => Array.isArray(v) ? v.map(shape) : v && typeof v === 'object'
  ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, shape(v[k])])) : typeof v;
for (const [code, { t }] of Object.entries(LANGS)) {
  test(`${code} has every text of English`, () => assert.deepEqual(shape(t), shape(LANGS.en.t)));
}
for (const [code, { t }] of Object.entries(LANGS)) {
  test(`${code} has no figure left to fill in`, () => assert.doesNotMatch(JSON.stringify(t), /\{\{|NaN|undefined/));
}
