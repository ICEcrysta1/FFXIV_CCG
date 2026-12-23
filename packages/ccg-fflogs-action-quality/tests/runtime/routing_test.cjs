const test = require('node:test');
const assert = require('node:assert/strict');
const {selectMeta} = require('../../src/runtime/routing.cjs');

test('根据输入选择黑魔或机工；未知副本仍使用通用加职业模块', () => {
  const build = names => ({names, merge(other) {return build([...names, ...other.names]);}});
  const registry = {CORE: build(['core']), JOBS: {BLACK_MAGE: build(['blm']), MACHINIST: build(['mch'])}, BOSSES: {FRU: build(['fru'])}};
  assert.deepEqual(selectMeta(registry, {encounter: {key: 'FRU'}}, {job: 'BLACK_MAGE'}).meta.names, ['core', 'fru', 'blm']);
  assert.deepEqual(selectMeta(registry, {encounter: {key: 'FRU'}}, {job: 'MACHINIST'}).meta.names, ['core', 'fru', 'mch']);
  assert.deepEqual(selectMeta(registry, {encounter: {}}, {job: 'MACHINIST'}).meta.names, ['core', 'mch']);
  assert.throws(() => selectMeta(registry, {encounter: {}}, {job: 'UNKNOWN'}));
});
