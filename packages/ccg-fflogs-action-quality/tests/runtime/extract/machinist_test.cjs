const test = require('node:test');
const assert = require('node:assert/strict');
const {extractMachinist} = require('../../../src/runtime/extract/machinist.cjs');

test('机工提取器不依赖黑魔循环或量谱字段，也不把普通窗口当错误', () => {
  const output = extractMachinist({container: {wildfire: {history: {entries: [{data: {stacks: 6}}]}}, reassemble: {history: {badUses: 1}}}});
  assert.equal(output.observations.wildfire.history.entries[0].data.stacks, 6);
  assert.equal(output.observations.reassemble.history.badUses, 1);
  assert.deepEqual(output.cycleLabels, []);
  const parser = {container: {gauge: {heat: {value: 10, overCap: 5, history: [{value: 10}]}}}};
  parser.container.gauge.heat._parser = parser;
  const evidence = extractMachinist(parser).observations.gauge.heat;
  assert.equal(evidence.value, 10);
  assert.equal(evidence.overcap, 5);
  assert.equal(evidence._parser, undefined);
});
