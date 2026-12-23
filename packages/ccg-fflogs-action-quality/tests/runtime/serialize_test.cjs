const test = require('node:test');
const assert = require('node:assert/strict');
const {toJson} = require('../../src/runtime/serialize.cjs');

test('消息参数、Map 和特殊严重程度保留为可序列化数据', () => {
  const value = {$$typeof: Symbol.for('react.element'), type: function Trans() {}, props: {id: 'reason', values: {count: 3}}};
  assert.equal(toJson(value).props.values.count, 3);
  assert.deepEqual(toJson(new Map([['a', 1]])), [['a', 1]]);
  assert.equal(toJson(Infinity), null);
  const circular = {}; circular.self = circular;
  assert.throws(() => toJson(circular), /循环引用/);
});
