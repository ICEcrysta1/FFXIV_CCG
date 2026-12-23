const test = require('node:test');
const assert = require('node:assert/strict');
const {readCommit} = require('../../src/runtime/analyze.cjs');

test('Git 审计版本不可用时仍可继续分析', () => {
  assert.equal(readCommit('/nonexistent/action-quality-analyzer'), null);
});
