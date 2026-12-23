const test = require('node:test');
const assert = require('node:assert/strict');
const {extractBlackMage} = require('../../../src/runtime/extract/black_mage.cjs');

test('黑魔资源错误、循环和循环元数据共用战斗原点，不使用报告原点', () => {
  const Module = require('module');
  const original = Module._load;
  const errorCode = {priority: 0};
  // 独立测试只替代上游常量导入，提取器本身真实运行。
  Module._load = function(name, ...args) {
    if (name.replaceAll('\\', '/').endsWith('/RotationWatchdog/WatchdogConstants')) return {ROTATION_ERRORS: {NO_ERROR: errorCode}};
    return original.call(this, name, ...args);
  };
  let result;
  try {
    result = extractBlackMage({pull: {timestamp: 1200000}, report: {timestamp: 1000000}, container: {
      RotationWatchdog: {history: {entries: [{start: 1200000, end: 1300000, data: []}]},
        metadataHistory: {entries: [{data: {errorCode, firePhaseMetadata: {startTime: 1201000, fullElementTime: 0}}}]}},
      gauge: {gaugeErrors: [{timestamp: 1260000, error: 'overcap'}]},
    }}, () => {}, '/fixture');
  } finally {Module._load = original;}
  assert.equal(result.windowLabels[0].time_ms, 60000);
  assert.equal(result.windowLabels[0].timestamp, undefined);
  assert.equal(result.cycles[0].start_ms, 0);
  assert.equal(result.cycles[0].end_ms, 100000);
  assert.equal(result.cycles[0].metadata.firePhaseMetadata.start_ms, 1000);
  assert.equal(result.cycles[0].metadata.firePhaseMetadata.full_element_ms, null);
});
