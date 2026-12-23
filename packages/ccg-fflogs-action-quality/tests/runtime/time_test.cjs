const test = require('node:test');
const assert = require('node:assert/strict');
const {createTimeline} = require('../../src/runtime/time.cjs');

test('统一时间原点，保留预读负值，持续时间和资源数值不平移', () => {
  const timeline = createTimeline(1000000);
  assert.equal(timeline.at(999000), -1000);
  const result = timeline.evidence({timestamp: 1060000, duration: 30000, clip: 6000,
    start: 999000, stop: 1060000, fullElementTime: 0,
    applicationTimestamps: [1000100, 1000200], droppedEnoTimestamps: [1000300],
    nested: new Map([['counter', {lastApplied: 1000400, value: 3}]])});
  assert.deepEqual(result, {time_ms: 60000, duration: 30000, clip: 6000,
    start_ms: -1000, end_ms: 60000, full_element_ms: null,
    application_times_ms: [100, 200], dropped_eno_times_ms: [300],
    nested: [['counter', {last_applied_ms: 400, value: 3}]]});
  assert.throws(() => createTimeline(NaN));
  assert.throws(() => timeline.evidence({end: 1000000, stop: 1000000}), /重复/);
});
