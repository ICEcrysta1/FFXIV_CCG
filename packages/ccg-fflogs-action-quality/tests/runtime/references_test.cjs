const test = require('node:test');
const assert = require('node:assert/strict');
const {createReferences} = require('../../src/runtime/references.cjs');

test('AoE 伤害仅以唯一 packetID 关联施法，使用施法时间，不猜附近技能', () => {
  const raw = {start: 1000, events: [
    {type: 'cast', timestamp: 20, packetID: 70, sourceID: 1, targetID: 2, ability: {guid: 162}},
    {type: 'cast', timestamp: 30, packetID: 71, sourceID: 1, targetID: 2, ability: {guid: 162}},
    {type: 'cast', timestamp: 31, packetID: 71, sourceID: 1, targetID: 2, ability: {guid: 162}},
  ]};
  const ref = createReferences(raw, {timestamp: 1010, actors: [{id: '1'}, {id: '2'}]}, ({id}) => String(id));
  const event = {timestamp: 1080, sequence: 70, source: '1', action: 162};
  assert.deepEqual(ref(event, 'damage').raw_event_indices, [0]);
  assert.equal(ref(event, 'damage').time_ms, 10);
  assert.equal(ref(event, 'damage').event_type, 'cast');
  assert.equal(ref({...event, sequence: 71}, 'damage').match_status, 'unmatched');
  assert.equal(ref({...event, sequence: 72}, 'damage').match_status, 'unmatched');
  assert.equal(ref({...event, sequence: 72}, 'damage').target_id, 'unknown');
});

test('匹配保留实例、未知目标、重复事件和失败施法类型', () => {
  const resolve = ({id = -1, instance = 1}) => (id === -1 ? 'unknown' : String(id)) + (instance > 1 ? `:${instance}` : '');
  const raw = {start: 1000, events: [
    {type: 'cast', timestamp: 20, sourceID: 2, targetID: 31, targetInstance: 2, ability: {guid: 100}},
    {type: 'begincast', timestamp: 30, sourceID: 2, ability: {guid: 101}},
    {type: 'cast', timestamp: 40, sourceID: 2, ability: {guid: 102}},
    {type: 'cast', timestamp: 40, sourceID: 2, ability: {guid: 102}},
  ]};
  const ref = createReferences(raw, {timestamp: 1010, actors: [{id: '2'}, {id: '31:2'}]}, resolve);
  assert.deepEqual(ref({timestamp: 1020, source: '2', target: '31:2', action: 100}).raw_event_indices, [0]);
  const first = ref({timestamp: 1020, source: '2', target: '31:2', action: 100});
  assert.equal(first.time_ms, 10);
  assert.equal(first.timestamp, undefined);
  assert.equal(first.relative_time_ms, undefined);
  assert.equal(ref({timestamp: 1030, source: '2', target: 'unknown', action: 101}).match_status, 'unmatched');
  assert.equal(ref({timestamp: 1030, source: '2', target: 'unknown', action: 101}, 'begincast').match_status, 'exact');
  assert.equal(ref({timestamp: 1040, source: '2', target: 'unknown', action: 102}).match_status, 'ambiguous');
});
