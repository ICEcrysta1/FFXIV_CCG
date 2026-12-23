const test = require('node:test');
const assert = require('node:assert/strict');
const {captureAttribution, attachActions} = require('../../src/runtime/attribution.cjs');

test('错误类别保留全部命中动作并沿用整场等级，不被循环优先级覆盖', () => {
  class ExtraF1Evaluator {
    constructor() {this.fire1Id = 141;}
    passesRule(window) {return !window.data.some(e => e.action.id === this.fire1Id);}
    suggest(windows) {
      const count = windows.filter(w => this.passesRule(w) === false).length;
      return {severity: count >= 2 ? 'major' : 'medium'};
    }
  }
  const ev = new ExtraF1Evaluator();
  const original = ev.passesRule;
  const parser = {actor: {id: '1'}, container: {RotationWatchdog: {evaluators: [ev]}}};
  const attribution = captureAttribution(parser);
  const event = timestamp => ({timestamp, action: {id: 141}, source: '1', target: '2'});
  const windows = [{data: [event(1010), event(1020), {...event(1030), action: {id: 152}}]}, {data: [event(1040)]}];
  const suggestion = ev.suggest(windows);
  // 重复生成建议不重复累积动作，也不改变上游判定方法。
  ev.suggest(windows);
  assert.equal(ev.passesRule, original);
  const labels = [{severity: suggestion.severity}, {severity: 'minor'}];
  attachActions(labels, [{suggestion}, {suggestion: {}}], attribution,
    e => ({time_ms: e.timestamp - 1000, action_id: e.action.id, match_status: 'exact'}));
  assert.equal(labels[0].severity, 'major');
  assert.deepEqual(labels[0].actions.map(a => a.time_ms), [10, 20, 40]);
  assert.equal(labels[0].severity_basis, 'fight_aggregate');
  assert.equal(labels[1].action_attribution, 'unavailable');
  assert.deepEqual(labels[1].actions, []);
});

test('追加观察保留 AoE 伤害证据和触发覆盖的 Triplecast，不重算等级', () => {
  const hooks = {};
  const module = key => ({addEventHook(type, callback) {hooks[key] = callback;}});
  const aoe = {...module('aoe'), badUsages: new Map()};
  const triplecast = {...module('triplecast'), overwrittenTriples: 0};
  const attribution = captureAttribution({actor: {id: '1'}, container: {aoeusages: aoe, triplecast}});
  aoe.badUsages.set(100, 1);
  hooks.aoe({type: 'damage', timestamp: 1500, source: '1', cause: {action: 100}});
  hooks.aoe({type: 'damage', timestamp: 1600, source: '1', cause: {action: 100}});
  triplecast.overwrittenTriples = 1;
  hooks.triplecast({type: 'action', timestamp: 2000, source: '1', action: 200});
  hooks.triplecast({type: 'action', timestamp: 2100, source: '1', action: 201});
  const captured = ['core.aoeusages.suggestion.content', 'blm.triplecast.suggestions.overwrote-triplecasts.content']
    .map(id => ({suggestion: {content: {props: {id}}}}));
  const labels = [{severity: 'major'}, {severity: 'minor'}];
  attachActions(labels, captured, attribution, (event, type) => ({time_ms: event.timestamp - 1000, action_id: event.action, type}));
  assert.equal(labels[0].actions.length, 1);
  assert.equal(labels[0].actions[0].event_type, 'damage');
  assert.equal(labels[1].actions.length, 1);
  assert.equal(labels[1].actions[0].action_id, 200);
});
