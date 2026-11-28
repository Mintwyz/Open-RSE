// Optional DOM integration check; jsdom is a development-only dependency.
// node tests/ui_workbench_dom.cjs <jsdom module path> <fixture.json>
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require(path.resolve(process.argv[2]));
const fixture = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const failures = [], requests = [];
const consoleBridge = new VirtualConsole();
consoleBridge.on('jsdomError', e => failures.push(e.message));
const dom = new JSDOM(fs.readFileSync('src/openrse/ui/index.html', 'utf8'), {
  url: 'http://127.0.0.1:8517/', runScripts: 'dangerously', virtualConsole: consoleBridge,
  beforeParse(window) {
    window.structuredClone = structuredClone;
    window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
    window.HTMLDialogElement.prototype.close = function () { this.open = false; };
    window.fetch = async (url, options) => {
      const body = options?.body ? JSON.parse(options.body) : null;
      requests.push({url, body});
      let result;
      if (url === '/api/runs') result = [fixture.workflow.run];
      else if (url.startsWith('/api/workflow')) result = fixture.workflow;
      else if (url === '/api/tasks') result = fixture.tasks;
      else if (url === '/api/methods') result = fixture.methods;
      else if (url === '/api/preflight') result = {ok: true};
      else if (url === '/api/start') result = {run: 'dom-test'};
      else throw Error('Unexpected URL ' + url);
      return {ok: true, json: async () => result};
    };
  }
});
const tick = () => new Promise(resolve => setTimeout(resolve, 30));
(async () => {
  const w = dom.window, d = w.document;
  await tick();
  assert(d.querySelector('#readable').textContent.includes('结论'));
  assert(!d.querySelector('.raw-block').open);
  d.querySelector('#new-button').click();
  await tick();
  assert.equal(d.querySelectorAll('.method-row').length, 13);
  const ids = Array.from(d.querySelectorAll('[id]'), e => e.id);
  assert.equal(new Set(ids).size, ids.length, 'Every form control must have a unique ID');
  assert(!d.querySelector('#new').textContent.includes('???'), 'Chinese labels must survive file encoding');
  assert(d.querySelector('#method-select_proposal option[value="probe_screening"]').disabled);
  const task = fixture.tasks.find(t => t.backend === 'fake');
  assert(task, 'Need a fake task fixture');
  d.querySelector('#config').value = task.config;
  d.querySelector('#config').dispatchEvent(new w.Event('change'));
  const select = d.querySelector('#method-retrieve_knowledge');
  select.value = '@custom'; select.dispatchEvent(new w.Event('change'));
  for (const id of ['task_diagnostics','historical_experience']) {
    d.querySelector(`input[data-id="${id}"]`).click();
  }
  d.querySelector('#goal').value = 'Configured through UI';
  d.querySelector('#rounds').value = '1';
  d.querySelector('#calls').value = '60';
  d.querySelector('#agent_step_limit').value = '15';
  d.querySelector('[data-setup="budget"]').click();
  assert(!d.querySelector('[data-panel="budget"]').hidden);
  d.querySelector('#preflight').click(); await tick();
  assert(d.querySelector('#preflight-status').textContent.includes('预检通过'));
  assert.equal(requests.filter(r => r.url === '/api/start').length, 0);
  d.querySelector('#new-form').dispatchEvent(new w.Event('submit', {cancelable: true}));
  await tick();
  const sent = requests.find(r => r.url === '/api/start').body;
  assert.equal(sent.rounds, 1); assert.equal(sent.calls, 60);
  assert.equal(sent.agent_step_limit, 15);
  assert.equal(sent.goal, 'Configured through UI');
  assert.deepEqual(sent.methods.retrieve_knowledge, ['task_diagnostics','historical_experience']);
  assert.equal(Object.keys(sent.methods).length, 13);
  assert.equal(d.querySelector('#new').open, false);
  assert.deepEqual(failures, []);
  console.log('PASS: readable views, method selection, planned disabled, preflight and launch payload');
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => dom.window.close());
