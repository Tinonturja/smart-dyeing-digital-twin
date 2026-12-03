/* Execute the viewer with a minimal DOM to test replay timing and data handling.
   Run: node tests/test_replay.cjs [path/to/replay.html]
   These checks exercise logic and generated SVG, not browser layout. */
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const { execFileSync } = require('child_process');
const os = require('os');
const path = require('path');

let filename = process.argv[2];
let temporary;
if (!filename) {
  temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'dye-replay-'));
  filename = path.join(temporary, 'example.html');
  execFileSync('python3', ['tools/example_replay.py', '--out', filename]);
}
const html = fs.readFileSync(filename, 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
const payload = JSON.parse(script.split('const DATA=')[1].split(';\nconst esc=')[0]);
const elements = {};
let tick;
function element(id) {
  return elements[id] ??= {
    clientWidth: 900, clientHeight: 320, innerHTML: '',
    addEventListener(event, callback) { this[event] = callback; },
    setAttribute(name, value) { this[name] = value; },
    querySelectorAll() { return []; },
    prepend() {}
  };
}
const context = {
  document: { getElementById: element, querySelector: element },
  ResizeObserver: class { observe() {} disconnect() {} },
  setInterval(callback) { tick = callback; return 1; },
  clearInterval() { tick = null; }
};
const closing = script.lastIndexOf('}');
const exposed = script.slice(0, closing) +
  'globalThis.audit={show,draw,data:DATA,position:()=>pos,pinned:()=>pinned};' +
  script.slice(closing);
vm.runInNewContext(exposed, context);

let checkedForecasts = 0;
for (const [index, batch] of payload.batches.entries()) {
  context.audit.show(index);
  const minutes = batch.series.minute;
  assert(minutes.every((m, i) => i === 0 || m > minutes[i - 1]));
  for (const channel of Object.values(batch.series)) assert.equal(channel.length, minutes.length);
  for (const forecast of batch.forecasts || []) {
    assert.equal(forecast[1] - forecast[0], 15);
    assert.equal(batch.series.T[minutes.indexOf(forecast[1])], forecast[2]);
    assert(Math.abs(batch.series.SP[minutes.indexOf(forecast[0])] - forecast[3]) < 0.011);
    checkedForecasts++;
  }
  for (const id of ['mod', 'plan', 'fc']) {
    for (const checked of [true, false]) element(id).change({ target: { checked } });
  }
  element('slider').input({ target: { value: minutes.length - 1 } });
  element('play').click();
  tick();
  element('play').click();
  assert.equal(tick, null);
  if (!batch.forecasts?.length) continue;

  element('follow').click();
  const pinned = context.audit.pinned();
  assert(element('follow-note').textContent.includes('15 min until measurement'));
  assert(!element('follow-note').textContent.includes('Measured '));
  const atIssue = element('ch').innerHTML;
  // No future observations are used in geometry, even if clipping is later removed.
  const liveBatch = context.audit.data.batches[index];
  const position = context.audit.position();
  const saved = {};
  for (const channel of ['T', 'SP', 'L', 'Q', 'M']) {
    saved[channel] = [...liveBatch.series[channel]];
    liveBatch.series[channel] = liveBatch.series[channel].map((v, i) => i > position ? 999 : v);
  }
  context.audit.draw();
  assert.equal(element('ch').innerHTML, atIssue);
  for (const channel of Object.keys(saved)) liveBatch.series[channel] = saved[channel];
  tick();
  element('play').click();
  assert.equal(tick, null);
  element('play').click();
  for (let i = 0; tick && i < 20; i++) tick();
  assert.equal(tick, null);
  assert.equal(minutes[context.audit.position()], pinned[1]);
  assert(element('follow-note').textContent.includes('Measured '));
  assert(element('follow-note').textContent.includes('Absolute error'));
  assert(!/NaN|Infinity/.test(element('ch').innerHTML));
  // Seeking cancels the pinned forecast and the active timer.
  element('slider').input({ target: { value: 0 } });
  assert.equal(context.audit.pinned(), null);
  assert.equal(tick, null);
}
const noData = script.replace(/const DATA=.*?;\nconst esc=/s, 'const DATA=null;\nconst esc=');
vm.runInNewContext(noData, context);
assert(element('view').innerHTML.includes('No batches'));
console.log(payload.batches.length + ' batches and ' + checkedForecasts +
  ' forecasts checked. Timing, missing bundle, toggles, seeking, outcome reveal and future-observation invariance passed.');
if (temporary) fs.rmSync(temporary, { recursive: true });
