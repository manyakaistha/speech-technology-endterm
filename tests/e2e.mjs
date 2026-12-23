// node tests/e2e.mjs [local|BASE_URL] [scenario]   scenarios: mock drill paper pages cards ask phone
// Drives the installed Google Chrome. Any console error or failed request fails the run.
import { chromium } from 'playwright-core'; import assert from 'node:assert/strict'; import fs from 'node:fs';
import http from 'node:http'; import path from 'node:path';
let [, , base = 'local', only] = process.argv;
if (base === 'local') { /* serve _site from this process, so scenarios can run side by side */
  const T = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.woff2': 'font/woff2' };
  const srv = http.createServer((q, r) => { let u = decodeURIComponent(new URL(q.url, 'http://x').pathname); if (u === '/') u = '/index.html'; fs.readFile(path.join('_site', path.normalize(u)), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': T[path.extname(u)] || 'application/octet-stream' }); r.end(e ? 'missing' : d); }); });
  await new Promise(k => srv.listen(0, '127.0.0.1', k)); base = `http://127.0.0.1:${srv.address().port}/`;
}
const shots = '.work/shots/'; fs.mkdirSync(shots, { recursive: true });
const b = await chromium.launch({ channel: 'chrome' });
let last;
async function fresh(size = { width: 1280, height: 850 }) { const c = await b.newContext({ viewport: size }), p = await c.newPage(); p.errs = []; last = p; p.on('console', m => m.type() === 'error' && p.errs.push(m.text())); p.on('pageerror', e => p.errs.push(String(e))); p.on('response', r => r.status() >= 400 && p.errs.push(r.status() + ' ' + r.url())); return p; }
const go = (p, u) => p.goto(new URL(u, base).href, { waitUntil: 'load' });
/* answer every visible question; right(q) decides if it is answered correctly. Written answers get a note and a tick for "done on paper" */
async function answer(p, right, clean = true) {
  for (const id of await p.$$eval('.q', x => x.map(e => e.id.slice(2)))) {
    const q = await p.evaluate(i => BANK.byId[i], id), ok = right(q); if (clean) assert.ok(!q.alt, 'question with two answers served: ' + id);
    if (q.t === 'num') for (const [i, x] of q.parts.entries()) await p.fill(`#n-${id}-${i}`, String(ok ? x.v : x.v + 999));
    else if (q.t === 'mcq') await p.click(`#q-${id} label:has(input[value="${ok ? q.a[0] : q.o.map(o => o[0]).find(l => !q.a.includes(l) && !(q.alt || []).includes(l))}"])`);
    else { if (ok) await p.fill(`#t-${id}`, 'my note'); await p.check(`[data-done="${id}"]`); }
  }
}
const score = async p => parseFloat(await p.textContent('.score'));
const S = {
  async mock(size) {
    const w = size?.width || 1280, p = await fresh(size); await go(p, 'practice.html?mode=sim'); await p.screenshot({ path: `${shots}builder-${w}.png` }); await p.click('[data-act=start]'); assert.ok(await p.textContent('#clk')); let k = 0, want = 0, max = 0, types = new Set(), open = [];
    for (;;) { await answer(p, q => { const ok = k++ % 3 !== 0; max += q.m; if (ok && q.t !== 'open') want += q.m; if (q.t === 'open') open.push(q); types.add(q.t); return ok; }); if (k < 6) await p.screenshot({ path: `${shots}quiz-${w}-${k}.png` }); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); }
    assert.ok(types.has('mcq') && types.has('open'), [...types].join()); await p.reload(); await p.click('[data-act=resume]'); await p.click('.runbar [data-act=finish]');
    assert.ok(Math.abs(await score(p) - want) < .02, `score ${await score(p)}, expected ${want}`); assert.ok((await p.textContent('#sum')).includes(`${open.length} written`)); await p.screenshot({ path: `${shots}result-${w}.png` });
    /* mark every written answer: full, then one with none, then one with only its first point */
    for (const [i, q] of open.entries()) { if (i === 1) { await p.click(`[data-zero="${q.id}"]`); continue; } const n = i === 2 ? 1 : q.pts.length; for (let j = 0; j < n; j++) await p.check(`[data-pt="${q.id}"][value="${j}"]`); want += q.pts.slice(0, n).reduce((s, x) => s + x[0], 0); }
    const got = await score(p); assert.ok(Math.abs(got - want) < .02, `after marking ${got}, expected ${want}`); assert.ok(!(await p.textContent('#sum')).includes('need')); await p.reload(); assert.ok(Math.abs(await score(p) - want) < .02, 'marks lost on reload'); await p.screenshot({ path: `${shots}marked-${w}.png`, fullPage: true });
    assert.equal(await p.$$eval('.katex-error', x => x.length), 0); await p.click('.q .ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('not official')); await p.keyboard.press('Escape');
    await p.click('[data-act=retry]'); for (;;) { await answer(p, () => true); const c = await p.$('[data-check]:not([data-skip])'), id = await c.getAttribute('data-check'), isOpen = await p.evaluate(i => BANK.byId[i].t === 'open', id); await c.click(); if (isOpen) for (const x of await p.$$(`[data-pt="${id}"]`)) await x.check(); assert.equal(await p.textContent(`[data-v="${id}"]`).then(t => t.startsWith('Full marks')), true, id); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); }
    await p.click('.runbar [data-act=finish]'); assert.ok((await p.$$('.dots .no')).length === 0); await p.click('[data-act=new]'); assert.ok(await p.$eval('[name=mode][value=fix]', e => e.disabled), 'every mistake was fixed, so nothing should be left'); return [p, `${k} questions (${open.length} written), ${got} of ${max}, then all mistakes fixed`];
  },
  async drill() {
    const p = await fresh(); await go(p, 'practice.html?topic=embeddings'); await p.click('[data-act=start]'); const id = await p.$eval('.q', e => e.id.slice(2)); await answer(p, () => false); await p.click(`[data-check="${id}"]:not([data-skip])`); if (await p.$(`[data-zero="${id}"]`)) await p.click(`[data-zero="${id}"]`); assert.ok(await p.$(`#q-${id} .verdict.no`)); await p.screenshot({ path: shots + 'drill.png', fullPage: true });
    await go(p, 'practice.html'); await p.click('label:has([name=mode][value=topic])'); for (const t of await p.$$eval('[name=topics]', x => x.map(e => e.value))) { await p.click('[data-act=none]'); await p.click(`label:has([name=topics][value=${t}])`); for (const m of [5, 25]) { await p.click(`label:has([name=marks][value="${m}"])`); assert.ok(await p.$('#pv [data-act=start]'), `${t} ${m}: nothing to practise`); } } await p.click('[data-act=none]'); assert.ok(await p.$('#pv .empty'));
    return [p, 'feedback, all topic drills'];
  },
  async paper() {
    const p = await fresh(); await go(p, 'practice.html'); await p.click('label:has([name=mode][value=paper])'); const n = await p.$$eval('#paper option', x => x.map(e => [e.value, e.textContent])); for (const [v, t] of n) { await p.selectOption('#paper', v); assert.equal(parseFloat(await p.textContent('#pv .score')), parseFloat(t.match(/, ([\d.]+) marks/)[1]), v); }
    await go(p, 'papers.html'); const tot = await p.$$eval('.item', x => x.length); assert.equal(tot, await p.evaluate(() => BANK.questions.filter(q => !q.same).length)); await p.uncheck('[name=once]'); assert.equal(await p.$$eval('.item', x => x.length), await p.evaluate(() => BANK.questions.length)); await p.check('[name=once]'); for (const i of [0, 5, 11, 40]) { const d = (await p.$$('.item'))[i]; await d.$eval('summary', s => s.click()); await (await d.waitForSelector('[data-rev]')).click(); await d.waitForSelector('.sol'); }
    await p.selectOption('[name=topic]', 'cnn'); const c = await p.$$eval('.item', x => x.length); assert.ok(c > 5 && c < tot); await p.fill('[name=find]', 'zzzz'); assert.ok(await p.$('#list .empty')); return [p, `${n.length} papers, ${tot} questions listed`];
  },
  async pages(size) {
    const p = await fresh(size), w = size?.width || 1280; await go(p, 'index.html'); const links = [...new Set(await p.$$eval('.side a', a => a.map(x => x.getAttribute('href'))))]; let n = 0;
    for (const l of links) { await go(p, l); const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (o > 1) assert.fail(`${l} scrolls sideways by ${o}px at ${w}: ` + await p.evaluate(() => { const bad = [...document.querySelectorAll('main *')].filter(e => e.getBoundingClientRect().right > innerWidth + 1); return bad.slice(0, 6).map(e => e.tagName + '.' + (e.className.baseVal ?? e.className) + ' ' + e.textContent.slice(0, 60)).join(' | '); })); assert.ok(await p.$('h1'), l); for (const d of await p.$$('details > summary.btn')) await d.click(); await p.waitForTimeout(150); assert.ok(await p.evaluate(() => [...document.images].filter(i => i.complete && !i.naturalWidth).length) === 0, l + ' broken image'); assert.equal(await p.evaluate(() => /\bNaN\b(?! *\))|undefined(?! at)/.test([...document.querySelectorAll('.widget, .q')].map(x => x.innerText).join(' '))), false, l + ' shows NaN'); for (const f of await p.$$('.widget input[type=number]')) { await f.fill('3'); } if (await p.$('.widget')) assert.ok(await p.$eval('.widget', x => x.innerText.length > 40), l); await p.screenshot({ path: `${shots}${l.replace('.html', '')}-${w}.png`, fullPage: true }); n++; }
    return [p, `${n} pages at ${w}px`];
  },
  async ask() { /* lesson button, selected text and mistakes; the link that would open is captured, not opened */
    const p = await fresh(); await p.addInitScript(() => { window.open = u => { window.__u = u; }; Object.defineProperty(navigator, 'clipboard', { value: { writeText: async t => { window.__c = t; } } }); });
    await go(p, 'learn-codecs.html'); await p.click('.h2row:nth-of-type(1) .ask-btn, .h2row .ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('<material>')); await p.click('label:has([name=ask-provider][value=claude])'); await p.click('.ask-go');
const head = (await p.textContent('.h2row')).replace('Ask AI', '').trim(), sent = await p.evaluate(() => window.__u || window.__c); assert.ok(sent && decodeURIComponent(sent.replace(/%(?![0-9A-F]{2})/g, '%25')).includes(head), head); await p.reload();
    await p.evaluate(() => { const r = document.createRange(); r.selectNodeContents(document.querySelector('article p')); getSelection().removeAllRanges(); getSelection().addRange(r); }); await p.click('.ask-pop'); assert.ok((await p.inputValue('#ask-prompt')).includes('selected text')); assert.ok(await p.$eval('[name=ask-provider][value=claude]', e => e.checked), 'choice remembered'); await p.keyboard.press('Escape');
    await go(p, 'practice.html?mode=sim'); await p.click('[data-act=start]'); for (;;) { await answer(p, () => false); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); } await p.click('.runbar [data-act=finish]'); await p.click('[data-act=coach]'); const m = await p.inputValue('#ask-prompt'); assert.ok(m.includes('My mistakes') && m.includes('Mine: ')); await p.click('.ask-go'); await p.waitForTimeout(200); const long = await p.evaluate(() => window.__c); assert.ok(long ? long === m : (await p.evaluate(() => window.__u)).includes('claude.ai'));
    return [p, 'lesson, selection, mistakes'];
  },
  async cards() { /* every question and solution, drawn at phone width: no maths errors, nothing wider than the screen */
    const p = await fresh({ width: 390, height: 844 }); await go(p, 'papers.html');
    const r = await p.evaluate(() => { const m = document.querySelector('main'), bad = []; for (const q of BANK.questions) { const d = document.createElement('div'); d.innerHTML = QCard.html(q, { label: 'Q', reveal: true, answer: null }); m.append(d); if (d.querySelector('.katex-error')) bad.push(q.id + ' maths error'); if (q.alt && d.querySelectorAll('.opt.right').length !== q.a.length + q.alt.length) bad.push(q.id + ' second answer not shown'); if (q.t === 'open' && d.querySelectorAll('.points li').length !== q.pts.length) bad.push(q.id + ' marking points'); for (const w of d.querySelectorAll('.opt.right .why')) if (/^[^.]+\. (Wrong|Incorrect|Right|Correct)\b/.test(w.textContent)) bad.push(q.id + ' contradicts itself: ' + w.textContent.slice(0, 50)); if (d.scrollWidth > d.clientWidth + 1) bad.push(`${q.id} ${q.p} Q${q.n} too wide by ${d.scrollWidth - d.clientWidth}`); if (/undefined|\bNaN\b/.test(d.querySelector('.q-head').innerText)) bad.push(q.id + ' header'); d.remove(); } return [BANK.questions.length, bad]; });
    assert.deepEqual(r[1], []); return [p, `${r[0]} questions with solutions at 390px`];
  },
  async lab() { /* every widget, against answers worked out by hand; no sound may start before a button is pressed */
    const p = await fresh(); await p.addInitScript(() => { window.__plays = 0; const o = AudioBufferSourceNode.prototype.start; AudioBufferSourceNode.prototype.start = function (...a) { window.__plays++; let m = 0; for (const x of this.buffer.getChannelData(0)) m = Math.max(m, Math.abs(x)); window.__peak = m; return o.apply(this, a); }; });
    await go(p, 'playground.html'); const W = w => `[data-w=${w}] `;
    const set = async (w, o) => { for (const [n, v] of Object.entries(o)) { const e = await p.$(W(w) + `[name=${n}]`); assert.ok(e, `${w} has no field ${n}`); if (await e.evaluate(x => x.tagName === 'SELECT')) await e.selectOption(v); else await e.fill(v); } };
    const see = async (w, ...want) => { const t = (await p.innerText(W(w))).replace(/\s+/g, ' '); for (const x of want) assert.ok(t.includes(x), `${w}: no "${x}" in ${t.slice(0, 700)}`); }, press = (w, t) => p.click(W(w) + `button:text-is("${t}")`);
    assert.equal(await p.evaluate(() => window.__plays), 0, 'sound started by itself'); let n = 0;
    for (const b of await p.$$('.widget button')) if (/^Play/.test(await b.innerText())) { await b.click(); n++; assert.equal(await p.evaluate(() => window.__plays), n, 'silent button'); const k = await p.evaluate(() => window.__peak); assert.ok(k > .1 && k <= .25, 'loudness ' + k); }
    await set('sampling', { F: '5000', R: '8000' }); await see('sampling', '4000 Hz', '3000 Hz'); await set('mel', { a: '1000', g: '1000' }); await see('mel', '521.4 mels');
    await set('kmeans', { p: '1; 2; 10; 11', c: '1; 2' }); await see('kmeans', '(1)', '(7.667)'); for (let i = 0; i < 3; i++) await press('kmeans', 'Step'); await see('kmeans', '(1.5)', '(10.5)');
    await set('gmm', { x: '1.5' }); await see('gmm', '0.5, by part 2: 0.5'); await set('trellis', { pi: '0.6, 0.4', A: '0.7, 0.3; 0.4, 0.6', B: '0.5, 0.4, 0.1; 0.1, 0.4, 0.5', o: '1, 2, 3' }); await see('trellis', '0.0126'); await set('trellis', { mode: 'f' }); await see('trellis', '0.03539');
    await set('bigram', { k: '1' }); await see('bigram', 'P(you'); await set('conv', { I: '400', L: '10, 5, 0, 1' }); await see('conv', '79'); await see('wer', '50%'); await see('attention', '1.646, 1.555'); await see('ctc', '5 of 27', '0.414');
    for (const k of ['Emit next symbol', 'Emit blank', 'Emit next symbol', 'Emit next symbol', 'Emit blank', 'Emit blank']) await press('rnnt', k); await see('rnnt', 'You reached the end', '20', '10'); await press('rnnt', 'Start again'); await see('rnnt', 'nothing yet');
    await see('rvq', '2.4, 1.3'); await see('tokens', '4,000', '4 kbit/s'); await set('lengthreg', { a: '2' }); await see('lengthreg', '26 frames'); await see('eer', '10.6%'); await see('pit', '1.5, the smaller one'); await see('softmax', '0.659', '0.417');
    return [p, `21 widgets, ${n} sound buttons`];
  },
  async phone() { const a = await S.mock({ width: 390, height: 844 }); assert.deepEqual(a[0].errs, []); const x = await S.pages({ width: 390, height: 844 }); await go(x[0], 'index.html'); await x[0].click('#menu'); await x[0].click('.side a[href="practice.html"]'); assert.ok(await x[0].$('#pv')); return [x[0], a[1] + '; ' + x[1]]; }
};
let bad = 0; await Promise.all((only ? [only] : Object.keys(S)).map(async k => { try { const [p, m] = await S[k](); assert.deepEqual(p.errs, []); console.log('PASS', k, m); } catch (e) { bad = 1; console.log('FAIL', k, String(e.stack).slice(0, 900), last?.errs); } })); await b.close(); process.exit(bad);
