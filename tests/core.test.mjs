// node --test tests/   : grading and paper-building rules, against the real question bank
import test from 'node:test'; import assert from 'node:assert/strict'; import fs from 'node:fs'; import { createRequire } from 'node:module';
const C = createRequire(import.meta.url)('../site-assets/core.js'), B = JSON.parse(fs.readFileSync('data/bank.json', 'utf8')), near = (a, b, m) => assert.ok(Math.abs(a - b) < .011, `${m}: ${a}, want ${b}`);
test('every worked answer scores full marks, and a wrong one scores zero', () => {
  for (const q of B.questions) {
    if (q.t === 'mcq') { for (const l of [...q.a, ...(q.alt || [])]) assert.equal(C.grade(q, [l]).s, q.m, q.id); for (const [l] of q.o) if (!q.a.includes(l) && !(q.alt || []).includes(l)) assert.equal(C.grade(q, [l]).s, 0, q.id); }
    if (q.t === 'num') { near(C.grade(q, Object.fromEntries(q.parts.map((p, i) => [i, String(p.v)]))).s, q.m, q.id); assert.equal(C.grade(q, Object.fromEntries(q.parts.map((p, i) => [i, String(p.v + 1e6)]))).s, 0, q.id); if (q.parts.length > 1) { const g = C.grade(q, { 0: String(q.parts[0].v) }); assert.equal(g.st, 'partial'); near(g.s, q.parts[0].m, q.id); } }
    if (q.t === 'open') { near(C.grade(q, { m: true, k: q.pts.map((_, i) => i) }).s, q.m, q.id); assert.equal(C.grade(q, { m: true, k: [] }).s, 0, q.id); assert.equal(C.grade(q, { t: 'text' }).st, 'unmarked', q.id); }
  }
});
test('number entry', () => { for (const [s, v] of [['0.25', .25], ['1/4', .25], ['-.5', -.5], ['\u22120.1', -.1], ['1,048,576', 1048576], ['1e3', 1000], [' 7 ', 7]]) assert.equal(C.number(s), v); for (const s of ['', 'abc', '1/0', '2..3']) assert.ok(Number.isNaN(C.number(s)), s); });
test('a rounded answer is accepted, a different one is not', () => { const p = { v: .598688, lo: .5915, hi: .6059 }; for (const s of ['0.6', '0.599', '.5987']) assert.ok(C.hit(p, s), s); for (const s of ['0.55', '0.65', '']) assert.ok(!C.hit(p, s), s); });
test('mock papers: marks, no repeated pattern, close to the real mix', () => {
  const us = C.units(B.questions.filter(q => !q.x && !q.same && !q.alt)), off = [], seen = new Set();
  for (let i = 0; i < 25; i++) {
    const p = C.pick(us, { marks: 25, topics: B.blueprint.topics, types: B.blueprint.types, seed: 's' + i }), m = p.reduce((s, u) => s + u.marks, 0), f = p.flatMap(u => u.fams);
    assert.ok(m >= 23 && m <= 25, 'marks ' + m); assert.equal(new Set(f).size, f.length); off.push(C.dist(C.share(p, 'tops'), B.blueprint.topics) / 2); p.forEach(u => seen.add(u.k));
  }
  const avg = off.reduce((a, b) => a + b) / off.length; assert.ok(avg < .35, 'topic mix off by ' + avg); console.log(`average share of marks in the wrong topic: ${avg.toFixed(3)}; 25 mocks used ${seen.size} of ${us.length} questions`);
});
test('bank is complete', () => { for (const q of B.questions) { assert.ok(q.s && q.sol && q.fam && q.top && q.l, q.id); if (q.o) for (const [l] of q.o) assert.ok(q.w8[l], q.id + l); if (q.t === 'mcq') assert.ok(q.wr, q.id); if (q.pts) near(q.pts.reduce((s, p) => s + p[0], 0), q.m, q.id); if (q.parts) near(q.parts.reduce((s, p) => s + p.m, 0), q.m, q.id); for (const f of [q.f, q.sf]) if (f) assert.ok(fs.existsSync('site-assets/' + f.replace('assets/', '')), f); }
  for (const p of B.papers) { const qs = B.questions.filter(q => q.p === p.id); assert.equal(qs.length, p.count, p.id); assert.equal(qs.reduce((s, q) => s + q.m, 0), p.marks, p.id); } });
test('a repeated question carries the same answer as its first copy', () => { const by = Object.fromEntries(B.questions.map(q => [q.id, q])); for (const q of B.questions) if (q.same) { assert.equal(by[q.same].sol, q.sol, q.id); assert.deepEqual(by[q.same].a, q.a); } });
test('a topic whose only question is longer than asked still gives that question', () => { const us = C.units(B.questions.filter(q => q.id === 'D23A_9')); assert.equal(C.pick(us, { marks: 5, topics: { tts: 1 }, seed: 'a', balance: false }).length, 1); });
