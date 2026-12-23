/* Pure logic: selection, grading. No DOM, so Node tests can load it. */
(function (root, f) { if (typeof module === 'object' && module.exports) module.exports = f(); else root.Core = f(); })(typeof self !== 'undefined' ? self : this, function () {
  function rng(seed) { let h = 2166136261; for (const c of String(seed)) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return () => { h += 0x6D2B79F5; let t = h; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function shuffle(a, r) { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  /* A unit is one standalone question or one whole comprehension group. Units are never split. */
  function units(qs) {
    const m = new Map();
    for (const q of qs) { const k = q.g || q.id; if (!m.has(k)) m.set(k, { k, g: q.g || null, qs: [], marks: 0, paper: q.p, w: q.w, x: q.x }); const u = m.get(k); u.qs.push(q); u.marks += q.m; }
    return [...m.values()].map(u => ({ ...u, fams: [...new Set(u.qs.map(q => q.fam))], tops: u.qs.reduce((o, q) => (o[q.top] = (o[q.top] || 0) + q.m, o), {}), types: u.qs.reduce((o, q) => (o[q.t] = (o[q.t] || 0) + q.m, o), {}) }));
  }
  const share = (us, key) => { const o = {}; let n = 0; for (const u of us) for (const k in u[key]) { o[k] = (o[k] || 0) + u[key][k]; n += u[key][k]; } for (const k in o) o[k] /= n || 1; return o; };
  const dist = (a, b) => { let d = 0; for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) d += Math.abs((a[k] || 0) - (b[k] || 0)); return d; };
  /* Build a paper: many weighted random fills, keep the one closest to the target marks, topic mix and type mix. */
  function pick(pool, { marks, topics, types, seed, tries = 260, balance = true, slack = 6 }) {
    const r = rng(seed); let best = null, bestS = Infinity;
    for (let t = 0; t < tries; t++) {
      const order = pool.map(u => [Math.pow(r(), 1 / (balance ? u.w || 1 : 1)), u]).sort((a, b) => b[0] - a[0]).map(x => x[1]);
      const got = [], fams = new Set(), tt = {}; let sum = 0;
      for (const u of order) {
        if (sum + u.marks > marks + (marks < 15 ? 1 : 0)) continue; if (u.fams.some(f => fams.has(f))) continue;
        if (balance && topics) { let over = false; for (const k in u.tops) if ((tt[k] || 0) + u.tops[k] > (topics[k] || 0) * marks + slack) over = true; if (over) continue; }
        got.push(u); u.fams.forEach(f => fams.add(f)); sum += u.marks; for (const k in u.tops) tt[k] = (tt[k] || 0) + u.tops[k]; if (sum >= marks) break;
      }
      const s = Math.abs(marks - sum) * 0.6 + (balance && topics ? dist(share(got, 'tops'), topics) * 6 : 0) + (balance && types ? dist(share(got, 'types'), types) * 3 : 0);
      if (got.length && s < bestS) { best = got; bestS = s; }
    }
    if (!best && pool.length) best = [shuffle(pool, r).sort((a, b) => a.marks - b.marks)[0]]; /* every question is longer than the length asked for: give the shortest */
    return shuffle(best || [], r);
  }
  function number(s) { s = String(s ?? '').trim().replace(/[,\s]/g, '').replace(/\u2212/g, '-'); const N = '[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?'; if (new RegExp(`^${N}$`, 'i').test(s)) return Number(s); const m = s.match(new RegExp(`^(${N})/(${N})$`, 'i')); return m && Number(m[2]) !== 0 ? Number(m[1]) / Number(m[2]) : NaN; }
  /* Answers: mcq = ['A'];  num = {0:'160',1:'0.6'} by part;  open = {t: notes, done: answered on paper, k: [ticked points], m: marked} */
  const answered = (q, a) => !a ? false : q.t === 'num' ? Object.values(a).some(v => String(v ?? '').trim() !== '') : q.t === 'open' ? !!(String(a.t || '').trim() || a.done || a.m) : Array.isArray(a) && a.length > 0;
  const hit = (p, s) => { const v = number(s), e = 1e-9 + Math.abs(p.hi) * 1e-9; return Number.isFinite(v) && ((v >= p.lo - e && v <= p.hi + e) || (p.alo !== undefined && v >= p.alo - e && v <= p.ahi + e)); };
  const r2 = x => Math.round(x * 100) / 100;
  function grade(q, a) {
    if (!answered(q, a)) return { s: 0, st: 'skipped' };
    if (q.t === 'num') { const s = r2(q.parts.reduce((n, p, i) => n + (hit(p, a[i]) ? p.m : 0), 0)); return { s, st: s >= q.m - 1e-9 ? 'right' : s ? 'partial' : 'wrong' }; }
    if (q.t === 'open') { if (!a.m) return { s: 0, st: 'unmarked' }; const s = r2((a.k || []).reduce((n, i) => n + (q.pts[i]?.[0] || 0), 0)); return { s, st: s >= q.m - 1e-9 ? 'right' : s ? 'partial' : 'wrong' }; }
    const ok = a.length === 1 && (q.a.includes(a[0]) || (q.alt || []).includes(a[0])); return { s: ok ? q.m : 0, st: ok ? 'right' : 'wrong' };
  }
  /* good enough to leave the mistakes list: full marks, or at least three quarters of a written or multi-part answer */
  const passed = (q, a) => { const g = grade(q, a); return g.st === 'right' || (g.st === 'partial' && g.s >= q.m * 0.75); };
  return { rng, shuffle, units, share, dist, pick, number, answered, hit, grade, passed };
});
