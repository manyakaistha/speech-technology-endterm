// Validate one worker file: node scripts/check_worker.mjs PAPER [second]   (coverage, maths renders, numbers recompute, marking points add up)
import fs from 'node:fs'; import katex from 'katex'; import { spawnSync } from 'node:child_process';
const [paper, mode] = process.argv.slice(2), errs = [], second = mode === 'second', E = (w, t) => errs.push(`${w}: ${t}`);
const src = JSON.parse(fs.readFileSync(`.work/src/${paper}.json`, 'utf8')); let out;
try { out = JSON.parse(fs.readFileSync(`.work/${second ? 'second' : 'out'}/${paper}.json`, 'utf8')); } catch (e) { console.log('INVALID JSON:', e.message); process.exit(1); }
function math(s, w) {
  if (typeof s !== 'string' || !s.trim()) return E(w, 'missing text');
  if (/[\u0008\u000c\u0009\u000b]/.test(s)) E(w, 'control character: a LaTeX backslash was eaten by an escape such as \\t or \\f');
  const t = s.replace(/\\\$/g, ''); if ((t.match(/\$/g) || []).length % 2) E(w, 'unbalanced $');
  for (const m of t.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g)) try { katex.renderToString(m[1] ?? m[2], { throwOnError: true, displayMode: !!m[1], strict: false }); } catch (e) { E(w, 'KaTeX: ' + e.message.slice(0, 140)); }
  if (/\\(frac|times|sum|begin|mathbf|sigma|eta|cdot|alpha|gamma)\b/.test(t.replace(/\$\$[\s\S]+?\$\$|\$[^$]+?\$/g, ''))) E(w, 'LaTeX command outside $...$');
  if (/\u2014/.test(s)) E(w, 'em dash');
}
const Q = new Map((out.questions || []).map(q => [q.id, q])), code = [];
for (const s of src.questions.filter(q => !q.same)) {
  const q = Q.get(s.id), w = s.id; if (!q) { E(w, 'missing'); continue; }
  if (second) { if (!q.reasoning) E(w, 'reasoning missing'); if (s.type === 'mcq' ? !q.letters?.length : s.type === 'num' ? !Object.keys(q.values || {}).length : !q.answer) E(w, 'answer missing'); continue; }
  math(q.stem, w + ' stem'); math(q.solution, w + ' solution'); if ((q.solution || '').length < 250) E(w, 'solution too thin'); if (!Array.isArray(q.tags) || !q.tags.length) E(w, 'tags missing');
  for (const k of ['figure', 'solution_figure']) if (q[k]) { if (!fs.existsSync(q[k])) E(w, k + ' file missing'); if (!q[k + '_alt']) E(w, k + '_alt missing'); }
  if (s.type === 'mcq') { const L = Object.keys(q.options || {}); if (L.length < 2) E(w, 'options missing'); for (const l of L) { math(q.options[l], `${w} option ${l}`); math(q.option_notes?.[l], `${w} note ${l}`); } if (q.letters?.length !== 1 || !L.includes(q.letters[0])) E(w, 'letters must name one option'); math(q.write, w + ' write'); }
  if (s.type === 'num') { const p = q.parts || []; if (!p.length) E(w, 'parts missing'); if (Math.abs(p.reduce((a, x) => a + x.marks, 0) - s.marks) > 1e-9) E(w, `part marks must add to ${s.marks}`); p.forEach(x => { math(x.label, w + ' part label'); if (typeof x.value !== 'number') E(w, 'part value must be a number'); }); if (!q.code) E(w, 'code missing'); else code.push([w, q.code, p.map(x => x.value)]); }
  if (s.type === 'open') { const p = q.points || []; if (!p.length) E(w, 'points missing'); if (Math.abs(p.reduce((a, x) => a + x.marks, 0) - s.marks) > 1e-9) E(w, `points must add to ${s.marks}`); p.forEach(x => { math(x.text, w + ' point'); if (x.marks % 0.5) E(w, 'points in steps of 0.5'); }); if (q.code) code.push([w, q.code, null]); }
}
for (const [w, c, v] of code) { const r = spawnSync('python3', ['-I', '-c', c + '\nimport json\nprint("\\n@@"+json.dumps([float(x) for x in (ans if isinstance(ans,(list,tuple)) else [ans])]))'], { encoding: 'utf8', timeout: 15000 }), m = r.stdout?.match(/@@(.*)/); if (!m) E(w, 'code failed: ' + (r.stderr || '').trim().split('\n').pop()); else if (v) { const g = JSON.parse(m[1]); if (g.length !== v.length) E(w, `code gives ${g.length} numbers for ${v.length} parts`); g.forEach((x, i) => { if (Math.abs(x - v[i]) > Math.max(0.006, Math.abs(v[i]) * 0.002)) E(w, `code gives ${x}, part says ${v[i]}`); }); } }
for (const id of Q.keys()) if (!src.questions.some(s => s.id === id && !s.same)) E(id, 'not asked for');
console.log(errs.length ? errs.join('\n') + `\n${errs.length} problem(s)` : `VALID ${paper}${second ? ' second' : ''}: ${Q.size} questions`); process.exit(errs.length ? 1 : 0);
