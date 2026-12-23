// node scripts/widget_shots.mjs   : draws every widget in Chrome at desktop and phone width, reports errors, saves .work/shots/w-NAME-WIDTH.png
import { chromium } from 'playwright-core'; import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
const T = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.svg': 'image/svg+xml' };
const srv = http.createServer((q, r) => fs.readFile(path.join('_site', path.normalize(new URL(q.url, 'http://x').pathname)), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': T[path.extname(q.url.split('?')[0])] || 'application/octet-stream' }); r.end(d); }));
await new Promise(k => srv.listen(0, '127.0.0.1', k)); fs.mkdirSync('.work/shots', { recursive: true });
const b = await chromium.launch({ channel: 'chrome' }); let bad = 0; const say = (...a) => { bad++; console.log(...a); };
await Promise.all([1280, 390].map(async w => {
  const p = await b.newPage({ viewport: { width: w, height: 900 } }); p.on('pageerror', e => say(w, 'ERR', String(e.stack).slice(0, 300))); p.on('console', m => m.type() === 'error' && say(w, m.text()));
  await p.goto(`http://127.0.0.1:${srv.address().port}/playground.html`); const ws = await p.$$('.widget'), over = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth); console.log(w, ws.length, 'widgets'); if (over > 1) say(w, 'scrolls sideways by', over);
  for (const x of ws) { const n = await x.getAttribute('data-w'); await x.scrollIntoViewIfNeeded(); const t = await x.innerText(); if (/NaN|undefined/.test(t) || t.length < 40) say(w, n, 'BAD', t.slice(0, 100)); await x.screenshot({ path: `.work/shots/w-${n}-${w}.png` }); }
}));
await b.close(); srv.close(); process.exit(bad ? 1 : 0);
