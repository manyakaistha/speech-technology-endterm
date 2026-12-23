// node scripts/lesson_shots.mjs WIDTH TOPIC [...]   : pictures of built lessons and their diagrams, into .work/shots/ (needs npm run build first)
import { chromium } from 'playwright-core';
const [, , w, ...ids] = process.argv, b = await chromium.launch({ channel: 'chrome' });
await Promise.all(ids.map(async id => {
  const p = await b.newPage({ viewport: { width: +w, height: 900 } }); await p.goto('file://' + process.cwd() + `/_site/learn-${id}.html`); await p.waitForTimeout(1500); let i = 0;
  for (const f of await p.$$('article > figure')) await f.screenshot({ path: `.work/shots/f-${id}-${++i}-${w}.png` });
  await p.screenshot({ path: `.work/shots/l-${id}-${w}.png`, clip: { x: 0, y: 0, width: +w, height: 6000 }, fullPage: true });
  console.log(id, i, 'figures, sideways', await p.evaluate(() => document.documentElement.scrollWidth - innerWidth));
}));
await b.close();
