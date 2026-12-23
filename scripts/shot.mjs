// node scripts/shot.mjs OUT.png WIDTH FILE.svg [...]   Contact sheet of pictures drawn by Chrome, for checking diagrams by eye.
const sheet = `.work/tmp/sheet-${process.pid}.html`; import { chromium } from 'playwright-core'; import path from 'node:path'; import fs from 'node:fs';
const [, , out, width, ...files] = process.argv, b = await chromium.launch({ channel: 'chrome' }), p = await b.newPage({ viewport: { width: +width, height: 900 } });
fs.writeFileSync(sheet, `<body style="margin:8px;background:#444;color:#fff;font:14px sans-serif;display:grid;grid-template-columns:1fr 1fr;gap:10px">${files.map(f => `<div>${path.basename(f)}<img style="width:100%;display:block" src="file://${path.resolve(f)}"></div>`).join('')}`);
await p.goto('file://' + path.resolve(sheet)); await p.screenshot({ path: out, fullPage: true }); await b.close();
