// Send a long question to ChatGPT (newlines flattened, inserted via execCommand) and fetch full reply.
// usage: node cg-review.js <question.md> <out.txt> [timeoutSec]
const fs = require('fs');
const puppeteer = require('/home/whu/workspace/servers/chatgpt-browser/node_modules/puppeteer-core');

const QFILE = process.argv[2];
const OUTFILE = process.argv[3];
const CONTINUE = process.argv.includes('--continue');
const TIMEOUT = parseInt(process.argv[4] || '900', 10);
const question = fs.readFileSync(QFILE, 'utf8').replace(/\s*\n+\s*/g, ' ').trim();

const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const b = await puppeteer.connect({ browserURL: 'http://127.0.0.1:9222', defaultViewport: null });
  const pages = await b.pages();
  const p = pages.find(x => x.url().includes('chatgpt.com')) || pages[0];
  await p.bringToFront();

  if (!CONTINUE) {
    await p.evaluate(() => {
      const els = [...document.querySelectorAll('a, button')];
      const t = els.find(e => /新聊天|New chat/i.test(e.innerText || ''));
      if (t) t.click();
    });
    await sleep(2500);
  }

  const hasComposer = await p.evaluate(() => !![...document.querySelectorAll('div[data-testid="composer-textarea"], div.ql-editor, div[contenteditable="true"]')].find(el => el.getBoundingClientRect().width > 100));
  if (!hasComposer) { console.log('NO COMPOSER'); await p.screenshot({ path: '/tmp/cg-review-no-composer.png' }); process.exit(2); }
  await p.evaluate(() => {
    const el = [...document.querySelectorAll('div[data-testid="composer-textarea"], div.ql-editor, div[contenteditable="true"]')].find(el => el.getBoundingClientRect().width > 100);
    el.focus();
  });
  await sleep(400);

  // Insert as one block: no Enter keystrokes, so the composer cannot send mid-text.
  await p.evaluate((text) => {
    const el = [...document.querySelectorAll('div[data-testid="composer-textarea"], div.ql-editor, div[contenteditable="true"]')].find(el => el.getBoundingClientRect().width > 100);
    el.focus();
    document.execCommand('insertText', false, text);
  }, question);
  await sleep(1200);

  const got = await p.evaluate(() => {
    const el = [...document.querySelectorAll('div[data-testid="composer-textarea"], div.ql-editor, div[contenteditable="true"]')].find(el => el.getBoundingClientRect().width > 100);
    return (el.innerText || '').length;
  });
  console.log('inserted chars=', got, 'expected=', question.length);
  if (got < question.length * 0.9) { console.log('INSERT_TRUNCATED'); await p.screenshot({ path: '/tmp/cg-review-truncated.png' }); process.exit(4); }

  await p.keyboard.press('Enter');
  console.log('sent at', new Date().toISOString());

  let convId = null;
  for (let i = 0; i < 60 && !convId; i++) {
    await sleep(1000);
    const m = (await p.url()).match(/\/c\/([0-9a-f-]{36})/);
    if (m) convId = m[1];
  }
  console.log('convId=', convId || '(none)');

  const started = Date.now();
  let best = '', stable = 0, lastLen = -1;
  while ((Date.now() - started) / 1000 < TIMEOUT) {
    await sleep(6000);
    let txt = '';
    try {
      txt = await p.evaluate(async () => {
        const s = await (await fetch('/api/auth/session')).json();
        if (!s.accessToken) return 'NO_TOKEN';
        const m = location.pathname.match(/\/c\/([0-9a-f-]{36})/);
        if (!m) return '';
        const r = await fetch('/backend-api/conversation/' + m[1], { headers: { authorization: 'Bearer ' + s.accessToken } });
        if (!r.ok) return 'HTTP_' + r.status;
        const j = await r.json();
        const msgs = Object.values(j.mapping || {})
          .map(n => n.message)
          .filter(x => x && x.author && x.author.role === 'assistant' && x.content && x.content.content_type === 'text')
          .map(x => (x.content.parts || []).join(''));
        return msgs.length ? msgs.reduce((a, c) => (c.length > a.length ? c : a), '') : '';
      });
    } catch (e) { txt = 'EVAL_ERR:' + e.message; }
    if (txt.startsWith('NO_TOKEN') || txt.startsWith('HTTP_') || txt.startsWith('EVAL_ERR')) console.log('warn:', txt.slice(0, 120));
    const len = txt.length;
    console.log('poll', Math.round((Date.now() - started) / 1000) + 's', 'len=' + len);
    if (len === lastLen) stable++; else stable = 0;
    lastLen = len;
    if (len > 300) best = txt;
    // Long reviews need >2500 chars; a short answer is treated as a refusal, keep waiting.
    if (best.length > (CONTINUE ? 300 : 2500) && stable >= 4) break;
  }

  fs.writeFileSync(OUTFILE, best, 'utf8');
  console.log('saved', OUTFILE, 'chars=', best.length);
  await p.screenshot({ path: '/tmp/cg-review-final.png' });
  await b.disconnect();
  process.exit(best.length > (CONTINUE ? 300 : 2500) ? 0 : 3);
})().catch(e => { console.error('ERR', e.message); process.exit(1); });
