const puppeteer = require('/home/whu/workspace/servers/chatgpt-browser/node_modules/puppeteer-core');
const fs = require('fs');
(async () => {
  const b = await puppeteer.connect({ browserURL: 'http://127.0.0.1:9223', defaultViewport: null });
  const p = await b.newPage();
  const errs = [];
  p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  await p.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 1 });
  await p.goto('http://127.0.0.1:8765/', { waitUntil: 'networkidle0', timeout: 60000 });
  await new Promise(r => setTimeout(r, 2500));
  const info = await p.evaluate(() => {
    const secs = [...document.querySelectorAll('section')].map(s => ({ id: s.id, top: Math.round(s.offsetTop), h: Math.round(s.offsetHeight) }));
    return {
      title: document.title,
      h1: document.querySelector('h1').innerText,
      secs,
      katex: document.querySelectorAll('.katex').length,
      katexErr: document.querySelectorAll('.katex-error').length,
      imgs: [...document.images].map(i => ({ src: i.getAttribute('src'), w: i.naturalWidth, h: i.naturalHeight })),
      bw: document.body.scrollWidth, iw: window.innerWidth, bh: document.body.scrollHeight,
      reviewChars: (document.getElementById('review-text') || {}).innerText ? document.getElementById('review-text').innerText.length : 0
    };
  });
  console.log(JSON.stringify(info, null, 1));
  console.log('ERRORS', JSON.stringify(errs));

  // full page screenshot (desktop)
  await p.screenshot({ path: '/tmp/report-desktop-full.png', fullPage: true });

  // section screenshots
  for (const id of ['frontier', 'math', 'arch', 'proto', 'review']) {
    const el = await p.$('#' + id);
    if (el) await el.screenshot({ path: `/tmp/report-${id}.png` });
  }

  // mobile
  await p.setViewport({ width: 390, height: 844, deviceScaleFactor: 1 });
  await p.goto('http://127.0.0.1:8765/', { waitUntil: 'networkidle0', timeout: 60000 });
  await new Promise(r => setTimeout(r, 2000));
  const minfo = await p.evaluate(() => ({
    bw: document.body.scrollWidth, iw: window.innerWidth, bh: document.body.scrollHeight,
    katex: document.querySelectorAll('.katex').length, kerr: document.querySelectorAll('.katex-error').length,
    overflow: [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > window.innerWidth + 2 && getComputedStyle(e).position !== 'fixed').slice(0, 8).map(e => e.tagName + '.' + (e.className || '').toString().slice(0, 30))
  }));
  console.log('MOBILE', JSON.stringify(minfo));
  await p.screenshot({ path: '/tmp/report-mobile-full.png', fullPage: true });
  await b.disconnect();
})().catch(e => { console.error('ERR', e.message); process.exit(1); });
