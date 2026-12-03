const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const input = process.argv[2];
  const output = process.argv[3];
  if (!input || !output) throw new Error('usage: node render_pdf.js input.html output.pdf');
  const browser = await chromium.launch({headless: true, executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(input), {waitUntil: 'networkidle'});
  await page.pdf({path: path.resolve(output), format: 'A4', printBackground: true, preferCSSPageSize: true,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font:8px system-ui;color:#64748b;width:100%;text-align:center"><span class="title"></span> · <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: {top:'0', right:'0', bottom:'0', left:'0'}});
  await browser.close();
})();
