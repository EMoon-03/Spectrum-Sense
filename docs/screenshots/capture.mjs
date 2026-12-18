// Takes the README's screenshots of the running app.
//
//   1. Start the API and the site (see "Running it" in the README):
//        cd backend  && uvicorn app.main:app --port 8000
//        cd frontend && npm run build && npx next start -p 3000
//   2. In an empty folder: npm i playwright-core, copy this file there, then
//        node capture.mjs out/
//      CHROME_PATH names the Chrome or Chromium to drive (default
//      /usr/bin/google-chrome) and SITE_URL the site (default localhost:3000).
//   3. Copy out/*.png over docs/screenshots/. The README's copies are these
//      resized to 1,800 pixels wide (the spectrogram is kept as taken).
//
// Retake them when the model changes: every number in them is measured.
import { chromium } from "playwright-core";
const SITE = process.env.SITE_URL ?? "http://localhost:3000";
const out = process.argv[2] ?? "final";
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const ctx = await browser.newContext({ viewport: { width: 1200, height: 900 }, deviceScaleFactor: 2 });
const page = await ctx.newPage();
// Page-coordinate box of the first visible element whose own text starts with `text`.
const box = (text) => page.evaluate((t) => {
  const el = [...document.querySelectorAll("body *")]
    .find((e) => e.offsetParent && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().startsWith(t)));
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { top: r.top + scrollY, bottom: r.bottom + scrollY, left: r.left, right: r.right };
}, text);
// The bordered card (nearest ancestor with a border) around that text.
const card = (text) => page.evaluate((t) => {
  let el = [...document.querySelectorAll("body *")]
    .find((e) => e.offsetParent && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().startsWith(t)));
  while (el && !(parseFloat(getComputedStyle(el).borderTopWidth) > 0 && el.getBoundingClientRect().width > 300)) el = el.parentElement;
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { top: r.top + scrollY, bottom: r.bottom + scrollY, left: r.left, right: r.right };
}, text);
const clip = async (name, top, bottom, pad = 12) => {
  await page.waitForTimeout(600);
  const y = Math.max(0, Math.round(top - pad));
  await page.screenshot({ path: `${out}/${name}.png`, fullPage: true, clip: { x: 0, y, width: 1200, height: Math.round(bottom + pad) - y } });
};
const report = {};

// 1. Explore: a simulated QPSK window, named, with its reasons and plots.
await page.goto(SITE + "/explore?signal=QPSK&snr=12&seed=7", { waitUntil: "networkidle" });
report.explore = await page.evaluate(() => document.body.innerText.match(/The model names[^\n]+|Uncertain because[^\n]+/)?.[0]);
await clip("explore", 12, (await card("Why this answer")).bottom + 12);
await clip("explore-plots", (await card("I (solid) and Q")).top, (await card("FFT magnitude")).bottom);

// 2. Analyze: the bundled real recording, resampled to 8 samples per symbol.
await page.goto(SITE + "/analyze", { waitUntil: "networkidle" });
await page.getByRole("button", { name: /bundled satellite recording/ }).click();
await page.waitForSelector("#prepare-symbol-rate", { timeout: 30000 });
// The app measures the symbol rate; one click resamples to the model's timing.
await page.getByRole("button", { name: "Use the measured rate" }).click();
await page.waitForFunction(() => /8 samples per symbol \(the model expects 8\)/.test(document.body.innerText), null, { timeout: 30000 });
report.timeline = await page.evaluate(() => document.body.innerText.match(/The timeline shows[^\n]+/)?.[0]);
await clip("analyze-timeline", (await box("Every window")).top, (await card("Windows per decision")).bottom);
await clip("analyze-prepare", (await card("Prepare the recording")).top, (await card("Prepare the recording")).bottom);
await clip("analyze-spectrogram", (await card("Spectrogram:")).top, (await card("Spectrogram:")).bottom);
await clip("analyze-uncertain", (await box("One window")).top, (await card("Why this answer")).bottom);
// A window inside a packet, named QPSK.
await page.locator("#window-number").fill("3");
await page.locator("#window-number").press("Enter");
await page.waitForFunction(() => /starts at sample 2,048/.test(document.body.innerText), null, { timeout: 15000 }).catch(() => {});
report.window3 = await page.evaluate(() => document.body.innerText.match(/The model names[^\n]+|Uncertain because[^\n]+/)?.[0]);
await clip("analyze-named", (await box("One window")).top, (await card("Why this answer")).bottom);

// 3. Model: what it measured about itself.
await page.goto(SITE + "/model", { waitUntil: "networkidle" });
await clip("model", (await box("Held-out test captures")).top, (await card("By SNR band")).bottom);
await clip("model-probes", (await box("The “uncertain” answer")).top, (await box("Training settings")).top - 40);
console.log(JSON.stringify(report, null, 1));
await browser.close();
