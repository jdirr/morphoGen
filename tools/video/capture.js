// The shots of the graphical interface for the demonstration video (tools/video):
// a short study driven in the page of a running `morphogen gui`, recorded frame by frame.
// Run by tools/video/make_video.py, which starts the server:
//
//     node tools/video/capture.js http://127.0.0.1:8765/ <folder>
//
// Each screenshot is taken only when the page changes (typing, scrolling, turning the 3D
// view, a result); the motions of the camera and of the pointer are written as key frames
// in <folder>/<shot>.json and drawn by compose.py, whose clock is that of the video (the
// waits of the computations are cut, and the video says how long they took).
//
// Needs Node.js and Playwright (with its Chromium): a developer's tool, not a dependency.
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

// The viewport of the page and the shape of the window of the video that shows it
// (compose.py: WINDOW), so that the camera frames what it shows without bars.
const VIEW = { width: 1440, height: 1284 };
const ASPECT = 1032 / 920;
const SCALE = 2; // device pixels per CSS pixel: sharp when the camera zooms in

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);

class Shot {
  constructor(page, folder, name) {
    this.page = page;
    this.folder = folder;
    this.name = name;
    this.T = 0; // the clock of the video, in seconds
    this.frames = [];
    this.cursor = [];
    this.clicks = [];
    this.camera = [];
    this.captions = [];
    this.badges = [];
    this.n = 0;
  }

  async start(state) {
    // the pointer and the camera where the previous shot left them
    this.pos = { ...state.pos };
    this.cam = { ...state.cam };
    this.cursor.push({ t: 0, ...this.pos });
    this.camera.push({ t: 0, ...this.cam });
    await this.snap();
  }

  state() {
    return { pos: { ...this.pos }, cam: { ...this.cam } };
  }

  async snap(dt = 0) {
    // a screenshot of the page, shown from now on; then the clock moves by dt
    const file = `${this.name}_${String(this.n++).padStart(4, '0')}.png`;
    await this.page.screenshot({ path: path.join(this.folder, file) });
    this.frames.push({ t: +this.T.toFixed(4), img: file, url: this.page.url() });
    this.T += dt;
  }

  hold(dt) {
    this.T += dt;
  }

  caption(kicker, text) {
    this.captions.push({ t: +this.T.toFixed(4), kicker, text });
  }

  async frame() {
    // two frames of the page: what the last action drew is on the screen
    await this.page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  }

  // -- the camera: its centre (x, y) and its width w, in CSS pixels of the viewport ------
  camTo(x, y, w, dur = 0.8) {
    w = Math.min(w, VIEW.width, VIEW.height * ASPECT);
    const h = w / ASPECT;
    x = Math.min(Math.max(x, w / 2), VIEW.width - w / 2);
    y = Math.min(Math.max(y, h / 2), VIEW.height - h / 2);
    this.camera.push({ t: +this.T.toFixed(4), ...this.cam });
    this.cam = { x, y, w };
    this.camera.push({ t: +(this.T + dur).toFixed(4), ...this.cam });
  }

  async box(target) {
    const loc = typeof target === 'string' ? this.page.locator(target).first() : target;
    const bb = await loc.boundingBox();
    if (!bb) throw new Error(`not on the page: ${target}`);
    return bb;
  }

  async camOn(target, { pad = 24, dur = 0.8, minW = 520, extra = null, maxH = null } = {}) {
    // the camera on an element (or a box {x, y, width, height}), with a margin around it;
    // maxH: only the top of a tall element
    let bb = target.width !== undefined ? target : await this.box(target);
    if (extra) {
      const b2 = extra.width !== undefined ? extra : await this.box(extra);
      const x0 = Math.min(bb.x, b2.x), y0 = Math.min(bb.y, b2.y);
      const x1 = Math.max(bb.x + bb.width, b2.x + b2.width), y1 = Math.max(bb.y + bb.height, b2.y + b2.height);
      bb = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
    }
    if (maxH && bb.height > maxH) bb = { ...bb, height: maxH };
    const w = Math.max(minW, bb.width + 2 * pad, (bb.height + 2 * pad) * ASPECT);
    this.camTo(bb.x + bb.width / 2, bb.y + bb.height / 2, w, dur);
  }

  // -- the pointer --------------------------------------------------------------------------
  async move(x, y, dur = 0.55) {
    this.cursor.push({ t: +this.T.toFixed(4), ...this.pos });
    this.pos = { x, y };
    this.cursor.push({ t: +(this.T + dur).toFixed(4), x, y });
    this.T += dur;
    await this.page.mouse.move(x, y); // the hover of the page
  }

  async moveTo(target, { dur = 0.55, dx = 0.5, dy = 0.5 } = {}) {
    const bb = await this.box(target);
    await this.move(bb.x + bb.width * dx, bb.y + bb.height * dy, dur);
  }

  async click(target, { dur = 0.55, after = 0.35, dx = 0.5, dy = 0.5, snap = true } = {}) {
    await this.moveTo(target, { dur, dx, dy });
    this.clicks.push({ t: +this.T.toFixed(4), ...this.pos });
    await this.page.mouse.click(this.pos.x, this.pos.y);
    if (snap) {
      await sleep(120);
      await this.frame();
      await this.snap(after);
    }
  }

  async type(text, cps = 13) {
    for (const ch of text) {
      await this.page.keyboard.type(ch);
      await sleep(30);
      await this.frame();
      await this.snap(1 / cps);
    }
  }

  async select(target, value, { dur = 0.55, after = 0.4 } = {}) {
    // a choice in a menu: the pointer clicks it, the page takes the value (the menus of
    // the system do not show in screenshots)
    await this.moveTo(target, { dur });
    this.clicks.push({ t: +this.T.toFixed(4), ...this.pos });
    const loc = typeof target === 'string' ? this.page.locator(target).first() : target;
    await loc.selectOption(value);
    await sleep(150);
    await this.frame();
    await this.snap(after);
  }

  async scrollTo(top, { dur = 0.8, fps = 30 } = {}) {
    // the page scrolled to `top` (or by a block whose top it brings to `top` pixels)
    const from = await this.page.evaluate(() => window.scrollY);
    const n = Math.max(2, Math.round(dur * fps));
    for (let i = 1; i <= n; i++) {
      const y = from + (top - from) * ease(i / n);
      await this.page.evaluate((v) => window.scrollTo(0, v), y);
      await this.frame();
      await this.snap(1 / fps);
    }
  }

  async scrollToShow(target, { margin = 80, dur = 0.8 } = {}) {
    const bb = await this.box(target);
    const y = await this.page.evaluate(() => window.scrollY);
    await this.scrollTo(Math.max(0, y + bb.y - margin), { dur });
  }

  async drag(target, { dx = 4, dy = 0.8, dur = 2.5, fps = 30 } = {}) {
    // the 3D view turned by the pointer, a frame of the video at each move
    const bb = await this.box(target);
    const x0 = bb.x + bb.width * 0.45, y0 = bb.y + bb.height * 0.5;
    await this.move(x0, y0, 0.45);
    await this.page.mouse.down();
    const n = Math.round(dur * fps);
    for (let i = 1; i <= n; i++) {
      const s = Math.sin((Math.PI * i) / n); // slow at both ends
      this.pos = { x: this.pos.x + dx * 1.57 * s, y: this.pos.y + dy * 1.57 * s * Math.cos((Math.PI * i) / n) };
      this.cursor.push({ t: +this.T.toFixed(4), ...this.pos });
      await this.page.mouse.move(this.pos.x, this.pos.y);
      await this.frame();
      await this.snap(1 / fps);
    }
    await this.page.mouse.up();
  }

  async computed(done, { show = 0.5 } = {}) {
    // a computation started: its progress shown, the wait cut, its duration told
    const t0 = Date.now();
    await sleep(300);
    await this.frame();
    await this.snap(show);
    await done();
    const seconds = (Date.now() - t0) / 1000;
    await sleep(400);
    await this.frame();
    this.badges.push({ t: +this.T.toFixed(4), until: +(this.T + 1.6).toFixed(4), seconds: +seconds.toFixed(1) });
    await this.snap();
    return seconds;
  }

  save() {
    const data = {
      name: this.name,
      viewport: VIEW,
      scale: SCALE,
      aspect: ASPECT,
      duration: +this.T.toFixed(4),
      frames: this.frames,
      cursor: this.cursor,
      clicks: this.clicks,
      camera: this.camera,
      captions: this.captions,
      badges: this.badges,
    };
    fs.writeFileSync(path.join(this.folder, `${this.name}.json`), JSON.stringify(data, null, 1));
    console.log(`${this.name}: ${this.frames.length} screenshots, ${this.T.toFixed(1)} s of video`);
  }
}

// -- the shots -----------------------------------------------------------------------------

async function shotCreate(page, folder, state) {
  const s = new Shot(page, folder, 'create');
  await s.start(state);
  s.caption('1 · CREATE', 'Pick one of 139 models');
  s.hold(1.0);
  await s.camOn('#gen-filter', { extra: '#gen-params', pad: 16, dur: 0.9, maxH: 560 });
  await s.click('#gen-filter', { dur: 0.7 });
  await s.type('gyroid');
  s.hold(0.35);
  await s.click('#gen-list button:text-is("tpms")', { dur: 0.5, after: 0.5 });
  s.caption('1 · CREATE', 'Set its parameters');
  const fraction = '#gen-params [data-name="volume_fraction"]';
  await s.camOn(fraction, { minW: 760, dur: 0.7, pad: 160 });
  await s.click(fraction, { dur: 0.6, dx: 0.85, after: 0.15 });
  await page.keyboard.press('Control+A');
  await s.type('0.25');
  s.hold(0.3);
  await s.camOn('#gen-go', { minW: 760, pad: 160, dur: 0.6 });
  await s.click('#gen-go', { dur: 0.6, after: 0 });
  s.caption('1 · CREATE', 'Generate it');
  await s.computed(async () => {
    await page.waitForSelector('#gen-out h3', { timeout: 300000 });
    // the 3D view below the sections, drawn before the result is shown
    await page.waitForSelector('#gen-out .v3d-msg[hidden]', { state: 'attached', timeout: 120000 }).catch(() => {});
  });
  await s.camOn('#gen-out', { pad: 12, dur: 0.9, maxH: 700 });
  s.hold(1.8);
  s.save();
  return s.state();
}

async function shot3d(page, folder, state, { out, caption, kicker, rotate = 2.6 }) {
  const s = new Shot(page, folder, 'view_' + out.replace('#', ''));
  await s.start(state);
  s.caption(kicker, caption);
  const slot = `${out} .v3d-slot`;
  await s.scrollToShow(slot, { margin: 70, dur: 0.9 });
  await page.waitForSelector(`${slot} .v3d-msg[hidden]`, { state: 'attached', timeout: 120000 });
  await s.frame();
  await s.snap(0.2);
  await s.camOn(`${slot} canvas`, { pad: 40, dur: 0.7, extra: `${slot} [data-v="phases"]` });
  await s.click(`${slot} input[data-phase="0"]`, { dur: 0.7, after: 0.3 });
  const c = await s.box(`${slot} canvas`);
  s.camTo(c.x + c.width / 2, c.y + c.height / 2, 600, 0.8); // closer, on the structure
  await s.drag(`${slot} canvas`, { dur: rotate });
  s.hold(0.4);
  s.save();
  return s.state();
}

async function shotSimulate(page, folder, state) {
  const s = new Shot(page, folder, 'simulate');
  await s.start(state);
  s.caption('3 · SIMULATE', 'Compute its properties');
  const send = '#gen-out .sendto button[data-to="simulate"]';
  await s.scrollToShow(send, { margin: 420, dur: 0.6 });
  await s.camOn(send, { minW: 900, dur: 0.6 });
  await s.click(send, { dur: 0.6, snap: false });
  await page.evaluate(() => window.scrollTo(0, 0)); // the tab from its top
  await s.frame();
  await s.camOn('#sim-source', { extra: '#sim-shape', minW: 640, pad: 24, dur: 0.6 });
  await s.snap(0.5);
  await s.select('#sim-method', 'fft', { dur: 0.6 });
  await s.click('#sim-shape', { dur: 0.5, dx: 0.8, after: 0.1 });
  await page.keyboard.press('Control+A');
  await s.type('96');
  s.hold(0.2);
  await s.camOn('#sim-go', { minW: 820, pad: 200, dur: 0.6 });
  await s.click('#sim-go', { dur: 0.6, after: 0 });
  await s.computed(async () => {
    await page.waitForFunction(() => {
      const o = document.getElementById('sim-out');
      return o && o.querySelector('h3') && /img|canvas/i.test(o.innerHTML) && !/Solving/.test(o.innerText);
    }, null, { timeout: 1800000 });
    await page.waitForSelector('#sim-out .v3d-msg[hidden]', { state: 'attached', timeout: 120000 }).catch(() => {});
  });
  await s.camOn('#sim-out', { pad: 12, dur: 0.8, maxH: 640 });
  s.hold(1.4);
  s.save();
  return s.state();
}

async function shotPrint(page, folder, state) {
  const s = new Shot(page, folder, 'print');
  await s.start(state);
  await s.scrollTo(0, { dur: 0.5 });
  s.camTo(560, 480, 1120, 0.6);
  await s.click('#sections button[data-section="create"]', { dur: 0.6, after: 0.25 });
  await s.click('#tabs button[data-tab="printing"]', { dur: 0.5, after: 0.2 });
  s.caption('4 · PRINT', 'Check it can be printed');
  const form = '#toolform-printing';
  await s.camOn(form, { minW: 700, pad: 24, dur: 0.6, maxH: 560 });
  s.hold(0.9);
  const step = `${form} .field[data-name="formats"] input[value="step"]`;
  await s.scrollToShow(step, { margin: 700, dur: 0.5 });
  await s.camOn(step, { minW: 760, pad: 200, dur: 0.6 });
  await s.click(step, { dur: 0.6, after: 0.3 });
  await s.camOn('#toolgo-printing', { minW: 760, pad: 200, dur: 0.5 });
  await s.click('#toolgo-printing', { dur: 0.5, after: 0 });
  await s.computed(() => page.waitForSelector('#toolout-printing h3, #toolout-printing table', { timeout: 600000 }));
  await page.evaluate(() => window.scrollTo(0, 0));
  await s.frame();
  await s.snap();
  await s.camOn('#toolout-printing', { pad: 12, dur: 0.8, minW: 640, maxH: 640 });
  s.hold(1.3);
  s.caption('4 · PRINT', 'Get its STL, 3MF and STEP files');
  await s.moveTo('#toolout-printing a', { dur: 0.6 });
  await s.frame();
  await s.snap(1.1);
  s.save();
  return s.state();
}

async function shotMore(page, folder, state) {
  const s = new Shot(page, folder, 'more');
  await s.start(state);
  s.caption('5 · AND MORE', 'Plasticity, fracture, lattices, waves...');
  await s.scrollTo(0, { dur: 0.4 });
  s.camTo(470, 420, 940, 0.7);
  await s.click('#sections button[data-section="simulate"]', { dur: 0.6, after: 0.35 });
  for (const tab of ['mechanics', 'fracture', 'lattices', 'physics']) {
    await s.click(`#tabs button[data-tab="${tab}"]`, { dur: 0.35, after: 0.45 });
  }
  s.hold(0.2);
  s.save();
  return s.state();
}

(async () => {
  const [base, folder, ...only] = process.argv.slice(2);
  fs.mkdirSync(folder, { recursive: true });
  const browser = await chromium.launch({
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--hide-scrollbars'],
  });
  const page = await browser.newPage({ viewport: VIEW, deviceScaleFactor: SCALE, colorScheme: 'light' });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base + '#generate/boolean_spheres');
  await page.waitForSelector('#gen-list button.active');
  await page.waitForTimeout(800);
  let state = { pos: { x: 900, y: 700 }, cam: { x: 720, y: 642, w: 1440 } };
  const want = (name) => !only.length || only.includes(name);
  const shots = [
    ['create', () => shotCreate(page, folder, state)],
    ['view', () => shot3d(page, folder, state, { out: '#gen-out', kicker: '2 · SEE', caption: 'Turn it in 3D' })],
    ['simulate', () => shotSimulate(page, folder, state)],
    ['field', () => shot3d(page, folder, state, { out: '#sim-out', kicker: '3 · SIMULATE', caption: 'See where the stress goes', rotate: 2.2 })],
    ['print', () => shotPrint(page, folder, state)],
    ['more', () => shotMore(page, folder, state)],
  ];
  for (const [name, run] of shots) {
    if (!want(name)) continue;
    const t = Date.now();
    state = await run();
    console.log(`  (${name} captured in ${((Date.now() - t) / 1000).toFixed(0)} s)`);
  }
  await browser.close();
  if (errors.length) {
    console.error('errors of the page:\n' + errors.join('\n'));
    process.exit(1);
  }
})();
