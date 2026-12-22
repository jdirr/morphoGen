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

// Frames per second of the clock of a shot for the scrolls and the turning 3D views: 45,
// so that they stay smooth when compose.py slows the video down (1.5 times by default)
const FPS = 45;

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
    // a move of the camera over dur (0: a cut)
    w = Math.min(w, VIEW.width, VIEW.height * ASPECT);
    const h = w / ASPECT;
    x = Math.min(Math.max(x, w / 2), VIEW.width - w / 2);
    y = Math.min(Math.max(y, h / 2), VIEW.height - h / 2);
    this.camera.push({ t: +(this.T - (dur ? 0 : 0.001)).toFixed(4), ...this.cam });
    this.cam = { x, y, w };
    this.camera.push({ t: +(this.T + dur).toFixed(4), ...this.cam });
  }

  async box(target) {
    const loc = typeof target === 'string' ? this.page.locator(target).first() : target;
    const bb = await loc.boundingBox();
    if (!bb) throw new Error(`not on the page: ${target}`);
    return bb;
  }

  async camOn(target, { pad = 24, dur = 0.6, minW = 520, extra = null, maxH = null } = {}) {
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
  async move(x, y, dur = 0.42) {
    this.cursor.push({ t: +this.T.toFixed(4), ...this.pos });
    this.pos = { x, y };
    this.cursor.push({ t: +(this.T + dur).toFixed(4), x, y });
    this.T += dur;
    await this.page.mouse.move(x, y); // the hover of the page
  }

  async moveTo(target, { dur = 0.42, dx = 0.5, dy = 0.5 } = {}) {
    const bb = await this.box(target);
    await this.move(bb.x + bb.width * dx, bb.y + bb.height * dy, dur);
  }

  async click(target, { dur = 0.42, after = 0.25, dx = 0.5, dy = 0.5, snap = true } = {}) {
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

  async select(target, value, { dur = 0.42, after = 0.3 } = {}) {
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

  async scrollTo(top, { dur = 0.8, fps = FPS } = {}) {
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

  async drag(target, { dx = 4, dy = 0.8, dur = 2.5, fps = FPS } = {}) {
    // the 3D view turned by the pointer, a frame of the video at each move (dx, dy: pixels
    // per thirtieth of a second, whatever the frames)
    dx *= 30 / fps;
    dy *= 30 / fps;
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

  async params(values) {
    // parameters of the model of Generate, set before the camera looks (no frame), once
    // its form is built
    await this.page.waitForFunction((names) => names.every((n) =>
      [...document.querySelectorAll('#gen-params [data-name]')].some((e) => e.dataset.name === n)),
    Object.keys(values), { timeout: 20000 });
    await this.page.evaluate((v) => {
      for (const [n, x] of Object.entries(v)) {
        const el = [...document.querySelectorAll('#gen-params [data-name]')].find((e) => e.dataset.name === n);
        if (!el) throw new Error(`no parameter ${n}`);
        if (el.type === 'checkbox') el.checked = x; else el.value = x;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      }
    }, values);
  }

  async fields(tab, values) {
    // fields of the form of a tool, set before the camera looks (no frame), once shown
    for (const [n, x] of Object.entries(values)) {
      await this.page.waitForSelector(`#toolform-${tab} .field[data-name="${n}"]`, { state: 'attached', timeout: 20000 });
      await this.page.evaluate(([t, name, v]) => {
        const f = document.querySelector(`#toolform-${t} .field[data-name="${name}"]`);
        if (!f) throw new Error(`no field ${name}`);
        const el = f.querySelector('select, input, textarea');
        if (el.type === 'checkbox') el.checked = v; else el.value = v;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      }, [tab, n, x]);
      await sleep(60);
    }
  }

  async value(id, v) {
    // an input of the page by its id, set before the camera looks
    await this.page.evaluate(([i, x]) => {
      const el = document.getElementById(i);
      if (el.type === 'checkbox') el.checked = x; else el.value = x;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }, [id, v]);
  }

  async live(done, { every = 250, dt = 0.12, most = 120 } = {}) {
    // a computation shown as it goes (a design drawn live): a frame every `every` ms of
    // its time, `dt` s of the video each; then its duration told
    const t0 = Date.now();
    for (let i = 0; i < most; i++) {
      await this.frame();
      await this.snap(dt);
      if (await done()) break;
      await sleep(every);
    }
    await sleep(400);
    await this.frame();
    const seconds = (Date.now() - t0) / 1000;
    this.badges.push({ t: +this.T.toFixed(4), until: +(this.T + 1.6).toFixed(4), seconds: +seconds.toFixed(1) });
    await this.snap();
    return seconds;
  }

  async turn(out, { rotate = 2.0, hide = true, field = null, cmap = null, pad = 40, quiet = false, jump = false } = {}) {
    // the 3D view of a result: scrolled to, its void hidden, a field chosen, turned (quiet:
    // the colormap and the void set before the camera arrives, the field chosen on camera)
    const slot = `${out} .v3d-slot`;
    if (quiet) {
      if (cmap) await this.page.selectOption(`${slot} [data-v="cmap"]`, cmap);
      if (hide) await this.page.click(`${slot} input[data-phase="0"]`);
      await this.page.waitForTimeout(400);
      cmap = null;
      hide = false;
    }
    if (jump) { // a cut to the view, past figures not worth showing
      const bb = await this.box(slot);
      await this.page.evaluate((y) => window.scrollTo(0, y), (await this.page.evaluate(() => window.scrollY)) + bb.y - 70);
      const c = await this.box(`${slot} canvas`);
      this.camTo(c.x + c.width / 2, c.y + c.height / 2, 900, 0); // a cut, not a pan
    } else {
      await this.scrollToShow(slot, { margin: 70, dur: 0.6 });
    }
    await this.page.waitForSelector(`${slot} .v3d-msg[hidden]`, { state: 'attached', timeout: 180000 });
    await this.frame();
    await this.snap(0.15);
    await this.camOn(`${slot} canvas`, { pad, dur: 0.55, extra: `${slot} [data-v="phases"]` });
    if (field) await this.select(`${slot} [data-v="field"]`, field, { dur: 0.45, after: 0.2 });
    if (cmap) await this.select(`${slot} [data-v="cmap"]`, cmap, { dur: 0.4, after: 0.2 });
    if (hide) {
      await this.click(`${slot} input[data-phase="0"]`, { dur: 0.45, after: 0.2 });
      await this.page.waitForTimeout(400);
      await this.frame();
      await this.snap(0.1);
    }
    const c = await this.box(`${slot} canvas`);
    this.camTo(c.x + c.width / 2, c.y + c.height / 2, 620, 0.7);
    await this.drag(`${slot} canvas`, { dur: rotate });
  }

  async tab(section, tab, { tool = null } = {}) {
    // a section of the header, a tab of it and a tool of its menu, clicked
    await this.scrollTo(0, { dur: 0.25 });
    this.camTo(520, 330, 1040, 0.5);
    await this.click(`#sections button[data-section="${section}"]`, { dur: 0.38, after: 0.1 });
    await this.click(`#tabs button[data-tab="${tab}"]`, { dur: 0.35, after: 0.12 });
    if (tool) await this.click(`#toolmenu-${tab} button[data-tool="${tool}"]`, { dur: 0.35, after: 0.15 });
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

const view3d = async (page, out) => {
  // the 3D view under a result, drawn before the camera goes on: its drawing is slow only in
  // the software rendering of a headless browser, and it is no computation of morphoGen
  const slot = await page.$(`${out} .v3d-slot`);
  if (!slot) return;
  await slot.scrollIntoViewIfNeeded();
  await page.waitForSelector(`${out} .v3d-msg[hidden]`, { state: 'attached', timeout: 300000 }).catch(() => {});
  await page.evaluate(() => window.scrollTo(0, 0));
};

// -- the shots: four cases, each in a fresh session of the interface ------------------------

const result = (out) => `${out} h3, ${out} .error`;
const drawn = async (page, out) => {
  // a result (its title), or an error without one; a notice in red above a result is kept
  await page.waitForSelector(result(out), { timeout: 1800000 });
  await sleep(300);
  if (await page.$(`${out} h3`)) return;
  const error = await page.$(`${out} .error`);
  throw new Error(`${out}: ${await error.innerText()}`);
};

async function caseAM(page, folder, state) {
  // 1 · a lattice for laser powder bed fusion: its printability, then where fatigue starts
  const s = new Shot(page, folder, 'am');
  const kick = 'CASE 1 · ADDITIVE MANUFACTURING';
  await page.goto(page.base + '#generate/strut_lattice');
  await page.waitForSelector('#gen-list button.active');
  await s.params({ volume_fraction: '0.2', cell_size: '5' });
  await s.value('gen-size', '10');
  await s.start(state);
  s.caption(kick, 'A lattice for laser powder bed fusion');
  s.hold(0.4);
  await s.camOn('#gen-params [data-name="cell"]', { minW: 720, pad: 150, dur: 0.6 });
  await s.click('#gen-params [data-name="cell"]', { dur: 0.6, dx: 0.85, after: 0.1 });
  await page.keyboard.press('Control+A');
  await s.type('rhombic_dodecahedron', 22);
  await s.camOn('#gen-go', { minW: 760, pad: 160, dur: 0.6 });
  await s.click('#gen-go', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#gen-out'));
  await view3d(page, '#gen-out');
  await s.turn('#gen-out', { rotate: 1.3 });
  // printable by laser powder bed fusion along z: the checks of the process, the map of the
  // voxels at fault through the middle of the part (none: the sections of the part)
  await s.tab('create', 'printing', { tool: 'printability_process' });
  s.caption(kick, 'Printable by laser powder bed fusion?');
  s.hold(0.4);
  await s.camOn('#toolgo-printing', { minW: 820, pad: 200, dur: 0.5 });
  await s.click('#toolgo-printing', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#toolout-printing'));
  const verdict = await page.evaluate(() => {
    // the findings of the checks: every one passed, its struts all buildable
    const text = document.getElementById('toolout-printing').innerText;
    return { struts: /all buildable/.test(text), trapped: /no closed cavity/.test(text),
             failed: /\bfalse\b/.test(text) };
  });
  if (!verdict.struts || !verdict.trapped || verdict.failed) {
    throw new Error(`printability: the checks did not all pass (${JSON.stringify(verdict)})`);
  }
  s.caption(kick, 'Yes: every strut self-supporting, no trapped powder');
  await s.camOn('#toolout-printing', { pad: 12, dur: 0.6, minW: 640, maxH: 560 });
  s.hold(0.8);
  const faults = page.locator('#toolout-printing figure').first();  // the sections of the part
  await s.scrollToShow(faults, { margin: 260, dur: 0.6 });
  await s.camOn(faults, { minW: 640, pad: 120, dur: 0.6 });
  s.hold(0.9);
  // a cycle in Ti-6Al-4V, judged by Crossland's criterion
  await s.tab('simulate', 'mechanics', { tool: 'path' });
  s.caption(kick, 'Where would fatigue cracks start?');
  await s.fields('mechanics', { behaviour: 'elastic', loading: 'cycle', component: '33', amplitude: '0.003', method: 'fft' });
  await s.fields('mechanics', { voxels: '64' });
  const titanium = '#tool-path-materials .mat[data-phase="1"] select[data-lib]';
  await s.camOn(titanium, { minW: 700, pad: 200, dur: 0.6 });
  await s.select(titanium, 'titanium_ti6al4v', { dur: 0.6, after: 0.4 });
  const fatigue = page.locator('#toolform-mechanics summary', { hasText: 'Fatigue' });
  await s.scrollToShow(fatigue, { margin: 500, dur: 0.6 });
  await s.camOn(fatigue, { minW: 700, pad: 220, dur: 0.6 });
  await s.click(fatigue, { dur: 0.5, after: 0.2 });
  await s.select('#toolform-mechanics .field[data-name="fatigue"] select', 'crossland', { dur: 0.5, after: 0.2 });
  await s.fields('mechanics', { fatigue_bending: '0.3', fatigue_torsion: '0.2' });
  await s.frame();
  await s.snap(0.4);
  await s.camOn('#toolgo-mechanics', { minW: 820, pad: 200, dur: 0.5 });
  await s.click('#toolgo-mechanics', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#toolout-mechanics'));
  await view3d(page, '#toolout-mechanics');
  await s.turn('#toolout-mechanics', { rotate: 1.9, field: 'fatigue_utilization', cmap: 'turbo', quiet: true });
  s.hold(0.4);
  s.save();
}

async function caseCox(page, folder, state) {
  // 2 · fillers clustered in a polymer (a Cox model), designed particle by particle for the
  // largest conductivity along x: each particle kept or removed, and moved, whole, a hard
  // core keeping it apart from the others (a sphere assembly still)
  const s = new Shot(page, folder, 'cox');
  const kick = 'CASE 2 · CONDUCTIVE COMPOSITES';
  await page.goto(page.base + '#generate/cox_spheres');
  await page.waitForSelector('#gen-list button.active');
  await s.params({
    aggregates: '{"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.5}',
    radius: '0.07', local_fraction: '0.6', hardcore: false, aggregate_phase: '',
  });
  await s.value('gen-size', '1');
  await s.value('gen-seed', '27'); // 402 particles in clusters, 0.09 to 0.10 in every direction
  await s.start(state);
  s.caption(kick, 'Fillers clustered in a polymer: a Cox model');
  await s.camOn('#gen-params', { minW: 700, pad: 20, dur: 0.8, maxH: 420 });
  s.hold(0.6);
  await s.camOn('#gen-go', { minW: 760, pad: 160, dur: 0.6 });
  await s.click('#gen-go', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#gen-out'));
  await view3d(page, '#gen-out');
  await s.turn('#gen-out', { rotate: 1.6 });
  // the topology optimization, whose design variables are the particles themselves
  await s.tab('create', 'optimize');
  s.caption(kick, 'Optimized particle by particle: each moved, kept or removed whole');
  await s.camOn('#opt-start', { extra: '#opt-grid', minW: 640, pad: 30, dur: 0.6 });
  const cox = await page.evaluate(() => [...document.getElementById('opt-start').options].find((o) => /cox_spheres/.test(o.textContent)).value);
  await s.select('#opt-start', cox, { dur: 0.5, after: 0.3 });
  await s.select('#opt-design', 'units', { dur: 0.5, after: 0.3 });
  await s.camOn('#opt-start', { extra: '#opt-grid', minW: 640, pad: 30, dur: 0.4 });
  await s.click('#opt-motion', { dur: 0.5, after: 0.2 }); // the particles move too
  await s.click('#opt-hardcore', { dur: 0.45, dx: 0.85, after: 0.05 });
  await page.keyboard.press('Control+A');
  await s.type('0.9', 12); // apart: their centres at 0.9 of the sum of their radii at least
  await s.select('#opt-objective', 'target_conductivity', { dur: 0.5, after: 0.3 });
  await s.camOn('#opt-start', { extra: '#opt-grid', minW: 640, pad: 30, dur: 0.4 });
  await s.click('#opt-target', { dur: 0.45, dx: 0.85, after: 0.05 });
  await page.keyboard.press('Control+A');
  await s.type('1, -, -', 16); // out of reach along x, free across: the largest k_x
  s.hold(0.4);
  await s.camOn('#opt-go', { minW: 820, pad: 220, dur: 0.5 });
  await s.click('#opt-go', { dur: 0.5, after: 0 });
  await sleep(300);
  await s.camOn('#opt-out', { pad: 12, dur: 0.7, minW: 600, maxH: 600 });
  // a quarter of an hour or so on a grid of 48³: a frame every 5 s, played fast (the badge
  // tells how long)
  await s.live(async () => page.evaluate(() => /particles kept/.test(document.getElementById('opt-out').innerText)), { every: 5000, dt: 0.025, most: 480 });
  const found = await page.evaluate(() => {
    // the conductivities of the particles kept on the grid twice as fine (the second table:
    // the necks between touching particles resolved better than on the grid of the design)
    // and their volume
    const text = document.getElementById('opt-out').innerText;
    const at = text.indexOf('On a grid twice as fine');
    const k = (axis) => Number((text.slice(at).match(new RegExp(`conductivity_${axis}\\s+([0-9.e-]+)`)) || [])[1]);
    const volume = Number((text.match(/; volume fraction ([0-9.]+)/) || [])[1]);
    return at < 0 ? {} : { kx: k('x'), ky: k('y'), kz: k('z'), volume };
  });
  if (!(found.kx > 0 && found.volume > 0)) throw new Error(`cox: no result read (${JSON.stringify(found)})`);
  if (!(found.kx > 2.5 * Math.max(found.ky, found.kz))) throw new Error(`cox: no chains along x (${JSON.stringify(found)})`);
  // straight rods of the same volume along x conduct the most (the bound of Wiener, the
  // polymer at 1e-3 of the particles)
  const share = found.kx / (found.volume + (1 - found.volume) * 1e-3);
  s.caption(kick, `Moved into chains along x: ${Math.round(100 * share)}% as conductive as straight rods`);
  const kept = page.locator('#opt-out h3', { hasText: 'The particles kept:' });
  await s.camOn(kept, { extra: '#opt-out table', pad: 20, dur: 0.8, minW: 600 });
  s.hold(1.8);
  await view3d(page, '#opt-out');
  await s.turn('#opt-out', { rotate: 1.6 });
  s.hold(0.6);
  s.save();
}

async function caseWoven(page, folder, state) {
  // 3 · a 3D orthogonal weave and a crack grown through its section
  const s = new Shot(page, folder, 'woven');
  const kick = 'CASE 3 · TEXTILE COMPOSITES';
  await page.goto(page.base + '#generate/woven_textile');
  await page.waitForSelector('#gen-list button.active');
  await s.params({ merge_yarns: false, axis: '1' });
  await s.value('gen-size', '8, 3, 8');
  await s.start(state);
  s.caption(kick, 'A 3D orthogonal weave: warp, weft and binders');
  await s.camOn('#gen-params', { minW: 700, pad: 20, dur: 0.8, maxH: 420 });
  s.hold(0.5);
  await s.camOn('#gen-go', { minW: 760, pad: 160, dur: 0.6 });
  await s.click('#gen-go', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#gen-out'));
  await view3d(page, '#gen-out');
  await s.turn('#gen-out', { rotate: 2.2 });
  // a crack from an edge, grown on meshes rebuilt at each step
  await s.tab('simulate', 'fracture', { tool: 'crack_growth' });
  s.caption(kick, 'A crack grows, deflected by the yarns');
  await s.fields('fracture', { bulk: 'morphology' });
  const weave = await page.evaluate(() => [...document.querySelector('#toolform-fracture .field[data-name="source"] select').options].find((o) => /woven/.test(o.textContent)).value);
  await s.fields('fracture', { source: weave });
  await s.camOn('#toolgo-fracture', { minW: 820, pad: 200, dur: 0.5 });
  await s.click('#toolgo-fracture', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#toolout-fracture'));
  const path = page.locator('#toolout-fracture figure', { hasText: 'crack path' }).first();
  await s.scrollToShow(path, { margin: 200, dur: 0.8 });
  await s.camOn(path, { pad: 10, dur: 0.7, minW: 560 });
  s.hold(0.8);
  const fig = await s.box(path);
  s.camTo(fig.x + fig.width * 0.27, fig.y + fig.height * 0.42, fig.width * 0.58, 0.8);
  s.hold(2.2);
  s.save();
}

async function caseEBSD(page, folder, state) {
  // 4 · an orientation map, a polycrystal rebuilt in 3D with its texture, pulled
  const s = new Shot(page, folder, 'ebsd');
  const kick = 'CASE 4 · POLYCRYSTALS';
  await page.goto(page.base + '#generate/boolean_spheres'); // the model Generate shows later
  await page.waitForSelector('#gen-list button.active');
  await page.waitForSelector('#tab-statistics', { state: 'attached' }); // the tabs of the tools
  await page.waitForTimeout(300);
  await page.evaluate(() => { location.hash = '#statistics/texture'; });
  await page.waitForSelector('#tab-statistics.active');
  await page.waitForTimeout(500);
  await s.start(state);
  s.caption(kick, 'Read an orientation map (EBSD)');
  await s.camOn('#toolform-statistics', { minW: 700, pad: 20, dur: 0.8, maxH: 520 });
  s.hold(0.5);
  await s.camOn('#toolgo-statistics', { minW: 820, pad: 200, dur: 0.5 });
  await s.click('#toolgo-statistics', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#toolout-statistics'));
  const map = page.locator('#toolout-statistics figure', { hasText: 'colours of its crystals' }).first();
  const poles = page.locator('#toolout-statistics figure', { hasText: 'pole figures' }).first();
  await s.scrollToShow(map, { margin: 40, dur: 0.7 });
  await s.camOn(map, { extra: await s.box(poles), pad: 10, dur: 0.6, minW: 560 });
  s.hold(1.8);
  // a polycrystal of space with the measured texture
  await s.tab('create', 'generate');
  s.caption(kick, 'Rebuilt in 3D with the measured texture');
  await page.evaluate(() => { location.hash = '#generate/voronoi'; });
  await s.params({ n_cells: '120', crystal_orientations: true });
  await s.frame();
  await s.snap(0.2);
  const texture = '#gen-params [data-name="texture"]';
  await s.camOn(texture, { minW: 720, pad: 140, dur: 0.6 });
  await s.click(texture, { dur: 0.5, dx: 0.2, after: 0.05 });
  await s.type('{"type": "measured", "file": "ebsd_map.ctf"}', 34);
  await s.camOn('#gen-go', { minW: 760, pad: 160, dur: 0.6 });
  await s.click('#gen-go', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#gen-out'));
  await view3d(page, '#gen-out');
  await s.turn('#gen-out', { rotate: 1.5, hide: false, jump: true });
  // crystal plasticity of its grains
  await s.tab('simulate', 'mechanics', { tool: 'path' });
  s.caption(kick, 'Pulled: crystal plasticity, grain by grain');
  const poly = await page.evaluate(() => [...document.getElementById('tool-path-source').options].find((o) => /voronoi/.test(o.textContent)).value);
  await s.fields('mechanics', { source: poly });
  await s.fields('mechanics', { method: 'fft' });
  await s.fields('mechanics', { voxels: '32' });
  const behaviour = '#toolform-mechanics .field[data-name="behaviour"] select';
  await s.camOn(behaviour, { minW: 720, pad: 200, dur: 0.6 });
  await s.select(behaviour, 'crystal', { dur: 0.6, after: 0.4 });
  await s.camOn('#toolgo-mechanics', { minW: 820, pad: 200, dur: 0.5 });
  await s.click('#toolgo-mechanics', { dur: 0.5, after: 0 });
  await s.computed(() => drawn(page, '#toolout-mechanics'));
  await view3d(page, '#toolout-mechanics');
  await s.turn('#toolout-mechanics', { rotate: 1.7, hide: false, cmap: 'plasma', quiet: true });
  s.hold(0.4);
  s.save();
}

const CASES = { am: caseAM, cox: caseCox, woven: caseWoven, ebsd: caseEBSD };

(async () => {
  const [base, folder, ...names] = process.argv.slice(2);
  fs.mkdirSync(folder, { recursive: true });
  const browser = await chromium.launch({
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--hide-scrollbars'],
  });
  const page = await browser.newPage({ viewport: VIEW, deviceScaleFactor: SCALE, colorScheme: 'light' });
  page.base = base;
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const state = { pos: { x: 900, y: 700 }, cam: { x: 720, y: 642, w: 1440 } };
  for (const name of names.length ? names : Object.keys(CASES)) {
    const t = Date.now();
    await CASES[name](page, folder, state);
    console.log(`  (${name} captured in ${((Date.now() - t) / 1000).toFixed(0)} s)`);
  }
  await browser.close();
  if (errors.length) {
    console.error('errors of the page:\n' + errors.join('\n'));
    process.exit(1);
  }
})();
