// Scene 1 - the kernel landscape. The decision function of an RBF SVM, trained live by the
// project's SMO solver on a 2D view of the data, drawn as terrain. Sea level is f(x) = 0.
import { gridIndex, gridNormals } from '../gl.js';
import { LineChart } from '../charts.js';
import {
  MODEL, api, clamp, decode, easeInOut, figure, fmt, gasName, gasRGB, gasVar, h, icon, mix3, slider, sup, swatch,
  toast, toggle, tokenRGB, tooltip, verdict,
} from '../ui.js';

const HMAX = 1.5, SQ = 1.7;                     // display height = HMAX * tanh(f / SQ)
const dispH = (f) => HMAX * Math.tanh(f / SQ);
const FLOOR = -HMAX - 0.12;
// colours come from the same tokens as the legend swatches (style.css :root)
const SEA_SHALLOW = tokenRGB('--color-mark-sea'), SEA_DEEP = mix3(SEA_SHALLOW, [0, 0, 0], 0.68);
const OTHER = tokenRGB('--color-series-other');
const PIN_FREE = tokenRGB('--color-mark-free'), PIN_BOUND = tokenRGB('--color-model');
const ZERO_LINE = tokenRGB('--color-mark-boundary'), MARGIN_LINE = tokenRGB('--color-mark-margin');
const FLOOR_LINE = [...tokenRGB('--color-muted'), 0.2];        // the warm hairline grid under the terrain
const EARTH = tokenRGB('--color-rule-2');                       // the dark the land shades toward at the coast
const REPLAY_MAX = 5;                           // seconds; longer motion would need a pause control
const PIN_MAX = 40;                             // sprites per pin

export class LandscapeScene {
  constructor(app) {
    this.app = app;
    this.E = app.engine;
    const L = app.meta.landscape;
    const n = (this.n = L.domain.n);
    this.lo = L.domain.lo; this.hi = L.domain.hi;
    this.cx = (this.lo[0] + this.hi[0]) / 2; this.cy = (this.lo[1] + this.hi[1]) / 2;
    this.dx = (this.hi[0] - this.lo[0]) / (n - 1); this.dy = (this.hi[1] - this.lo[1]) / (n - 1);
    this.halfX = (this.hi[0] - this.lo[0]) / 2; this.halfZ = (this.hi[1] - this.lo[1]) / 2;
    this.xy = decode(L.xy, Float32Array);
    this.lab = decode(L.labels, Uint8Array);
    this.N = this.lab.length;
    this.explained = L.explained;
    this.params = { ...L.defaults };
    this.view = { target: [0, -0.35, 0], dist: 12.4, az: 0.62, el: 0.64, limits: { minDist: 3, maxDist: 30, minEl: 0.05, maxEl: 1.5 } };
    this.show = { points: true, pins: true, water: true };

    // terrain
    const NV = n * n;
    this.f = new Float32Array(NV);
    this.hgt = new Float32Array(NV);
    this.vpos = new Float32Array(NV * 3);
    this.vnrm = new Float32Array(NV * 3);
    this.vcol = new Float32Array(NV * 4);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const k = (j * n + i) * 3;
      this.vpos[k] = this.lo[0] + i * this.dx - this.cx;
      this.vpos[k + 2] = -(this.lo[1] + j * this.dy - this.cy);
    }
    this.mesh = this.E.mesh().index(gridIndex(n));
    // skirt: the four sides of the block, from the surface down to the floor
    this.skirtIdx = [];
    for (let i = 0; i < n; i++) this.skirtIdx.push(i);                       // front  (j = 0)
    for (let j = 1; j < n; j++) this.skirtIdx.push(j * n + n - 1);           // right  (i = n-1)
    for (let i = n - 2; i >= 0; i--) this.skirtIdx.push((n - 1) * n + i);    // back   (j = n-1)
    for (let j = n - 2; j >= 0; j--) this.skirtIdx.push(j * n);              // left   (i = 0)
    const S = this.skirtIdx.length;
    this.spos = new Float32Array(S * 2 * 3); this.snrm = new Float32Array(S * 2 * 3); this.scol = new Float32Array(S * 2 * 4);
    const sidx = new Uint32Array((S - 1) * 6);
    for (let s = 0; s < S - 1; s++) {
      const a = 2 * s, b = 2 * s + 1, c = 2 * s + 2, d = 2 * s + 3;
      sidx.set([a, b, c, c, b, d], s * 6);
    }
    this.skirt = this.E.mesh().index(sidx);
    this.skirtVal = new Float32Array(S * 2);

    // samples: world x/z, bilinear lookup into the grid
    const N = this.N;
    this.ppos = new Float32Array(N * 3); this.pcol = new Float32Array(N * 4); this.psize = new Float32Array(N);
    this.cell = new Int32Array(N); this.wts = new Float32Array(N * 2);
    for (let k = 0; k < N; k++) {
      const x = this.xy[2 * k], y = this.xy[2 * k + 1];
      this.ppos[3 * k] = x - this.cx; this.ppos[3 * k + 2] = -(y - this.cy);
      const u = clamp((x - this.lo[0]) / this.dx, 0, n - 1.0001), v = clamp((y - this.lo[1]) / this.dy, 0, n - 1.0001);
      const i = Math.floor(u), j = Math.floor(v);
      this.cell[k] = j * n + i; this.wts[2 * k] = u - i; this.wts[2 * k + 1] = v - j;
    }
    this.dots = this.E.points();
    this.pins = this.E.points();
    this.pinBuf = {
      pos: new Float32Array(N * PIN_MAX * 3), color: new Float32Array(N * PIN_MAX * 4),
      size: new Float32Array(N * PIN_MAX), batch: new Float32Array(N * PIN_MAX), cls: new Float32Array(N * PIN_MAX),
    };
    this.alpha = new Float32Array(N);
    this.fp = new Float32Array(N);
    this.frames = null;
    this.res = null;
    this.anim = null;
    this.cur = null;
    this.dirty = true;
    this.recolor = true;
  }

  // ------------------------------------------------------------ lifecycle
  enter() {
    this.buildPanels();
    if (!this.res) this.solve(true);
    else { this.dirty = true; this.updateHud(true); }
  }

  exit() { tooltip(null); }

  // ------------------------------------------------------------ server
  async solve(replay) {
    const { gas, gamma, C } = this.params;
    this.ctrl?.abort();
    const ctrl = (this.ctrl = new AbortController());
    this.busy(true);
    try {
      const r = await api(`/api/landscape?gas=${gas}&gamma=${gamma.toPrecision(4)}&C=${C.toPrecision(4)}`, ctrl.signal);
      if (ctrl.signal.aborted) return;
      const first = !this.res;
      this.res = r;
      this.frames = r.frames.map((fr) => ({
        ...fr, f: decode(fr.f, Float32Array), fp: decode(fr.fp, Float32Array), alpha: decode(fr.alpha, Float32Array),
      }));
      this.recolor = true;
      if (replay || first) this.replay(); else this.morph();
    } catch (e) {
      if (e.name !== 'AbortError') toast(`Solver request failed: ${e.message}`);
    } finally {
      if (this.ctrl === ctrl) this.busy(false);
    }
  }

  requestSolve() {
    clearTimeout(this.debounce);
    this.debounce = setTimeout(() => this.solve(false), 110);
  }

  // with reduced motion the end state shows at once
  get still() { return this.app.reduceMotion.matches; }

  replay() {
    if (!this.frames) return;
    this.anim = { mode: 'train', t: 0, T: this.still ? 1e-3 : clamp(2.4 + 0.075 * this.frames.length, 3.2, REPLAY_MAX) };
  }

  morph() {
    this.anim = { mode: 'morph', t: 0, T: this.still ? 1e-3 : 0.7, f0: this.f.slice(), a0: this.alpha.slice(), p0: this.fp.slice() };
  }

  // ------------------------------------------------------------ per frame
  update(dt) {
    if (!this.frames) return;
    const A = this.anim, F = this.frames, last = F[F.length - 1];
    if (A) {
      A.t += dt;
      const p = clamp(A.t / A.T, 0, 1);
      if (A.mode === 'train' && F.length > 1) {
        const s = p * p * (3 - 2 * p) * (F.length - 1);
        const i = Math.min(F.length - 2, Math.floor(s)), u = s - i;
        const a = F[i], b = F[i + 1];
        blend(this.f, a.f, b.f, u); blend(this.alpha, a.alpha, b.alpha, u); blend(this.fp, a.fp, b.fp, u);
        const ga = a.gap ?? b.gap, gb = b.gap ?? a.gap;
        this.cur = {
          n: a.n + (b.n - a.n) * u, gap: Math.exp(Math.log(ga) + (Math.log(gb) - Math.log(ga)) * u),
          nsv: u < 0.5 ? a.nsv : b.nsv, nfree: u < 0.5 ? a.nfree : b.nfree, done: p >= 1,
        };
      } else {
        const e = easeInOut(p);
        blend(this.f, A.f0 || last.f, last.f, e); blend(this.alpha, A.a0 || last.alpha, last.alpha, e);
        blend(this.fp, A.p0 || last.fp, last.fp, e);
        this.cur = { n: last.n, gap: last.gap, nsv: last.nsv, nfree: last.nfree, done: p >= 1 };
      }
      if (p >= 1) this.anim = null;
      this.dirty = true;
    }
    if (this.dirty) { this.rebuild(); this.updateHud(); this.dirty = false; }
  }

  rebuild() {
    const n = this.n, NV = n * n, gas = this.params.gas;
    const land = gasRGB(gas);
    const landLo = mix3(land, EARTH, 0.45), landHi = mix3(land, [1, 1, 1], 0.3);
    for (let k = 0; k < NV; k++) {
      const f = this.f[k], y = dispH(f);
      this.hgt[k] = y;
      this.vpos[3 * k + 1] = y;
      const t = Math.abs(y) / HMAX;
      const c = f >= 0 ? mix3(landLo, landHi, Math.pow(t, 0.75)) : mix3(SEA_SHALLOW, SEA_DEEP, Math.pow(t, 0.8));
      this.vcol.set(c, 4 * k); this.vcol[4 * k + 3] = 1;
    }
    gridNormals(this.vpos, n, n, this.vnrm);
    this.mesh.attr('pos', this.vpos).attr('normal', this.vnrm).attr('color', this.vcol).attr('value', this.f);

    // skirt
    const S = this.skirtIdx.length;
    for (let s = 0; s < S; s++) {
      const k = this.skirtIdx[s], top = 6 * s, bot = top + 3;
      const prev = this.skirtIdx[Math.max(0, s - 1)], next = this.skirtIdx[Math.min(S - 1, s + 1)];
      // outward normal: perpendicular to the edge direction, pointing away from the centre
      let ex = this.vpos[3 * next] - this.vpos[3 * prev], ez = this.vpos[3 * next + 2] - this.vpos[3 * prev + 2];
      let nx = ez, nz = -ex;
      if (nx * this.vpos[3 * k] + nz * this.vpos[3 * k + 2] < 0) { nx = -nx; nz = -nz; }
      const l = Math.hypot(nx, nz) || 1;
      this.spos.set([this.vpos[3 * k], this.hgt[k], this.vpos[3 * k + 2]], top);
      this.spos.set([this.vpos[3 * k], FLOOR, this.vpos[3 * k + 2]], bot);
      this.snrm.set([nx / l, 0, nz / l, nx / l, 0, nz / l], top);
      const ct = this.f[k] >= 0 ? mix3(landLo, EARTH, 0.55) : [0.07, 0.1, 0.17];
      this.scol.set([...ct, 1, 0.035, 0.04, 0.065, 1], 8 * s);
    }
    this.skirt.attr('pos', this.spos).attr('normal', this.snrm).attr('color', this.scol).attr('value', this.skirtVal);

    // samples ride on the surface
    for (let k = 0; k < this.N; k++) {
      const c = this.cell[k], u = this.wts[2 * k], v = this.wts[2 * k + 1], H = this.hgt;
      const y = (H[c] * (1 - u) + H[c + 1] * u) * (1 - v) + (H[c + n] * (1 - u) + H[c + n + 1] * u) * v;
      this.ppos[3 * k + 1] = y + 0.035;
    }
    if (this.recolor) {
      for (let k = 0; k < this.N; k++) {
        const pos = this.lab[k] === gas;
        this.pcol.set(pos ? [...land, 1] : [...OTHER, 0.55], 4 * k);
        this.psize[k] = pos ? 0.085 : 0.06;
      }
      this.recolor = false;
    }
    this.dots.set({ pos: this.ppos, color: this.pcol, size: this.psize });

    // support-vector pins: height grows with alpha / C
    const C = this.res.C, B = this.pinBuf;
    let m = 0;
    for (let k = 0; k < this.N; k++) {
      const a = this.alpha[k];
      if (a <= 1e-7) continue;
      const frac = Math.min(1, a / C), bound = a >= C * 0.999;
      const len = 0.1 + 0.85 * Math.sqrt(frac);
      const steps = Math.min(PIN_MAX - 1, Math.max(2, Math.ceil(len / 0.03)));
      const col = bound ? PIN_BOUND : PIN_FREE;
      const x = this.ppos[3 * k], y0 = this.ppos[3 * k + 1], z = this.ppos[3 * k + 2];
      for (let s = 0; s <= steps; s++) {
        const t = s / steps, top = s === steps;
        B.pos[3 * m] = x; B.pos[3 * m + 1] = y0 + len * t; B.pos[3 * m + 2] = z;
        B.color[4 * m] = col[0]; B.color[4 * m + 1] = col[1]; B.color[4 * m + 2] = col[2];
        B.color[4 * m + 3] = top ? 0.9 : 0.07 + 0.16 * t;
        B.size[m] = top ? 0.15 : 0.045;
        m++;
      }
    }
    this.pins.set(B);
    this.pins.count = m;
  }

  draw() {
    const E = this.E;
    E.drawPlane({ center: [0, FLOOR - 0.01, 0], half: [16, 16], cell: 0.5, line: FLOOR_LINE, fade: 0.15, round: 1 });
    E.drawMesh(this.mesh, { contours: true, minorStep: 0.5, zeroColor: ZERO_LINE, marginColor: MARGIN_LINE, polygonOffset: true });
    E.drawMesh(this.skirt, { light: [0.3, 0.6, 0.8] });
    if (this.show.points) E.drawPoints(this.dots, { shape: 'disc', depthWrite: true });
    if (this.show.water) {
      E.drawPlane({ center: [0, 0, 0], half: [this.halfX, this.halfZ], cell: 0.5, fill: [0.13, 0.36, 0.78, 0.2],
        line: [0.6, 0.78, 1.0, 0.1], fade: 0.985, round: 0, shimmer: 1 });
    }
    if (this.show.pins) E.drawPoints(this.pins, { shape: 'glow', blend: 'add', core: 0.12 });
  }

  // ------------------------------------------------------------ interaction
  hover(mx, my) {
    if (!this.res || !this.show.points) return tooltip(null);
    const k = this.E.pick(this.ppos, mx, my, { radius: 10 });
    if (k < 0) return tooltip(null);
    const gas = this.params.gas, g = this.lab[k], f = this.fp[k], a = this.alpha[k], C = this.res.C;
    const truth = g === gas, said = f >= 0, ok = truth === said;
    const role = a <= 1e-7 ? 'not a support vector'
      : a >= C * 0.999 ? 'a support vector <b>at the bound</b> (α = C)' : 'a support vector <b>on the margin</b> (0 &lt; α &lt; C)';
    tooltip(`<div class="tip-title">${swatch(gasVar(g)).outerHTML}${gasName(g)} sample</div>
      <div>f(x) = <b>${f.toFixed(2)}</b>, so the model says <b>${said ? gasName(gas) : `not ${gasName(gas)}`}</b>${verdict(ok)}</div>
      <div>α = <b>${a.toPrecision(3)}</b>, ${role}</div>`, mx, my);
  }

  key(e) {
    if (e.code === 'Space') { this.replay(); return true; }
    return false;
  }

  setGas(id) {
    this.params.gas = id;
    for (const el of this.chips.children) {
      el.classList.toggle('active', +el.dataset.id === id);
      el.setAttribute('aria-pressed', String(+el.dataset.id === id));
    }
    for (const el of this.app.panels.left.querySelectorAll('[data-gasname]')) el.textContent = gasName(id);
    for (const el of this.app.panels.left.querySelectorAll('[data-gasswatch]')) el.style.setProperty('--c', gasVar(id));
    this.recolor = true;
    this.dirty = true;
    this.solve(false);
  }

  busy(on) { if (this.statusEl) this.statusEl.textContent = on ? 'Solving…' : ''; }

  // ------------------------------------------------------------ panels
  buildPanels() {
    const { left, right } = this.app.panels, gas = this.params.gas, meta = this.app.meta;
    this.chips = h('div', { class: 'chips', role: 'group', 'aria-label': 'Gas to detect' }, meta.gases.map((g) => h('button', {
      type: 'button', class: `chip${g.id === gas ? ' active' : ''}`, 'aria-pressed': String(g.id === gas), 'data-id': g.id,
      onclick: () => this.setGas(g.id),
    }, swatch(gasVar(g.id)), g.name)));
    const gs = slider({ label: 'γ', hint: 'bandwidth', min: 0.05, max: 50, value: this.params.gamma, log: true, format: fmt.gamma,
      oninput: (v) => { this.params.gamma = v; this.requestSolve(); } });
    const cs = slider({ label: 'C', hint: 'penalty per mistake', min: 0.1, max: 1000, value: this.params.C, log: true,
      format: (v) => (v >= 10 ? v.toFixed(0) : v.toPrecision(2)), oninput: (v) => { this.params.C = v; this.requestSolve(); } });
    const gname = () => h('span', { 'data-gasname': '' }, gasName(gas));
    left.replaceChildren(
      h('h2', {}, 'Kernel landscape'),
      h('p', { class: 'lead' }, 'An RBF SVM trained ', h('b', {}, 'live by our SMO solver'), ' answers “is this ', gname(), '?” with a score ',
        h('span', { class: 'mono' }, 'f(x)'), ' for every point of the plane, drawn as height.'),
      this.chips,
      h('div', { class: 'controls' }, gs.el, cs.el),
      h('div', { class: 'row' },
        h('button', { type: 'button', class: 'btn primary', onclick: () => this.replay() }, icon('play'), 'Replay training'),
        h('button', { type: 'button', class: 'btn', onclick: () => { this.params.gamma = 1; this.params.C = 10; gs.set(1); cs.set(10); this.solve(false); } }, 'Reset γ, C')),
      h('div', { class: 'toggles' },
        toggle('samples', this.show.points, (v) => { this.show.points = v; }),
        toggle('support vectors', this.show.pins, (v) => { this.show.pins = v; }),
        toggle('sea level', this.show.water, (v) => { this.show.water = v; })),
      h('div', { class: 'legend' },
        legendRow(h('span', { class: 'sw sw-square', 'data-gasswatch': '', style: { '--c': gasVar(gas) } }), ['land: says ', gname()], 'f > 0'),
        legendRow(swatch('var(--color-mark-sea)', 'square'), ['sea: says not ', gname()], 'f < 0'),
        legendRow(swatch('var(--color-mark-boundary)', 'line'), ['coastline: decision boundary'], 'f = 0'),
        legendRow(swatch('var(--color-mark-margin)', 'thin'), ['thin contours: the margin'], 'f = ±1'),
        legendRow(swatch('var(--color-mark-free)', 'pin'), ['support vector on the margin'], '0 < α < C'),
        legendRow(swatch('var(--color-model)', 'pin'), ['support vector at the bound'], 'α = C')),
      h('p', { class: 'note' }, 'Small γ: smooth hills that generalise. Large γ: a spike around every sample, i.e. overfitting. ',
        `The plane is the first two principal components of the 128 sensor features (batches 1 and 2, ${fmt.pct(this.explained, 0)} of the variance). `,
        `The SVM is trained on this 2D view (${this.N} samples) so that all of it is visible.`),
    );

    this.hud = {
      steps: h('span', { class: 'v' }, '…'), sv: h('span', { class: 'v' }, '…'),
      acc: h('span', { class: 'v' }, '…'), ms: h('span', { class: 'v' }, '…'), split: h('p', { class: 'substat' }, ' '),
    };
    const chartBox = h('div', {});
    right.replaceChildren(
      h('div', { class: 'panel-head' },
        h('div', { class: 'heading' }, h('h2', {}, 'SMO solver'), h('p', { class: 'heading-sub' }, 'running in Python on the demo server')),
        (this.statusEl = h('span', { class: 'status', role: 'status' }, this.ctrl && !this.res ? 'Solving…' : ''))),
      h('div', { class: 'stats' },
        h('div', { class: 'stat' }, this.hud.steps, h('span', { class: 'k' }, 'SMO steps')),
        h('div', { class: 'stat' }, this.hud.sv, h('span', { class: 'k' }, 'support vectors')),
        h('div', { class: 'stat' }, this.hud.acc, h('span', { class: 'k' }, 'training accuracy')),
        h('div', { class: 'stat' }, this.hud.ms, h('span', { class: 'k' }, 'solve time'))),
      this.hud.split,
      h('h3', {}, 'Optimality gap per step'),
      chartBox,
      h('p', { class: 'note' }, 'Each SMO step moves two αs. Training stops when the largest KKT violation drops below tol = 10⁻³ ',
        '(the stopping rule LIBSVM uses). Space replays the run.'),
      h('div', { class: 'formula' },
        h('div', {}, 'f(x) = Σᵢ αᵢ yᵢ exp(−γ‖x − xᵢ‖²) + b'),
        h('div', { class: 'dim' }, 'max Σαᵢ − ½ ΣΣ αᵢαⱼyᵢyⱼ k(xᵢ,xⱼ)   s.t. 0 ≤ αᵢ ≤ C, Σαᵢyᵢ = 0')),
    );
    this.chart = new LineChart(chartBox, { height: 132 });
  }

  updateHud(force) {
    if (!this.res || !this.cur || !this.hud) return;
    const c = this.cur, r = this.res;
    const y = this.lab, gas = this.params.gas;
    let ok = 0;
    for (let k = 0; k < this.N; k++) ok += ((this.fp[k] >= 0) === (y[k] === gas)) ? 1 : 0;
    this.hud.steps.textContent = fmt.int(c.n);
    this.hud.sv.textContent = fmt.int(c.nsv);
    figure(this.hud.acc, fmt.pct(ok / this.N));
    figure(this.hud.ms, c.done || force ? fmt.ms(r.solve_ms) : '…');
    this.hud.split.textContent = `${fmt.int(c.nfree)} on the margin, ${fmt.int(c.nsv - c.nfree)} at the bound C. ${r.converged ? 'Converged.' : 'Stopped at the step limit.'}`;

    const pts = this.frames.filter((f) => f.n >= 1 && f.gap != null).map((f) => [f.n, f.gap]);
    if (!pts.length) return;
    const shown = pts.filter((p) => p[0] <= c.n + 1e-9);
    const maxN = Math.max(10, pts[pts.length - 1][0]);
    const gaps = pts.map((p) => p[1]);
    const ymin = Math.min(r.tol / 2, Math.min(...gaps) * 0.8), ymax = Math.max(...gaps) * 1.6;
    const decades = (a, b) => { const out = []; for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) out.push(10 ** e); return out; };
    const xt = decades(1, maxN);
    this.chart.set({
      x: { log: true, min: 1, max: maxN, ticks: xt, fmt: (v) => (v >= 1000 ? `${v / 1000}k` : `${v}`), tipFmt: (v) => `step ${fmt.int(v)}` },
      y: { log: true, min: ymin, max: ymax, ticks: decades(ymin, ymax).filter((_, i, a) => a.length < 5 || i % 2 === 0),
        fmt: (v) => `10${sup(Math.round(Math.log10(v)))}`, tipFmt: (v) => fmt.sci(v) },
      series: [{ name: 'KKT gap', color: MODEL, points: shown }],
      refs: [{ y: r.tol, label: 'tol 10⁻³', below: true, left: true }],
      cursor: c.n >= 1 ? { x: Math.max(1, c.n), y: c.gap, color: MODEL } : null,
    });
  }
}

function legendRow(mark, text, math) {
  return h('div', {}, h('span', { class: 'mark' }, mark), h('span', {}, ...text), h('span', { class: 'mono dim' }, math));
}

function blend(out, a, b, t) {
  for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * t;
}
