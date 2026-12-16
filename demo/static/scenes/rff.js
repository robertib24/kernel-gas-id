// Scene 2 - Random Fourier features rebuild the RBF Gram matrix.
// White dots: the exact kernel k(x_i, x_j) for 60 training samples (10 per gas).
// Surface: the estimate (2/D) sum_j cos(w_j'x_i + b_j) cos(w_j'x_k + b_j) from the first D random
// features drawn by kgid.RandomFourierFeatures on the server. Thin lines: the error per pair.
import { gridIndex, gridNormals } from '../gl.js';
import { LineChart } from '../charts.js';
import { INK, MODEL, api, clamp, decode, figure, fmt, gasName, gasRGB, gasVar, h, icon, mix3, slider, swatch, toast, toggle, tokenRGB, tooltip } from '../ui.js';

const SPAN = 7.2;        // matrix width in world units
const KH = 2.3;          // height per unit of kernel value
const LO = -0.8, HI = 1.8;
const CALM = tokenRGB('--color-ramp-calm'), HOT = tokenRGB('--color-ramp-hot');   // surface colour = error
const EXACT = tokenRGB('--color-mark-exact'), ERR = tokenRGB('--color-mark-error');
const FLOOR_LINE = [...tokenRGB('--color-muted'), 0.2];                            // warm hairline grids
const BASE_FILL = [...tokenRGB('--color-ink'), 0.03], BASE_LINE = [...tokenRGB('--color-ink-2'), 0.1];
const GROW_SECONDS = 10;                                                            // the Grow D button turns into Stop meanwhile

export class RffScene {
  constructor(app) {
    this.app = app;
    this.E = app.engine;
    this.layer = app.addLayer();
    this.view = { target: [0, 0.35, 0.5], dist: 14.8, az: -0.62, el: 0.58, limits: { minDist: 3, maxDist: 30, minEl: -0.1, maxEl: 1.5 } };
    this.seed = 0;
    this.D = 1;
    this.show = { dots: true, residuals: true, surface: true };
    this.data = null;
    this.anim = null;
  }

  async enter() {
    this.layer.hidden = false;
    this.buildPanels();
    if (!this.data) await this.load(this.seed);
    else { this.dirty = true; }
  }

  exit() { this.layer.hidden = true; tooltip(null); this.anim = null; this.syncGrow(); }

  async load(seed) {
    if (this.redrawBtn) this.redrawBtn.disabled = true;
    try {
      const r = await api(`/api/rff?seed=${seed}`);
      this.seed = seed;
      const first = !this.data;
      this.data = r;
      const n = (this.n = r.n);
      this.K = decode(r.K, Float32Array);
      this.cos = decode(r.cos, Float32Array);          // feature-major: d_max x n
      this.S = new Float64Array(n * n);
      this.Kh = new Float32Array(n * n);
      this.Dcur = 0;
      if (first) this.buildStatic();
      this.setD(this.D, true);
    } catch (e) { toast(`Could not load random features: ${e.message}`); }
    if (this.redrawBtn) this.redrawBtn.disabled = false;
  }

  // ------------------------------------------------------------ geometry
  xz(i, j) { const n = this.n; return [(i / (n - 1) - 0.5) * SPAN, (j / (n - 1) - 0.5) * SPAN]; }

  buildStatic() {
    const n = this.n, NV = n * n, E = this.E;
    this.vpos = new Float32Array(NV * 3); this.vnrm = new Float32Array(NV * 3); this.vcol = new Float32Array(NV * 4);
    this.dpos = new Float32Array(NV * 3);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const k = j * n + i, [x, z] = this.xz(i, j);
      this.vpos[3 * k] = x; this.vpos[3 * k + 2] = z;
      this.dpos.set([x, KH * this.K[k], z], 3 * k);
    }
    this.mesh = E.mesh().index(gridIndex(n));
    const dcol = new Float32Array(NV * 4), dsize = new Float32Array(NV);
    for (let k = 0; k < NV; k++) { dcol.set([...EXACT, 0.95], 4 * k); dsize[k] = 0.05; }
    this.dots = E.points().set({ pos: this.dpos, color: dcol, size: dsize });
    this.dotGlow = E.points().set({ pos: this.dpos, color: dcol.map((v, i) => (i % 4 === 3 ? 0.16 : v)), size: dsize.map(() => 0.16) });
    this.res = E.lines();
    this.rpos = new Float32Array(NV * 6);
    this.rcol = new Float32Array(NV * 8);
    // gas bands along two edges + labels
    const labels = this.data.labels, bp = [], bc = [], bs = [];
    const blocks = [];
    for (let i = 0; i < n; i++) {
      if (!blocks.length || blocks[blocks.length - 1].gas !== labels[i]) blocks.push({ gas: labels[i], a: i, b: i });
      blocks[blocks.length - 1].b = i;
    }
    this.blocks = blocks;
    const off = SPAN / 2 + 0.32;
    for (const blk of blocks) {
      const c = gasRGB(blk.gas);
      const [xa] = this.xz(blk.a, 0), [xb] = this.xz(blk.b, 0);
      for (let x = xa - 0.03; x <= xb + 0.03; x += 0.035) {
        bp.push(x, 0, off, -off, 0, x); bc.push(...c, 0.8, ...c, 0.8); bs.push(0.1, 0.1);
      }
    }
    this.bands = E.points().set({ pos: new Float32Array(bp), color: new Float32Array(bc), size: new Float32Array(bs) });
    this.tags = blocks.map((blk) => {
      const el = h('div', { class: 'tag' }, swatch(gasVar(blk.gas)), gasName(blk.gas));
      this.layer.append(el);
      const [xa] = this.xz(blk.a, 0), [xb] = this.xz(blk.b, 0);
      return { el, p: [(xa + xb) / 2, 0, SPAN / 2 + 0.75] };
    });
  }

  addFeatures(D) {
    const n = this.n, S = this.S, Z = this.cos;
    for (let j = this.Dcur; j < D; j++) {
      const off = j * n;
      for (let a = 0; a < n; a++) {
        const ca = Z[off + a], row = a * n;
        for (let b = a; b < n; b++) S[row + b] += ca * Z[off + b];
      }
    }
    this.Dcur = D;
  }

  setD(D, force = false, fromSlider = false) {
    if (!this.data) return;
    D = clamp(Math.round(D), 1, this.data.d_max);
    if (D === this.D && !force && this.Dcur === D) return;
    if (D < this.Dcur) { this.S.fill(0); this.Dcur = 0; }
    this.addFeatures(D);
    this.D = D;
    const n = this.n, S = this.S, Kh = this.Kh, K = this.K, s = 2 / D;
    let abs = 0, num = 0, den = 0;
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
      const v = s * (a <= b ? S[a * n + b] : S[b * n + a]);
      Kh[a * n + b] = v;
      const e = v - K[a * n + b];
      abs += Math.abs(e); num += e * e; den += K[a * n + b] ** 2;
    }
    this.err = { mae: abs / (n * n), rel: Math.sqrt(num / den) };
    this.dirty = true;
    if (!fromSlider) this.sliderD?.set(D);
  }

  rebuild() {
    const n = this.n, NV = n * n, Kh = this.Kh;
    for (let k = 0; k < NV; k++) {
      const v = clamp(Kh[k], LO, HI), y = KH * v;
      this.vpos[3 * k + 1] = y;
      const t = clamp(Math.abs(Kh[k] - this.K[k]) / 0.3, 0, 1);
      this.vcol.set(mix3(CALM, HOT, Math.pow(t, 0.7)), 4 * k);
      this.vcol[4 * k + 3] = 1;
      this.rpos.set([this.dpos[3 * k], this.dpos[3 * k + 1], this.dpos[3 * k + 2], this.dpos[3 * k], y, this.dpos[3 * k + 2]], 6 * k);
      const e = Math.min(1, Math.abs(Kh[k] - this.K[k]) * 3);
      this.rcol.set([...ERR, 0.1 + 0.45 * e, ...ERR, 0.1 + 0.45 * e], 8 * k);
    }
    gridNormals(this.vpos, n, n, this.vnrm);
    this.mesh.attr('pos', this.vpos).attr('normal', this.vnrm).attr('color', this.vcol).attr('value', this.Kh);
    this.res.set({ pos: this.rpos, color: this.rcol });
    this.updateHud();
  }

  update(dt) {
    if (!this.data) return;
    if (this.anim) {
      this.anim.t += dt;
      const p = clamp(this.anim.t / GROW_SECONDS, 0, 1);
      this.setD(2 ** (Math.log2(this.data.d_max) * p));
      if (p >= 1) { this.anim = null; this.syncGrow(); }
    }
    if (this.dirty) { this.rebuild(); this.dirty = false; }
  }

  draw() {
    if (!this.data) return;
    const E = this.E;
    E.drawPlane({ center: [0, LO * KH - 0.15, 0], half: [16, 16], cell: 0.6, line: FLOOR_LINE, fade: 0.15, round: 1 });
    E.drawPlane({ center: [0, 0, 0], half: [SPAN / 2 + 0.15, SPAN / 2 + 0.15], cell: SPAN / (this.n - 1) * 2,
      fill: BASE_FILL, line: BASE_LINE, fade: 0.97, round: 0 });
    E.drawPoints(this.bands, { shape: 'glow', blend: 'add' });
    if (this.show.dots) E.drawPoints(this.dots, { shape: 'disc', depthWrite: true });
    if (this.show.surface) E.drawMesh(this.mesh, { opacity: 0.84, light: [0.4, 0.9, 0.25] });
    if (this.show.residuals) E.drawLines(this.res, { blend: 'add' });
    if (this.show.dots) E.drawPoints(this.dotGlow, { shape: 'glow', blend: 'add' });
    for (const t of this.tags || []) {
      const p = E.project(...t.p);
      t.el.style.display = p ? '' : 'none';
      if (p) t.el.style.transform = `translate(${p.x}px, ${p.y}px) translate(-50%, -50%)`;
    }
  }

  hover(mx, my) {
    if (!this.data || !this.show.dots) return tooltip(null);
    const k = this.E.pick(this.dpos, mx, my, { radius: 8 });
    if (k < 0) return tooltip(null);
    const n = this.n, a = Math.floor(k / n), b = k % n, L = this.data.labels;
    const name = (i) => `${swatch(gasVar(L[i])).outerHTML}${gasName(L[i])} #${i - this.blocks.find((bl) => bl.gas === L[i]).a + 1}`;
    tooltip(`<div class="tip-title">${name(a)} × ${name(b)}</div>
      <div>exact k = <b>${this.K[k].toFixed(3)}</b></div>
      <div>estimate with D = ${fmt.int(this.D)}: <b>${this.Kh[k].toFixed(3)}</b> (error ${(this.Kh[k] - this.K[k]).toFixed(3)})</div>`, mx, my);
  }

  key(e) {
    if (e.code === 'Space') { this.toggleGrow(); return true; }
    return false;
  }

  // grow D from 1 to the maximum over GROW_SECONDS; with reduced motion, jump to the end
  grow() {
    if (!this.data) return;
    if (this.app.reduceMotion.matches) { this.anim = null; this.setD(this.data.d_max); }
    else { this.anim = { t: 0 }; this.setD(1); }
    this.syncGrow();
  }

  stopGrow() { this.anim = null; this.syncGrow(); }
  toggleGrow() { if (this.anim) this.stopGrow(); else this.grow(); }

  syncGrow() {
    if (!this.growBtn) return;
    this.growBtn.replaceChildren(...(this.anim ? [icon('stop'), 'Stop'] : [icon('play'), 'Grow D']));
  }

  // ------------------------------------------------------------ panels
  buildPanels() {
    const { left, right } = this.app.panels;
    this.sliderD = slider({ label: 'D', hint: 'random features', min: 1, max: 4096, value: this.D, log: true, step: 0.002,
      format: (v) => fmt.int(Math.round(v)), oninput: (v) => { this.stopGrow(); this.setD(v, false, true); } });
    this.growBtn = h('button', { type: 'button', class: 'btn primary', onclick: () => this.toggleGrow() });
    this.redrawBtn = h('button', { type: 'button', class: 'btn', onclick: () => this.load(this.seed + 1) }, icon('redraw'), 'New random waves');
    this.syncGrow();
    left.replaceChildren(
      h('h2', {}, 'Random features'),
      h('p', { class: 'lead' }, 'The exact RBF kernel compares every pair of samples: an n × n matrix (white dots, 60 samples, 10 per gas). ',
        h('b', {}, 'Bochner’s theorem'), ' turns the same kernel into an average over random cosine waves, so D waves give an estimate (the surface).'),
      h('div', { class: 'formula' },
        h('div', {}, 'k(x, y) = exp(−γ‖x − y‖²)'),
        h('div', {}, '≈ (2/D) Σⱼ cos(wⱼᵀx + bⱼ) cos(wⱼᵀy + bⱼ)'),
        h('div', { class: 'dim' }, 'wⱼ ~ N(0, 2γI),  bⱼ ~ U[0, 2π]')),
      h('div', { class: 'controls' }, this.sliderD.el),
      h('div', { class: 'row' }, this.growBtn, this.redrawBtn),
      h('div', { class: 'toggles' },
        toggle('exact kernel', this.show.dots, (v) => { this.show.dots = v; }),
        toggle('estimate', this.show.surface, (v) => { this.show.surface = v; }),
        toggle('error lines', this.show.residuals, (v) => { this.show.residuals = v; })),
      h('div', { class: 'legend' },
        legendRow(swatch('var(--color-mark-exact)', 'dot'), 'exact kernel value k(xᵢ, xⱼ)'),
        legendRow(h('span', { class: 'sw sw-ramp' }), 'random-feature estimate; brighter = further off'),
        legendRow(swatch('var(--color-mark-error)', 'thin'), 'error per pair, |K̂ − K|'),
        legendRow(h('span', { class: 'sw sw-bands' }, this.app.meta.gases.map((g) => h('i', { style: { '--c': gasVar(g.id) } }))),
          'samples grouped by gas: same-gas pairs form the raised blocks on the diagonal')),
      h('p', { class: 'note' }, 'γ = 0.03 (the best bandwidth from experiment 1), on all 128 standardised features. ',
        'Increasing D adds new waves to the same random draw, so you watch one estimate converge.'),
    );

    this.hud = { D: h('span', { class: 'v' }, '…'), mae: h('span', { class: 'v' }, '…'), rel: h('span', { class: 'v' }, '…'), acc: h('span', { class: 'v' }, '…') };
    const c1 = h('div', {}), c2 = h('div', {});
    right.replaceChildren(
      h('div', { class: 'heading' }, h('h2', {}, 'Kernel estimate'), h('p', { class: 'heading-sub' }, 'random Fourier features drawn by kgid.rff')),
      h('div', { class: 'stats' },
        h('div', { class: 'stat' }, this.hud.D, h('span', { class: 'k' }, 'random waves D')),
        h('div', { class: 'stat' }, this.hud.mae, h('span', { class: 'k' }, 'mean |K̂ − K|')),
        h('div', { class: 'stat' }, this.hud.rel, h('span', { class: 'k' }, '‖K̂ − K‖ / ‖K‖')),
        h('div', { class: 'stat' }, this.hud.acc, h('span', { class: 'k' }, 'test accuracy (exp 2)'))),
      h('h3', {}, 'Kernel error vs D'),
      c1,
      h('p', { class: 'note' }, 'Average over 8 random draws. Theory: error ∝ 1/√D, so 4× the waves halves it. Experiment 2 measured a log-log slope of −0.50.'),
      h('h3', {}, 'Classifier accuracy vs D (exp 2)'),
      c2,
      h('p', { class: 'note', 'data-exp2': '' }, 'A linear SVM on D random features, against the exact RBF kernel SVM (dashed).'),
    );
    this.chart1 = new LineChart(c1, { height: 124 });
    this.chart2 = new LineChart(c2, { height: 112 });
    if (this.data) this.updateHud();
  }

  updateHud() {
    if (!this.hud || !this.data) return;
    const r = this.data, D = this.D;
    this.hud.D.textContent = fmt.int(D);
    this.hud.mae.textContent = this.err.mae.toFixed(3);
    figure(this.hud.rel, fmt.pct(this.err.rel, 1));
    const ex = r.exp2;
    let acc = null;
    if (ex && D >= ex.D[0]) {
      const ld = Math.log2(D), xs = ex.D.map(Math.log2);
      let i = xs.findIndex((x) => x >= ld);
      if (i < 0) acc = ex.test_acc[ex.test_acc.length - 1];
      else if (i === 0) acc = ex.test_acc[0];
      else acc = ex.test_acc[i - 1] + (ex.test_acc[i] - ex.test_acc[i - 1]) * (ld - xs[i - 1]) / (xs[i] - xs[i - 1]);
    }
    figure(this.hud.acc, acc == null ? '…' : fmt.pct(acc));

    const cv = r.curve, ref = cv.mae[6] * Math.sqrt(cv.D[6]);
    const dt = [1, 16, 256, 4096];
    this.chart1.set({
      x: { log: true, min: 1, max: 4096, ticks: dt, fmt: (v) => fmt.int(v), tipFmt: (v) => `D = ${fmt.int(v)}` },
      y: { log: true, min: 0.008, max: 1.2, ticks: [0.01, 0.1, 1], fmt: (v) => `${v}`, tipFmt: (v) => v.toFixed(3) },
      series: [{ name: 'mean |K̂ − K|', color: MODEL, points: cv.D.map((d, i) => [d, cv.mae[i]]), markers: true }],
      refs: [{ points: [[1, ref], [4096, ref / 64]], label: '∝ 1/√D', labelAt: [4096, ref / 64], below: false }],
      cursor: { x: D, y: this.err.mae, color: INK },
    });
    const note = this.app.panels.right.querySelector('[data-exp2]');
    if (ex) {
      const lo = Math.min(...ex.test_acc, ex.exact_test_acc) - 0.03;
      this.chart2.set({
        x: { log: true, min: 1, max: 4096, ticks: dt, fmt: (v) => fmt.int(v), tipFmt: (v) => `D = ${fmt.int(v)}` },
        y: { min: lo, max: 1, ticks: [Math.ceil(lo * 20) / 20, 1].concat(lo < 0.9 ? [0.9] : []), fmt: (v) => `${Math.round(v * 100)}%`, tipFmt: (v) => fmt.pct(v) },
        series: [{ name: 'RFF + linear SVM', color: MODEL, points: ex.D.map((d, i) => [d, ex.test_acc[i]]), markers: true }],
        refs: [{ y: ex.exact_test_acc, label: `exact SVM ${fmt.pct(ex.exact_test_acc)}`, below: true, left: true }],
        cursor: { x: D, y: acc ?? undefined, color: INK },
      });
      if (note) note.style.display = '';
    } else {
      this.chart2.wrap.style.display = 'none';
      if (note) note.textContent = 'Run experiments/exp2_rff_dimension.py --gamma 0.03 to show the accuracy curve here.';
    }
    this.app.caption(`<b>D = ${fmt.int(D)}</b> random waves, error ${this.err.mae.toFixed(3)}`);
  }
}

function legendRow(mark, text) {
  return h('div', {}, h('span', { class: 'mark' }, mark), h('span', {}, text));
}
