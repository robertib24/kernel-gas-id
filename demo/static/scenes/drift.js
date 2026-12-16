// Scene 3 - sensor drift. Every measurement of the 10 batches (36 months), placed by the three
// most gas-separating directions of the training batches (LDA, display only). The models were
// trained by the server on batches 1 and 2; red rings mark the samples the chosen model gets wrong.
import { LineChart } from '../charts.js';
import { MODEL, SERIES_OTHER, api, clamp, decode, figure, fmt, gasName, gasRGB, gasVar, h, icon, mix3, swatch, toast, toggle, tokenRGB, tooltip, verdict } from '../ui.js';

const SEC_PER_BATCH = 2.4;
const FLOOR = -3.1;
const MODEL_ORDER = ['linear', 'rbf', 'rff'];
const SHORT = { linear: 'linear SVM', rbf: 'RBF SVM (ours)', rff: 'RFF + linear' };
const OTHER_LINE = SERIES_OTHER;
const FLOOR_LINE = [...tokenRGB('--color-muted'), 0.2];   // the warm hairline grid
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);

export class DriftScene {
  constructor(app) {
    this.app = app;
    this.E = app.engine;
    this.layer = app.addLayer();
    this.view = { target: [0, -0.4, 0], dist: 14.5, az: 0.85, el: 0.36, limits: { minDist: 4, maxDist: 40, minEl: -0.3, maxEl: 1.5 } };
    this.batches = app.meta.batches;
    this.nb = this.batches.length;
    this.model = 'rbf';
    this.t = 0; this.tGoal = 0;          // continuous batch index (0 = batch 1)
    this.playing = false;
    this.iso = null;                     // isolated gas id
    this.show = { ghost: true, trails: true, history: false, errors: true };
    this.data = null;
  }

  async enter() {
    this.layer.hidden = false;
    this.buildPanels();
    if (!this.data) {
      this.app.loading('Training the linear, RBF (SMO) and RFF models on batches 1 and 2…');
      try {
        this.build(await api('/api/drift'));
        this.buildPanels();
      } catch (e) { toast(`Could not load the drift data: ${e.message}`); }
      this.app.loading(null);
    }
  }

  exit() { this.layer.hidden = true; this.playing = false; tooltip(null); this.syncPlay(); }

  build(d) {
    const E = this.E, gases = this.app.meta.gases.map((g) => g.id);
    const N = d.n, pos = decode(d.pos, Float32Array), lab = decode(d.labels, Uint8Array), bat = decode(d.batch, Uint8Array);
    const bidx = new Float32Array(N), gidx = new Float32Array(N), col = new Float32Array(N * 4), size = new Float32Array(N);
    const ids = this.batches.map((b) => b.id);
    for (let k = 0; k < N; k++) {
      bidx[k] = ids.indexOf(bat[k]);
      gidx[k] = gases.indexOf(lab[k]);
      col.set([...gasRGB(lab[k]), 1], 4 * k);
      size[k] = 0.075;
    }
    this.N = N; this.pos = pos; this.lab = lab; this.bidx = bidx; this.gidx = gidx; this.gases = gases;
    this.cloud = E.points().set({ pos, color: col, size, batch: bidx, cls: gidx });
    this.models = {};
    for (const key of MODEL_ORDER) {
      const m = d.models[key], pred = decode(m.pred, Uint8Array);
      const wrong = [];
      for (let k = 0; k < N; k++) if (pred[k] !== lab[k]) wrong.push(k);
      const ep = new Float32Array(wrong.length * 3), ec = new Float32Array(wrong.length * 4), es = new Float32Array(wrong.length);
      const eb = new Float32Array(wrong.length), eg = new Float32Array(wrong.length), red = tokenRGB('--color-critical');
      wrong.forEach((k, i) => {
        ep.set(pos.subarray(3 * k, 3 * k + 3), 3 * i); ec.set([...mix3(red, [1, 1, 1], 0.12), 1], 4 * i);
        es[i] = 0.2; eb[i] = bidx[k]; eg[i] = gidx[k];
      });
      this.models[key] = { ...m, pred, errors: E.points().set({ pos: ep, color: ec, size: es, batch: eb, cls: eg }) };
    }
    // centroid paths per gas
    this.paths = gases.map((g) => ({
      gas: g, color: mix3(gasRGB(g), [1, 1, 1], 0.25),
      nodes: d.centroids[g].map((c, i) => (c ? { i, p: c } : null)).filter(Boolean),
    }));
    this.trails = E.points();
    this.trailBuf = { pos: new Float32Array(60000), color: new Float32Array(80000), size: new Float32Array(20000),
      batch: new Float32Array(20000), cls: new Float32Array(20000) };
    this.tags = this.paths.map((p) => {
      const el = h('div', { class: 'tag' }, swatch(gasVar(p.gas)), gasName(p.gas));
      this.layer.append(el);
      return el;
    });
    this.data = d;
  }

  // ------------------------------------------------------------ time
  goTo(i) { this.playing = false; this.syncPlay(); this.tGoal = clamp(i, 0, this.nb - 1); }

  togglePlay() {
    if (!this.data) return;
    if (!this.playing && this.tGoal >= this.nb - 1) { this.t = this.tGoal = 0; }
    this.playing = !this.playing;
    this.syncPlay();
  }

  syncPlay() {
    if (!this.playBtn) return;
    this.playBtn.replaceChildren(icon(this.playing ? 'pause' : 'play'));
    this.playBtn.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
    this.playBtn.title = this.playing ? 'Pause (Space)' : 'Play (Space)';
  }

  update(dt) {
    if (!this.data) return;
    if (this.playing) {
      this.tGoal = Math.min(this.nb - 1, this.tGoal + dt / SEC_PER_BATCH);
      this.t = this.tGoal;
      if (this.tGoal >= this.nb - 1) { this.playing = false; this.syncPlay(); }
    } else {
      this.t += (this.tGoal - this.t) * (1 - Math.exp(-dt * 6));
      if (Math.abs(this.tGoal - this.t) < 1e-3) this.t = this.tGoal;
    }
    const idx = Math.min(this.nb - 1, Math.round(this.t));
    if (idx !== this.shownIdx || this.model !== this.shownModel) { this.shownIdx = idx; this.shownModel = this.model; this.updateHud(); }
    this.updateTimeline();
  }

  visibility() {
    const A = new Float32Array(16), t = this.t, i = Math.floor(t), u = t - i;
    const s = clamp((u - 0.55) / 0.45, 0, 1), e = s * s * (3 - 2 * s);   // hold, then cross-fade
    A[i] = 1 - e;
    if (i + 1 < this.nb) A[i + 1] = e;
    if (this.show.history) for (let j = 0; j < this.nb; j++) if (j < t) A[j] = Math.max(A[j], 0.12);
    return A;
  }

  draw() {
    if (!this.data) return;
    const E = this.E, A = this.visibility();
    const C = new Float32Array(8).fill(1);
    if (this.iso != null) this.gases.forEach((g, i) => { C[i] = g === this.iso ? 1 : 0.05; });
    E.drawPlane({ center: [0, FLOOR, 0], half: [22, 22], cell: 1, line: FLOOR_LINE, fade: 0.12, round: 1 });
    if (this.show.ghost) {
      const G = new Float32Array(16);
      this.batches.forEach((b, i) => { if (b.train) G[i] = 0.055; });
      E.drawPoints(this.cloud, { shape: 'glow', blend: 'add', sizeMul: 1.9, batchA: G, classA: C, core: 0.1 });
    }
    if (this.show.trails) this.drawTrails(C);
    E.drawPoints(this.cloud, { shape: 'disc', batchA: A, classA: C });
    if (this.show.errors) E.drawPoints(this.models[this.model].errors, { shape: 'ring', blend: 'alpha', batchA: A, classA: C });
  }

  drawTrails(C) {
    const B = this.trailBuf, t = this.t, segs = 26;
    let m = 0;
    const push = (p, c, a, s) => {
      if (m >= B.size.length) return;
      B.pos[3 * m] = p[0]; B.pos[3 * m + 1] = p[1]; B.pos[3 * m + 2] = p[2];
      B.color[4 * m] = c[0]; B.color[4 * m + 1] = c[1]; B.color[4 * m + 2] = c[2]; B.color[4 * m + 3] = a;
      B.size[m] = s; m++;
    };
    this.paths.forEach((path, gi) => {
      const tag = this.tags[gi], nodes = path.nodes, iso = C[gi];
      let head = null;
      for (let k = 0; k < nodes.length; k++) {
        const nk = nodes[k];
        if (nk.i > t + 1e-6) break;
        push(nk.p, path.color, 0.9 * iso, 0.16);
        head = nk.p;
        const nx = nodes[k + 1];
        if (!nx) continue;
        const gap = nx.i - nk.i > 1;
        const frac = gap ? (t >= nx.i ? 1 : 0) : clamp(t - nk.i, 0, 1);
        if (frac <= 0) continue;
        const p0 = nodes[Math.max(0, k - 1)].p, p3 = nodes[Math.min(nodes.length - 1, k + 2)].p;
        const n = Math.ceil(segs * frac);
        for (let s = 1; s <= n; s++) {
          const u = (s / segs);
          if (u > frac) break;
          if (gap && s % 3) continue;
          const p = catmull(p0, nk.p, nx.p, p3, u);
          const age = (nk.i + u) / Math.max(1, t);
          push(p, path.color, (gap ? 0.3 : 0.25 + 0.45 * age) * iso, 0.075);
          head = p;
        }
      }
      // label at the head of the trail, if the gas is in the current batch
      const present = nodes.some((nd) => nd.i === Math.round(t));
      const pr = head && this.show.trails && iso > 0.5 ? this.E.project(head[0], head[1], head[2]) : null;
      tag.style.display = pr && present ? '' : 'none';
      if (pr) tag.style.transform = `translate(${pr.x + 10}px, ${pr.y - 10}px) translate(0, -50%)`;
    });
    this.trails.set(B);
    this.trails.count = m;
    this.E.drawPoints(this.trails, { shape: 'glow', blend: 'add', core: 0.3 });
  }

  hover(mx, my) {
    if (!this.data) return tooltip(null);
    const A = this.visibility();
    const k = this.E.pick(this.pos, mx, my, {
      radius: 9, filter: (i) => A[this.bidx[i]] > 0.5 && (this.iso == null || this.lab[i] === this.iso),
    });
    if (k < 0) return tooltip(null);
    const b = this.batches[this.bidx[k]], m = this.models[this.model], p = m.pred[k], g = this.lab[k];
    tooltip(`<div class="tip-title">${swatch(gasVar(g)).outerHTML}${gasName(g)}</div>
      <div>Batch ${b.id}, ${b.label}${b.train ? ', training data' : ''}</div>
      <div>${m.label} says ${swatch(gasVar(p)).outerHTML}<b>${gasName(p)}</b>${verdict(p === g)}</div>`, mx, my);
  }

  key(e) {
    if (e.code === 'Space') { this.togglePlay(); return true; }
    if (e.code === 'ArrowRight') { this.goTo(Math.round(this.tGoal) + 1); return true; }
    if (e.code === 'ArrowLeft') { this.goTo(Math.round(this.tGoal) - 1); return true; }
    return false;
  }

  setModel(key) {
    this.model = key;
    for (const el of this.modelCards) el.setAttribute('aria-pressed', String(el.dataset.key === key));
    this.updateHud();
    this.buildTimeline();
  }

  setIso(id) {
    this.iso = this.iso === id ? null : id;
    for (const el of this.gasChips.children) {
      el.classList.toggle('active', this.iso == null || +el.dataset.id === this.iso);
      el.setAttribute('aria-pressed', String(+el.dataset.id === this.iso));
    }
  }

  // ------------------------------------------------------------ panels
  buildPanels() {
    const { left, right, bottom } = this.app.panels;
    const d = this.data;
    const testIdx = this.batches.map((b, i) => (b.train ? -1 : i)).filter((i) => i >= 0);
    const mean = (key) => (d ? testIdx.reduce((s, i) => s + d.models[key].acc[i], 0) / testIdx.length : null);
    this.modelCards = MODEL_ORDER.map((key) => h('button', {
      type: 'button', class: 'model', 'aria-pressed': String(key === this.model), 'data-key': key, onclick: () => this.setModel(key),
    },
    h('span', { class: 'radio', 'aria-hidden': 'true' }),
    h('span', { class: 'model-name' }, this.app.meta.drift_models[key].label),
    h('span', { class: 'model-acc' }, d ? [h('span', { class: 'num' }, fmt.pct(mean(key))), ' mean on batches 3 to 10'] : 'training…'),
    h('span', { class: 'model-params mono' }, this.app.meta.drift_models[key].params)));
    this.gasChips = h('div', { class: 'chips', role: 'group', 'aria-label': 'Isolate a gas' }, this.app.meta.gases.map((g) => h('button', {
      type: 'button', class: `chip${this.iso == null || this.iso === g.id ? ' active' : ''}`, 'aria-pressed': String(this.iso === g.id),
      'data-id': g.id, onclick: () => this.setIso(g.id),
    }, swatch(gasVar(g.id)), g.name)));
    left.replaceChildren(
      h('h2', {}, 'Sensor drift'),
      h('p', { class: 'lead' }, 'Each dot is one measurement: a puff of gas over the 16-sensor array, recorded across 36 months. The models only ever saw ',
        h('b', {}, 'batches 1 and 2'), ' (the faint cloud). As the sensors age, the same gas reads differently, the clouds wander off, and ',
        h('span', { class: 'nowrap' }, swatch('var(--color-critical)', 'ring'), 'red rings'), ' mark the samples the model now gets wrong.'),
      h('div', { class: 'models', role: 'group', 'aria-label': 'Model' }, this.modelCards),
      h('p', { class: 'subhead' }, 'Gases (click one to isolate it)'),
      this.gasChips,
      h('div', { class: 'toggles' },
        toggle('training cloud', this.show.ghost, (v) => { this.show.ghost = v; }),
        toggle('drift trails', this.show.trails, (v) => { this.show.trails = v; }),
        toggle('earlier batches', this.show.history, (v) => { this.show.history = v; }),
        toggle('mistakes', this.show.errors, (v) => { this.show.errors = v; })),
      h('p', { class: 'note' }, 'View: the three directions that best separate the gases in batches 1 and 2 (LDA), with long tails compressed. ',
        'It is for display only: every model classifies from all 128 features. Trails follow the median of each gas, batch by batch.'),
    );

    this.hud = {
      batch: h('h2', {}, 'Batch'), months: h('p', { class: 'heading-sub' }, ' '),
      acc: h('span', { class: 'hero' }, '…'), sub: h('span', { class: 'hero-sub' }, ' '),
    };
    this.legendRow = h('div', { class: 'series-legend' });
    const chartBox = h('div', {});
    this.recallBox = h('div', { class: 'bars' });
    this.mistake = h('p', { class: 'mistake' }, ' ');
    right.replaceChildren(
      h('div', { class: 'heading' }, this.hud.batch, this.hud.months),
      h('div', { class: 'hero-row' }, this.hud.acc, this.hud.sub),
      h('h3', {}, 'Accuracy per batch'),
      this.legendRow,
      chartBox,
      h('h3', {}, 'Recall per gas in this batch'),
      this.recallBox,
      this.mistake,
    );
    this.chart = new LineChart(chartBox, { height: 128 });

    this.playBtn = h('button', { type: 'button', class: 'play', onclick: () => this.togglePlay() });
    this.syncPlay();
    this.track = h('div', { class: 'track' });
    bottom.replaceChildren(h('div', { class: 'timeline' }, this.playBtn, this.track));
    this.buildTimeline();
    if (d) this.updateHud();
  }

  monthX(m) { return (m / 37) * 100; }

  buildTimeline() {
    if (!this.track) return;
    const d = this.data, accs = d ? d.models[this.model].acc : null;
    const axis = h('div', { class: 'axis' });
    if (this.app.meta.source === 'uci') {
      for (let m = 0; m <= 36; m += 6) axis.append(h('span', { style: { left: `${this.monthX(m)}%` } }, m === 0 ? 'month 0' : `${m}`));
    }
    this.stops = this.batches.map((b, i) => h('button', {
      class: `stop${b.train ? ' train' : ''}`, style: { left: `${this.monthX(b.month)}%` }, onclick: () => this.goTo(i),
      type: 'button', title: `Batch ${b.id}, ${b.label}${accs ? `: ${fmt.pct(accs[i])} correct` : ''}`,
    },
    h('span', { class: 'bar', style: { '--v': accs ? Math.max(0.06, accs[i]) : 0.06 } }),
    h('span', { class: 'lbl' }, `B${b.id}`)));
    this.head = h('div', { class: 'playhead' });
    this.track.replaceChildren(axis, ...this.stops, this.head);
    this.shownIdx = -1;
  }

  updateTimeline() {
    if (!this.head) return;
    const i = Math.floor(this.t), u = this.t - i, b0 = this.batches[i], b1 = this.batches[Math.min(this.nb - 1, i + 1)];
    this.head.style.left = `${this.monthX(b0.month + (b1.month - b0.month) * u)}%`;
    const cur = Math.round(this.t);
    this.stops?.forEach((s, j) => s.classList.toggle('current', j === cur));
  }

  updateHud() {
    if (!this.data || !this.hud) return;
    const i = Math.min(this.nb - 1, Math.round(this.t)), b = this.batches[i], m = this.data.models[this.model];
    this.hud.batch.textContent = `Batch ${b.id}`;
    this.hud.months.textContent = `${cap(b.label)}${b.train ? ', training data' : ''}`;
    figure(this.hud.acc, fmt.pct(m.acc[i], 0));
    this.hud.sub.innerHTML = `of ${fmt.int(b.n)} samples classified right by <b>${SHORT[this.model]}</b>`;
    this.app.caption(`<b>Batch ${b.id}</b>, ${b.label}: ${SHORT[this.model]} ${fmt.pct(m.acc[i], 0)} correct`);

    // accuracy per batch, chosen model emphasised
    const ids = this.batches.map((x) => x.id);
    const series = MODEL_ORDER.map((key) => ({
      name: SHORT[key], color: key === this.model ? MODEL : OTHER_LINE, faded: key !== this.model, width: key === this.model ? 2 : 1.5,
      markers: key === this.model, points: ids.map((id, j) => [id, this.data.models[key].acc[j]]),
    }));
    this.legendRow.replaceChildren(...MODEL_ORDER.map((key) => h('span', { class: key === this.model ? 'on' : '' },
      h('span', { class: 'sw sw-line', style: { '--c': key === this.model ? MODEL : OTHER_LINE } }), SHORT[key])));
    const trainIds = this.batches.filter((x) => x.train).map((x) => x.id);
    this.chart.set({
      x: { min: ids[0] - 0.3, max: ids[ids.length - 1] + 0.3, ticks: ids, fmt: (v) => `${v}`, tipFmt: (v) => `batch ${v}` },
      y: { min: 0.2, max: 1.02, ticks: [0.25, 0.5, 0.75, 1], fmt: (v) => `${Math.round(v * 100)}%`, tipFmt: (v) => fmt.pct(v) },
      series,
      bands: trainIds.length ? [{ x0: Math.min(...trainIds) - 0.3, x1: Math.max(...trainIds) + 0.3, label: 'train' }] : [],
      cursor: { x: b.id, y: m.acc[i], color: MODEL },
      padLeft: 34,
    });

    // recall per gas + the most frequent confusion
    const conf = m.confusion[i];
    this.recallBox.replaceChildren(...this.gases.map((g, gi) => {
      const r = m.recall[i][gi], n = conf[gi].reduce((a, c) => a + c, 0);
      return h('div', { class: 'bar-row' },
        h('span', { class: 'bar-name' }, swatch(gasVar(g)), gasName(g)),
        h('span', { class: 'bar-track' }, r == null ? null : h('span', { class: 'bar-fill', style: { '--v': Math.max(0.005, r), '--c': gasVar(g) } })),
        h('span', { class: `bar-val${r == null ? ' absent' : ''}` }, r == null ? 'absent' : `${Math.round(r * 100)}%`));
    }));
    let best = null;
    conf.forEach((row, a) => row.forEach((c, p) => { if (a !== p && c > 0 && (!best || c > best.c)) best = { a, p, c, n: row.reduce((x, y) => x + y, 0) }; }));
    this.mistake.innerHTML = best
      ? `Most common mistake: ${swatch(gasVar(this.gases[best.a])).outerHTML}<b>${gasName(this.gases[best.a])}</b> read as ${swatch(gasVar(this.gases[best.p])).outerHTML}<b>${gasName(this.gases[best.p])}</b>, ${fmt.int(best.c)} of ${fmt.int(best.n)} samples.`
      : 'No mistakes in this batch.';
  }
}

function catmull(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t, o = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    o[k] = 0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3);
  }
  return o;
}
