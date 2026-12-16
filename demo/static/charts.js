// Small canvas line charts for the side panels: thin 2px lines, hairline grid, dashed
// reference lines with name + number, a cursor marker, and a hover crosshair + tooltip.
import { h, INK, INK2, MUTED, PAPER3, RULE, RULE2, RULE_STRONG, token } from './ui.js';

const GRID = RULE, AXIS = RULE_STRONG, WELL = PAPER3;   // the chart sits in a sunk well (style.css .chart)
const LABEL_FONT = `${token('--text-2xs')} ${token('--font-body')}`;
const TICK_FONT = `${token('--text-2xs')} ${token('--font-mono')}`;   // measured values set in the mono

export class LineChart {
  constructor(container, { height = 128 } = {}) {
    this.canvas = h('canvas');
    this.tip = h('div', { class: 'chart-tip' });
    this.wrap = h('div', { class: 'chart', style: { height: `${height}px` } }, this.canvas, this.tip);
    container.append(this.wrap);
    this.hoverX = null;
    this.spec = null;
    this.canvas.addEventListener('pointermove', (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.hoverX = e.clientX - r.left;
      this.draw();
    });
    this.canvas.addEventListener('pointerleave', () => { this.hoverX = null; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(this.wrap);
  }

  set(spec) { this.spec = spec; this.draw(); }

  draw() {
    const s = this.spec;
    const cv = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = this.wrap.clientWidth, H = this.wrap.clientHeight;
    if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.style.width = `${W}px`; }
    if (cv.height !== Math.round(H * dpr)) { cv.height = Math.round(H * dpr); cv.style.height = `${H}px`; }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!s) return;

    const pad = { l: s.padLeft ?? 38, r: s.padRight ?? 10, t: 8, b: 20 };
    const tx = (v) => (s.x.log ? Math.log10(v) : v), ty = (v) => (s.y.log ? Math.log10(v) : v);
    const x0 = tx(s.x.min), x1 = tx(s.x.max), y0 = ty(s.y.min), y1 = ty(s.y.max);
    const X = (v) => pad.l + ((tx(v) - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const Y = (v) => H - pad.b - ((ty(Math.min(Math.max(v, s.y.min), s.y.max)) - y0) / (y1 - y0)) * (H - pad.t - pad.b);
    ctx.font = LABEL_FONT;
    ctx.textBaseline = 'middle';

    // shaded x-bands (e.g. training batches), lifted a step off the well
    for (const b of s.bands || []) {
      ctx.fillStyle = RULE2;
      ctx.fillRect(X(b.x0), pad.t, X(b.x1) - X(b.x0), H - pad.t - pad.b);
      if (b.label) { ctx.fillStyle = MUTED; ctx.textAlign = 'center'; ctx.fillText(b.label, (X(b.x0) + X(b.x1)) / 2, pad.t + 7); }
    }
    // grid + y ticks
    ctx.font = TICK_FONT;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (const t of s.y.ticks || []) {
      const y = Math.round(Y(t)) + 0.5;
      ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.fillStyle = MUTED; ctx.fillText((s.y.fmt || String)(t), pad.l - 6, y);
    }
    ctx.strokeStyle = AXIS;
    ctx.beginPath(); ctx.moveTo(pad.l, H - pad.b + 0.5); ctx.lineTo(W - pad.r, H - pad.b + 0.5); ctx.stroke();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of s.x.ticks || []) {
      const label = (s.x.fmt || String)(t), half = ctx.measureText(label).width / 2;
      ctx.fillStyle = MUTED;
      ctx.fillText(label, Math.min(Math.max(X(t), half + 2), W - half - 2), H - pad.b + 5);   // end labels stay inside the well
    }
    ctx.textBaseline = 'middle';
    ctx.font = LABEL_FONT;

    // dashed references (name + number at the end)
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1.5;
    for (const r of s.refs || []) {
      ctx.strokeStyle = INK2;
      ctx.beginPath();
      if (r.y != null) { ctx.moveTo(pad.l, Y(r.y)); ctx.lineTo(W - pad.r, Y(r.y)); }
      else r.points.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const r of s.refs || []) {
      if (!r.label) continue;
      const [lx, ly] = r.y != null ? [W - pad.r, Y(r.y)] : [X(r.labelAt[0]), Y(r.labelAt[1])];
      ctx.fillStyle = INK2;
      if (r.left) { ctx.textAlign = 'left'; ctx.fillText(r.label, pad.l + 4, ly + (r.below ? 9 : -8)); }
      else { ctx.textAlign = 'right'; ctx.fillText(r.label, lx - 2, ly + (r.below ? 9 : -8)); }
    }

    // series (faded ones first)
    const series = [...(s.series || [])].sort((a, b) => (a.faded ? 0 : 1) - (b.faded ? 0 : 1));
    for (const se of series) {
      if (!se.points.length) continue;
      ctx.strokeStyle = se.color;
      ctx.globalAlpha = se.faded ? 0.55 : 1;
      ctx.lineWidth = se.width || 2;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.beginPath();
      let pen = false;
      for (const [x, y] of se.points) {
        if (y == null) { pen = false; continue; }
        if (pen) ctx.lineTo(X(x), Y(y)); else ctx.moveTo(X(x), Y(y));
        pen = true;
      }
      ctx.stroke();
      if (se.markers) for (const [x, y] of se.points) if (y != null) dot(ctx, X(x), Y(y), 3.2, se.color);
      ctx.globalAlpha = 1;
      if (se.endLabel) {
        const last = [...se.points].reverse().find((p) => p[1] != null);
        if (last) { ctx.textAlign = 'left'; ctx.fillStyle = se.faded ? MUTED : INK; ctx.fillText(se.endLabel, X(last[0]) + 7, Y(last[1]) + (se.endDy || 0)); }
      }
    }

    // cursor: vertical line + marker
    if (s.cursor) {
      const cx = X(s.cursor.x);
      ctx.strokeStyle = RULE_STRONG; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(cx) + 0.5, pad.t); ctx.lineTo(Math.round(cx) + 0.5, H - pad.b); ctx.stroke();
      if (s.cursor.y != null) dot(ctx, cx, Y(s.cursor.y), 4.5, s.cursor.color || INK);
    }

    // hover crosshair + tooltip (nearest x among the series' points)
    this.tip.classList.remove('show');
    if (this.hoverX != null && s.series?.length) {
      let best = null;
      for (const se of s.series) for (const p of se.points) {
        if (p[1] == null) continue;
        const d = Math.abs(X(p[0]) - this.hoverX);
        if (!best || d < best.d) best = { d, x: p[0] };
      }
      if (best && best.d < 40) {
        const hx = Math.round(X(best.x)) + 0.5;
        ctx.strokeStyle = MUTED; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, H - pad.b); ctx.stroke();
        const rows = [];
        for (const se of s.series) {
          const p = se.points.find((q) => q[0] === best.x && q[1] != null);
          if (!p) continue;
          dot(ctx, X(p[0]), Y(p[1]), 4, se.color);
          rows.push(`<div><span class="sw sw-dot" style="--c:${se.color}"></span>${se.name}<b>${(s.y.tipFmt || s.y.fmt || String)(p[1])}</b></div>`);
        }
        this.tip.innerHTML = `<div class="tip-title">${(s.x.tipFmt || s.x.fmt || String)(best.x)}</div>${rows.join('')}`;
        this.tip.classList.add('show');
        const tw = this.tip.offsetWidth;
        this.tip.style.left = `${Math.min(Math.max(hx + 10, 0), W - tw - 2) - (hx + 10 + tw > W ? 20 : 0)}px`;
        this.tip.style.top = '4px';
      }
    }
  }
}

function dot(ctx, x, y, r, color) {
  ctx.beginPath(); ctx.arc(x, y, r + 2, 0, Math.PI * 2); ctx.fillStyle = WELL; ctx.fill();
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
}
