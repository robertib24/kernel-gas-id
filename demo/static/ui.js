// Shared helpers: colour tokens, DOM building, base64 decoding, formatting, controls, icons.

// ---------------------------------------------------------------- colour tokens
// style.css declares every colour once, at :root. The canvas charts and the WebGL views read the
// same tokens here, so a legend swatch and the mark it names always share one value. (Module
// scripts run after the stylesheets in <head> have loaded, so the values are there.)
const ROOT_STYLE = getComputedStyle(document.documentElement);
export const token = (name) => ROOT_STYLE.getPropertyValue(name).trim();

const lin2srgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const unit = (v) => Math.min(1, Math.max(0, v));
function oklch(L, C, Hdeg) {
  const h = (Hdeg * Math.PI) / 180, a = C * Math.cos(h), b = C * Math.sin(h);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707612701 * s,
  ].map((c) => unit(lin2srgb(unit(c))));
}

/** Any colour string this demo uses ('#rrggbb', 'rgb(r, g, b)', 'oklch(L% C H)') to [r, g, b] in 0..1. */
export function rgb(str) {
  const s = String(str).trim();
  if (s[0] === '#') {
    const v = parseInt(s.slice(1), 16);
    return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }
  let m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/.exec(s);
  if (m) return [m[1] / 255, m[2] / 255, m[3] / 255];
  m = /^oklch\(\s*([\d.]+)(%?)\s+([\d.]+)\s+([\d.]+)/.exec(s);
  if (m) return oklch(m[2] ? m[1] / 100 : +m[1], +m[3], +m[4]);
  console.warn(`kgid: cannot read colour "${s}"`);
  return [0.5, 0.5, 0.5];
}
const cssRgb = ([r, g, b]) => `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
/** A token as an [r, g, b] triple, for WebGL. */
export const tokenRGB = (name) => rgb(token(name));
const tokenCss = (name) => cssRgb(tokenRGB(name));

// canvas inks (plain rgb() strings, which every canvas parses)
export const INK = tokenCss('--color-ink');
export const INK2 = tokenCss('--color-ink-2');
export const MUTED = tokenCss('--color-muted');
export const RULE = tokenCss('--color-rule');
export const RULE2 = tokenCss('--color-rule-2');
export const RULE_STRONG = tokenCss('--color-rule-strong');
export const PAPER2 = tokenCss('--color-paper-2');
export const PAPER3 = tokenCss('--color-paper-3');
export const MODEL = tokenCss('--color-model');            // what the model computed: violet, the one hue no gas uses
export const CRITICAL = tokenCss('--color-critical');      // a wrong prediction, always with an icon and a word
export const SERIES_OTHER = tokenCss('--color-series-other');

// one hue per gas, in fixed order
const GAS_RGB = [1, 2, 3, 4, 5, 6].map((i) => tokenRGB(`--color-gas-${i}`));
let gasIndex = new Map();
let gasNames = new Map();
export function setGases(gases) {
  gasIndex = new Map(gases.map((g, i) => [g.id, i]));
  gasNames = new Map(gases.map((g) => [g.id, g.name]));
}
const slot = (id) => (gasIndex.get(id) ?? 0) % GAS_RGB.length;
export const gasRGB = (id) => GAS_RGB[slot(id)];                 // WebGL
export const gasVar = (id) => `var(--color-gas-${slot(id) + 1})`; // DOM swatches
export const gasName = (id) => gasNames.get(id) ?? `gas ${id}`;

export const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// ---------------------------------------------------------------- data
export function decode(b64, Type) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Type(u8.buffer);
}

export async function api(path, signal) {
  const r = await fetch(path, { signal });
  let body;
  try { body = await r.json(); } catch { body = {}; }
  if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
  return body;
}

// ---------------------------------------------------------------- DOM
/** h('div', {class: 'x', onclick: fn}, child, 'text', ...) */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') for (const [p, x] of Object.entries(v)) p.startsWith('--') ? el.style.setProperty(p, x) : (el.style[p] = x);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(c));
  return el;
}

// one small icon set, drawn for this demo (16 x 16, stroked in currentColor)
const ICONS = {
  play: '<path d="M5 3.2v9.6L12.6 8z" fill="currentColor" stroke="none"/>',
  pause: '<path d="M5.5 3.5v9M10.5 3.5v9" stroke-width="2.2"/>',
  stop: '<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor" stroke="none"/>',
  redraw: '<path d="M13 8a5 5 0 1 1-1.46-3.54"/><path d="M13 2.5v3h-3"/>',
  check: '<path d="M3.5 8.5l3 3 6-7"/>',
  cross: '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/>',
};
export function icon(name) {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [k, v] of Object.entries({
    viewBox: '0 0 16 16', class: 'icon', 'aria-hidden': 'true', focusable: 'false', fill: 'none',
    stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
  })) s.setAttribute(k, v);
  s.innerHTML = ICONS[name];
  return s;
}
/** "right" or "wrong" for a tooltip: an icon and the word, never colour alone. */
export const verdict = (ok) => `<span class="verdict ${ok ? 'ok' : 'bad'}">${icon(ok ? 'check' : 'cross').outerHTML}${ok ? 'right' : 'wrong'}</span>`;

// ---------------------------------------------------------------- formatting
const NONE = '…';
export const fmt = {
  int: (v) => Math.round(v).toLocaleString('en-US'),
  pct: (v, d = 1) => (v == null ? NONE : `${(v * 100).toFixed(d)}%`),
  num: (v, d = 2) => (v == null ? NONE : Number(v).toFixed(d)),
  signed: (v, d = 2) => (v == null ? NONE : Number(v).toFixed(d).replace('-', '−')),
  ms: (v) => (v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(2)} s`),
  sci(v) {
    if (v == null || !isFinite(v)) return NONE;
    if (v === 0) return '0';
    const e = Math.floor(Math.log10(Math.abs(v)));
    if (e >= -2 && e <= 3) return Number(v).toPrecision(3);
    const m = v / 10 ** e;
    return `${m.toFixed(1)}×10${sup(e)}`;
  },
  gamma: (v) => (v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toPrecision(2)),
};
/** Writes a measured value into el, setting a trailing unit (%, ms, s) smaller beside the figure. */
export function figure(el, text) {
  const m = /^(.*\d)\s?(%|ms|s)$/.exec(text);
  el.replaceChildren(m ? m[1] : text);
  if (m) el.append(h('span', { class: 'unit' }, m[2]));
}
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
export const sup = (n) => String(n).split('').map((c) => SUP[c] ?? c).join('');

export const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---------------------------------------------------------------- controls
/** Labelled range input. log: value = 10^slider. Returns {el, set(v)}. */
export function slider({ label, hint, min, max, value, step = 0.01, log = false, format = String, oninput }) {
  const toS = (v) => (log ? Math.log10(v) : v), fromS = (s) => (log ? 10 ** s : s);
  const out = h('output', {}, format(value));
  const input = h('input', { type: 'range', min: toS(min), max: toS(max), step, value: toS(value) });
  const fill = () => input.style.setProperty('--fill', `${((input.value - input.min) / (input.max - input.min)) * 100}%`);
  input.addEventListener('input', () => {
    const v = fromS(parseFloat(input.value));
    out.textContent = format(v);
    fill();
    oninput && oninput(v);
  });
  fill();
  const el = h('label', { class: 'slider' },
    h('div', { class: 'slider-head' }, h('span', { class: 'slider-label' }, h('var', {}, label), hint ? h('small', {}, hint) : null), out),
    input);
  return { el, set(v) { input.value = toS(v); out.textContent = format(v); fill(); } };
}

export function toggle(label, checked, onchange) {
  const input = h('input', { type: 'checkbox', checked });
  input.addEventListener('change', () => onchange(input.checked));
  return h('label', { class: 'toggle' }, input, h('span', { class: 'switch' }), h('span', {}, label));
}

export function swatch(color, shape = 'dot') {
  return h('span', { class: `sw sw-${shape}`, style: { '--c': color } });
}

let tipEl;
export function tooltip(html, x, y) {
  tipEl = tipEl || document.getElementById('tooltip');
  if (html == null) { tipEl.classList.remove('show'); return; }
  tipEl.innerHTML = html;
  tipEl.classList.add('show');
  const r = tipEl.getBoundingClientRect();
  let tx = x + 16, ty = y + 14;
  if (tx + r.width > window.innerWidth - 8) tx = x - r.width - 16;
  if (ty + r.height > window.innerHeight - 8) ty = y - r.height - 14;
  tipEl.style.transform = `translate(${Math.round(tx)}px, ${Math.round(ty)}px)`;
}

/** Failures only: an effect the user can already see needs no toast. */
export function toast(msg) {
  const el = h('div', { class: 'toast', role: 'alert' }, msg);
  document.body.append(el);
  requestAnimationFrame(() => el.classList.add('show'));
  setTimeout(() => { el.classList.remove('show'); setTimeout(() => el.remove(), 400); }, 5200);
}
