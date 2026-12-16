// App shell: boots the engine, switches scenes, routes input, runs the render loop.
import { Engine } from './gl.js';
import { api, fmt, h, mix3, setGases, tokenRGB, tooltip } from './ui.js';
import { LandscapeScene } from './scenes/landscape.js';
import { RffScene } from './scenes/rff.js';
import { DriftScene } from './scenes/drift.js';

const $ = (s) => document.querySelector(s);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function fatal(msg) {
  $('#fatal').hidden = false;
  $('#fatal p').textContent = msg;
}

async function boot() {
  const canvas = $('#gl');
  let engine;
  try { engine = new Engine(canvas); } catch (e) {
    return fatal(`This demo needs WebGL2 (Safari 15+, Chrome, Edge or Firefox). ${e.message}`);
  }
  // the 3D background is the page's own paper, a shade lighter at the top
  const paper = tokenRGB('--color-paper');
  engine.bg = { top: tokenRGB('--color-paper-2'), bottom: mix3(paper, [0, 0, 0], 0.5) };
  engine.fogColor = paper;
  let meta;
  try { meta = await api('/api/meta'); } catch (e) {
    return fatal(`Cannot reach the demo server. Start it with “python demo/server.py” and open the address it prints. (${e.message})`);
  }
  setGases(meta.gases);

  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const app = {
    engine, meta, reduceMotion,
    panels: { left: $('#left'), right: $('#right'), bottom: $('#bottom') },
    labels: $('#labels'),
    addLayer() { const el = h('div', { class: 'layer' }); el.hidden = true; this.labels.append(el); return el; },
    caption(html) { const c = $('#caption'); c.innerHTML = html || ''; c.classList.toggle('show', !!html); },
    loading(msg) {
      const l = $('#loading');
      l.classList.toggle('show', !!msg);
      if (msg) l.querySelector('span').textContent = msg;
    },
  };

  $('#source').replaceChildren(...(meta.source === 'uci'
    ? [h('span', {}, 'UCI gas sensor array drift'),
      h('span', {}, `${fmt.int(meta.n_samples)} samples, ${meta.n_features} features, ${meta.batches.length} batches`)]
    : [h('span', {}, 'Synthetic e-nose (UCI data not found)'), h('span', {}, `${fmt.int(meta.n_samples)} samples`)]));
  document.body.classList.toggle('synthetic', meta.source !== 'uci');

  // auto-rotate: a visible switch, off when the system asks for reduced motion, paused while the pointer is over the view
  const rotateBtn = $('#rotate');
  function setRotate(on) {
    engine.camera.autoRotate = on;
    rotateBtn.setAttribute('aria-pressed', String(on));
  }
  setRotate(!reduceMotion.matches);
  rotateBtn.addEventListener('click', () => setRotate(!engine.camera.autoRotate));
  reduceMotion.addEventListener('change', () => { if (reduceMotion.matches) setRotate(false); });

  const scenes = { landscape: new LandscapeScene(app), rff: new RffScene(app), drift: new DriftScene(app) };
  let current = null, currentName = null, switching = false;

  function layout() {
    const bare = document.body.classList.contains('bare');
    const L = $('#left').getBoundingClientRect(), R = $('#right').getBoundingClientRect();
    const top = $('#topbar').getBoundingClientRect().bottom;
    const B = currentName === 'drift' && !bare ? window.innerHeight - $('#bottom').getBoundingClientRect().top : 0;
    engine.shiftGoal.x = bare ? 0 : (L.right - (window.innerWidth - R.left)) / 2;
    engine.shiftGoal.y = (top - B) / 2;
  }

  async function show(name) {
    if (!scenes[name] || name === currentName || switching) return;
    switching = true;
    canvas.classList.add('fade');
    tooltip(null);
    await sleep(current && !reduceMotion.matches ? 130 : 0);
    current?.exit?.();
    app.caption(null);
    current = scenes[name];
    currentName = name;
    document.body.dataset.scene = name;
    for (const t of document.querySelectorAll('.tab')) t.setAttribute('aria-current', String(t.dataset.scene === name));
    canvas.setAttribute('aria-label', `3D view: ${$(`.tab[data-scene="${name}"] .tab-name`).textContent}`);
    history.replaceState(null, '', `#${name}`);
    engine.camera.setView(current.view, true);
    engine.camera.idle = 0;
    const entering = current.enter();
    requestAnimationFrame(() => { layout(); canvas.classList.remove('fade'); });
    switching = false;
    await entering;
    layout();
  }

  for (const t of document.querySelectorAll('.tab')) t.addEventListener('click', () => show(t.dataset.scene));
  window.addEventListener('resize', layout);

  engine.camera.attach(canvas, {
    onHover: (x, y) => current?.hover?.(x, y),
    onLeave: () => tooltip(null),
  });

  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t.tagName === 'INPUT' && e.code.startsWith('Arrow')) return;
    // a control reached with the keyboard keeps its own Space and Enter
    if ((e.code === 'Space' || e.code === 'Enter') && t !== document.body && t.matches?.(':focus-visible')) return;
    if (e.code === 'Space') { e.preventDefault(); t.blur?.(); }
    if (current?.key?.(e)) { e.preventDefault(); return; }
    const k = e.key.toLowerCase();
    if (k === '1') show('landscape');
    else if (k === '2') show('rff');
    else if (k === '3') show('drift');
    else if (k === 'r') setRotate(!engine.camera.autoRotate);
    else if (k === 'h') { const bare = document.body.classList.toggle('bare'); $('#left').inert = bare; $('#right').inert = bare; setTimeout(layout, 0); setTimeout(layout, 350); }
    else if (k === 'f') {
      const d = document, el = d.documentElement;
      if (d.fullscreenElement || d.webkitFullscreenElement) (d.exitFullscreen || d.webkitExitFullscreen).call(d);
      else (el.requestFullscreen || el.webkitRequestFullscreen).call(el);
    } else if (k === 'c') engine.camera.reset();
  });

  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    engine.begin(dt);
    if (current) { current.update(dt); current.draw(); }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // console hook for debugging: kgid.step(1/60, 120) advances 2 s even in a background tab
  window.kgid = {
    app, scenes, show,
    step(dt = 1 / 60, n = 1) { for (let i = 0; i < n; i++) { engine.begin(dt); if (current) { current.update(dt); current.draw(); } } },
  };

  const start = location.hash.slice(1);
  await show(scenes[start] ? start : 'landscape');
}

boot();
