// A small WebGL2 engine for the demo: orbit camera, glowing point sprites, lines, lit meshes
// with iso-lines, a grid/water plane and a background. No dependencies.

// ---------------------------------------------------------------- math (column-major 4x4)
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

function lookAt(e, c, up) {
  let z0 = e[0] - c[0], z1 = e[1] - c[1], z2 = e[2] - c[2];
  let l = Math.hypot(z0, z1, z2); z0 /= l; z1 /= l; z2 /= l;
  let x0 = up[1] * z2 - up[2] * z1, x1 = up[2] * z0 - up[0] * z2, x2 = up[0] * z1 - up[1] * z0;
  l = Math.hypot(x0, x1, x2); x0 /= l; x1 /= l; x2 /= l;
  const y0 = z1 * x2 - z2 * x1, y1 = z2 * x0 - z0 * x2, y2 = z0 * x1 - z1 * x0;
  return new Float32Array([
    x0, y0, z0, 0, x1, y1, z1, 0, x2, y2, z2, 0,
    -(x0 * e[0] + x1 * e[1] + x2 * e[2]), -(y0 * e[0] + y1 * e[1] + y2 * e[2]), -(z0 * e[0] + z1 * e[1] + z2 * e[2]), 1,
  ]);
}

function multiply(a, b) {
  const o = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
    o[i * 4 + j] = s;
  }
  return o;
}

const lerp = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- shaders
const BG_VS = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const BG_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 o;
uniform vec2 uRes; uniform vec3 uTop; uniform vec3 uBottom;
void main() {
  vec3 c = mix(uBottom, uTop, smoothstep(0.0, 1.0, vUv.y));
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  c *= 1.0 - 0.45 * smoothstep(0.55, 1.3, length((vUv - 0.5) * asp * 1.15));
  float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  o = vec4(c + (n - 0.5) / 255.0, 1.0);
}`;

const POINT_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in float aSize;
layout(location = 3) in float aBatch;
layout(location = 4) in float aClass;
uniform mat4 uViewProj;
uniform vec3 uEye;
uniform float uPx, uSizeMul, uAlphaMul, uMaxSize;
uniform float uBatchA[16];
uniform float uClassA[8];
out vec4 vColor;
void main() {
  float m = uBatchA[int(aBatch + 0.5)] * uClassA[int(aClass + 0.5)] * uAlphaMul * aColor.a;
  if (m < 0.003) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec4(0.0); return; }
  gl_Position = uViewProj * vec4(aPos, 1.0);
  float dist = max(distance(aPos, uEye), 0.05);
  gl_PointSize = clamp(aSize * uSizeMul * uPx / dist, 1.0, uMaxSize);
  vColor = vec4(aColor.rgb, m);
}`;

const POINT_FS = `#version 300 es
precision highp float;
in vec4 vColor; out vec4 o;
uniform int uShape; uniform float uCore;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);
  if (uShape == 0) {                       // glow: hot core + soft halo (use additive blending)
    float core = exp(-r2 * 16.0);
    float halo = exp(-r2 * 4.0) * 0.5;
    o = vec4(vColor.rgb * (halo + core) + vec3(core * uCore), vColor.a * (1.0 - smoothstep(0.85, 1.0, r)));
  } else if (uShape == 1) {                // ring
    float ring = 1.0 - smoothstep(0.0, 0.17, abs(r - 0.7));
    o = vec4(vColor.rgb, vColor.a * ring);
  } else {                                 // shaded disc with a soft edge
    float edge = 1.0 - smoothstep(0.72, 1.0, r);
    vec2 hl = d + vec2(0.35, 0.35);
    float shade = 0.82 - 0.25 * r2 + 0.35 * exp(-dot(hl, hl) * 7.0);
    o = vec4(vColor.rgb * shade, vColor.a * edge);
  }
}`;

const LINE_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uViewProj; uniform float uAlphaMul;
out vec4 vColor;
void main() { gl_Position = uViewProj * vec4(aPos, 1.0); vColor = vec4(aColor.rgb, aColor.a * uAlphaMul); }`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vColor; out vec4 o;
void main() { o = vColor; }`;

const MESH_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in float aValue;
uniform mat4 uViewProj;
out vec3 vPos; out vec3 vN; out vec4 vColor; out float vValue;
void main() {
  vPos = aPos; vN = aNormal; vColor = aColor; vValue = aValue;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const MESH_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vN; in vec4 vColor; in float vValue;
out vec4 o;
uniform vec3 uEye, uLight, uZeroColor, uMarginColor, uFogColor;
uniform float uOpacity, uContours, uMinorStep;
uniform vec2 uFog;
float isoLine(float v, float level, float w) {
  float d = abs(v - level) / max(fwidth(v), 1e-4);
  return 1.0 - smoothstep(w, w + 1.2, d);
}
void main() {
  vec3 n = normalize(vN);
  vec3 V = normalize(uEye - vPos);
  if (dot(n, V) < 0.0) n = -n;
  vec3 L = normalize(uLight);
  float diff = max(dot(n, L), 0.0);
  float spec = pow(max(dot(n, normalize(L + V)), 0.0), 48.0);
  float rim = pow(1.0 - max(dot(n, V), 0.0), 2.5);
  vec3 base = vColor.rgb;
  vec3 c = base * (0.32 + 0.78 * diff) + vec3(spec * 0.22) + base * rim * 0.5;
  if (uContours > 0.5) {
    float v = vValue / uMinorStep;
    float dm = abs(fract(v - 0.5) - 0.5) / max(fwidth(v), 1e-4);
    c = mix(c, c * 1.45 + 0.04, (1.0 - smoothstep(0.4, 1.4, dm)) * 0.3);
    float margin = max(isoLine(vValue, 1.0, 0.6), isoLine(vValue, -1.0, 0.6));
    c = mix(c, uMarginColor, margin * 0.9);
    c = mix(c, uZeroColor, isoLine(vValue, 0.0, 1.2));
  }
  float fog = smoothstep(uFog.x, uFog.y, distance(uEye, vPos));
  o = vec4(mix(c, uFogColor, fog * 0.75), vColor.a * uOpacity);
}`;

const PLANE_VS = `#version 300 es
layout(location = 0) in vec2 aCorner;
uniform mat4 uViewProj; uniform vec3 uCenter; uniform vec2 uHalf;
out vec3 vW;
void main() {
  vW = uCenter + vec3(aCorner.x * uHalf.x, 0.0, aCorner.y * uHalf.y);
  gl_Position = uViewProj * vec4(vW, 1.0);
}`;

const PLANE_FS = `#version 300 es
precision highp float;
in vec3 vW; out vec4 o;
uniform vec3 uCenter, uEye;
uniform vec2 uHalf;
uniform float uCell, uFade, uRound, uShimmer;
uniform vec4 uLine, uFill;
float gridLine(vec2 p, float cell) {
  vec2 q = p / cell;
  vec2 g = abs(fract(q - 0.5) - 0.5) / max(fwidth(q), vec2(1e-4));
  return 1.0 - min(min(g.x, g.y), 1.0);
}
void main() {
  vec2 rel = (vW.xz - uCenter.xz) / uHalf;
  float dist = mix(max(abs(rel.x), abs(rel.y)), length(rel), uRound);
  float edge = 1.0 - smoothstep(uFade, 1.0, dist);
  float line = max(gridLine(vW.xz, uCell) * 0.45, gridLine(vW.xz, uCell * 5.0));
  vec3 V = normalize(uEye - vW);
  float fres = pow(1.0 - abs(V.y), 3.0);
  vec3 fill = uFill.rgb;
  if (uShimmer > 0.0) fill += uShimmer * 0.05 * sin(vW.x * 3.1) * sin(vW.z * 2.7);
  float fa = uFill.a * (0.65 + 0.9 * fres);
  float la = line * uLine.a;
  vec3 c = mix(fill, uLine.rgb, la / max(la + fa, 1e-4));
  o = vec4(c, clamp(fa + la, 0.0, 1.0) * edge);
}`;

// ---------------------------------------------------------------- GL helpers
function compile(gl, vs, fs) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const u = {};
  const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i++) {
    const name = gl.getActiveUniform(prog, i).name.replace(/\[0\]$/, '');
    u[name] = gl.getUniformLocation(prog, name);
  }
  return { prog, u };
}

class Geometry {
  constructor(gl, layout) {          // layout: {name: [location, size]}
    this.gl = gl;
    this.vao = gl.createVertexArray();
    this.layout = layout;
    this.buffers = {};
    this.sizes = {};
    this.count = 0;
  }
  attr(name, data, usage) {
    const gl = this.gl, [loc, size] = this.layout[name];
    gl.bindVertexArray(this.vao);
    let buf = this.buffers[name];
    if (!buf) {
      buf = this.buffers[name] = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    } else gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    if (this.sizes[name] === data.byteLength) gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    else { gl.bufferData(gl.ARRAY_BUFFER, data, usage || gl.DYNAMIC_DRAW); this.sizes[name] = data.byteLength; }
    gl.bindVertexArray(null);
    return this;
  }
}

export class Points extends Geometry {
  constructor(gl) { super(gl, { pos: [0, 3], color: [1, 4], size: [2, 1], batch: [3, 1], cls: [4, 1] }); }
  // pos: 3N, color: 4N (rgba 0..1), size: N (world units), batch/cls: N (indices into the alpha tables)
  set({ pos, color, size, batch, cls }) {
    const n = pos.length / 3;
    this.attr('pos', pos);
    this.attr('color', color);
    this.attr('size', size);
    this.attr('batch', batch || new Float32Array(n));
    this.attr('cls', cls || new Float32Array(n));
    this.count = n;
    return this;
  }
}

export class Lines extends Geometry {
  constructor(gl) { super(gl, { pos: [0, 3], color: [1, 4] }); }
  set({ pos, color }) { this.attr('pos', pos); this.attr('color', color); this.count = pos.length / 3; return this; }
}

export class Mesh extends Geometry {
  constructor(gl) { super(gl, { pos: [0, 3], normal: [1, 3], color: [2, 4], value: [3, 1] }); this.indexCount = 0; }
  index(idx) {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    this.ibo = this.ibo || gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.indexCount = idx.length;
    return this;
  }
}

/** Triangle indices for an n x m grid of vertices (row-major, row = j). */
export function gridIndex(n, m = n) {
  const idx = new Uint32Array((n - 1) * (m - 1) * 6);
  let k = 0;
  for (let j = 0; j < m - 1; j++) for (let i = 0; i < n - 1; i++) {
    const a = j * n + i, b = a + 1, c = a + n, d = c + 1;
    idx[k++] = a; idx[k++] = c; idx[k++] = b;
    idx[k++] = b; idx[k++] = c; idx[k++] = d;
  }
  return idx;
}

/** Normals of a height-field grid (positions 3*n*m, row-major), by central differences. */
export function gridNormals(pos, n, m, out) {
  const at = (i, j) => (Math.min(m - 1, Math.max(0, j)) * n + Math.min(n - 1, Math.max(0, i))) * 3;
  for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) {
    const l = at(i - 1, j), r = at(i + 1, j), d = at(i, j - 1), u = at(i, j + 1);
    // tangents along i and j, normal = cross(Tj, Ti) oriented +y
    const tix = pos[r] - pos[l], tiy = pos[r + 1] - pos[l + 1], tiz = pos[r + 2] - pos[l + 2];
    const tjx = pos[u] - pos[d], tjy = pos[u + 1] - pos[d + 1], tjz = pos[u + 2] - pos[d + 2];
    let nx = tjy * tiz - tjz * tiy, ny = tjz * tix - tjx * tiz, nz = tjx * tiy - tjy * tix;
    if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; }
    const len = Math.hypot(nx, ny, nz) || 1;
    const k = (j * n + i) * 3;
    out[k] = nx / len; out[k + 1] = ny / len; out[k + 2] = nz / len;
  }
  return out;
}

// ---------------------------------------------------------------- camera
export class OrbitCamera {
  constructor() {
    this.fov = 40 * Math.PI / 180;
    this.cur = { target: [0, 0, 0], dist: 10, az: 0.7, el: 0.5 };
    this.goal = { target: [0, 0, 0], dist: 10, az: 0.7, el: 0.5 };
    this.home = null;
    this.autoRotate = false;
    this.idle = 0;
    this.limits = { minDist: 2, maxDist: 40, minEl: -0.15, maxEl: 1.45 };
  }
  setView(v, instant = false) {
    this.home = JSON.parse(JSON.stringify(v));
    this.goal = { target: [...v.target], dist: v.dist, az: v.az, el: v.el };
    // take the short way round when re-targeting the azimuth
    const twoPi = Math.PI * 2;
    this.cur.az = this.goal.az + ((((this.cur.az - this.goal.az) % twoPi) + 3 * Math.PI) % twoPi - Math.PI);
    if (instant) this.cur = { target: [...v.target], dist: v.dist, az: v.az, el: v.el };
    if (v.limits) Object.assign(this.limits, v.limits);
  }
  reset() { if (this.home) this.setView(this.home); }
  touch() { this.idle = 0; }
  rotate(dx, dy) {
    this.goal.az -= dx * 0.0062;
    this.goal.el = Math.min(this.limits.maxEl, Math.max(this.limits.minEl, this.goal.el + dy * 0.0055));
    this.touch();
  }
  pan(dx, dy) {
    const s = this.goal.dist * 0.0013, ca = Math.cos(this.cur.az), sa = Math.sin(this.cur.az);
    const t = this.goal.target;
    t[0] -= dx * s * ca; t[2] += dx * s * sa; t[1] += dy * s;
    this.touch();
  }
  zoom(factor) {
    this.goal.dist = Math.min(this.limits.maxDist, Math.max(this.limits.minDist, this.goal.dist * factor));
    this.touch();
  }
  update(dt) {
    this.idle += dt;
    if (this.autoRotate && this.idle > 5) this.goal.az += dt * 0.07 * Math.min(1, (this.idle - 5) / 2);
    const k = 1 - Math.exp(-dt * 7);
    const c = this.cur, g = this.goal;
    c.az = lerp(c.az, g.az, k); c.el = lerp(c.el, g.el, k); c.dist = lerp(c.dist, g.dist, k);
    for (let i = 0; i < 3; i++) c.target[i] = lerp(c.target[i], g.target[i], k);
  }
  eye() {
    const c = this.cur, ce = Math.cos(c.el);
    return [c.target[0] + c.dist * ce * Math.sin(c.az), c.target[1] + c.dist * Math.sin(c.el),
      c.target[2] + c.dist * ce * Math.cos(c.az)];
  }
  attach(el, { onHover, onLeave, onClick } = {}) {
    let drag = null;
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
      el.setPointerCapture(e.pointerId);
      this.touch();
    });
    el.addEventListener('pointermove', (e) => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) this.pan(dx, dy); else this.rotate(dx, dy);
        onLeave && onLeave();
      } else {
        this.touch();
        onHover && onHover(e.clientX, e.clientY);
      }
    });
    const end = (e) => {
      if (drag && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 4 && onClick) onClick(e.clientX, e.clientY);
      drag = null;
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', () => { drag = null; });
    el.addEventListener('pointerleave', () => { if (!drag && onLeave) onLeave(); });
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : 1;
      this.zoom(Math.exp(e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.0012)));
    }, { passive: false });
    let g0 = 1;                                         // Safari trackpad pinch
    el.addEventListener('gesturestart', (e) => { e.preventDefault(); g0 = 1; });
    el.addEventListener('gesturechange', (e) => { e.preventDefault(); this.zoom(g0 / e.scale); g0 = e.scale; });
    el.addEventListener('dblclick', () => this.reset());
  }
}

// ---------------------------------------------------------------- engine
const ONES16 = new Float32Array(16).fill(1), ONES8 = new Float32Array(8).fill(1);
const SHAPES = { glow: 0, ring: 1, disc: 2 };

export class Engine {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    this.canvas = canvas;
    this.camera = new OrbitCamera();
    this.p = {
      bg: compile(gl, BG_VS, BG_FS), points: compile(gl, POINT_VS, POINT_FS), lines: compile(gl, LINE_VS, LINE_FS),
      mesh: compile(gl, MESH_VS, MESH_FS), plane: compile(gl, PLANE_VS, PLANE_FS),
    };
    this.emptyVao = gl.createVertexArray();
    this.planeVao = gl.createVertexArray();
    gl.bindVertexArray(this.planeVao);
    const pb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.maxPoint = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
    this.shift = { x: 0, y: 0 };          // lens shift (px) so the scene centres between the panels
    this.shiftGoal = { x: 0, y: 0 };
    this.bg = { top: [0.031, 0.024, 0.016], bottom: [0.006, 0.004, 0.002] };   // app.js sets these from the paper tokens
    this.fogColor = [0.012, 0.008, 0.004];
  }

  points() { return new Points(this.gl); }
  lines() { return new Lines(this.gl); }
  mesh() { return new Mesh(this.gl); }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(this.canvas.clientWidth * dpr), h = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.dpr = dpr;
    this.cssW = this.canvas.clientWidth;
    this.cssH = this.canvas.clientHeight;
  }

  /** Start a frame: update camera, matrices, clear and draw the background. */
  begin(dt) {
    const gl = this.gl;
    this.resize();
    this.camera.update(dt);
    const k = 1 - Math.exp(-dt * 6);
    this.shift.x = lerp(this.shift.x, this.shiftGoal.x, k);
    this.shift.y = lerp(this.shift.y, this.shiftGoal.y, k);
    const aspect = this.cssW / Math.max(1, this.cssH);
    const proj = perspective(this.camera.fov, aspect, 0.05, 200);
    const sx = (2 * this.shift.x) / this.cssW, sy = (-2 * this.shift.y) / this.cssH;
    for (let c = 0; c < 4; c++) { proj[c * 4] += sx * proj[c * 4 + 3]; proj[c * 4 + 1] += sy * proj[c * 4 + 3]; }
    this.eye = this.camera.eye();
    this.view = lookAt(this.eye, this.camera.cur.target, [0, 1, 0]);
    this.viewProj = multiply(proj, this.view);
    this.pxPerUnit = (this.canvas.height / 2) / Math.tan(this.camera.fov / 2);

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    const { prog, u } = this.p.bg;
    gl.useProgram(prog);
    gl.uniform2f(u.uRes, this.canvas.width, this.canvas.height);
    gl.uniform3fv(u.uTop, this.bg.top);
    gl.uniform3fv(u.uBottom, this.bg.bottom);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
  }

  _blend(mode) {
    const gl = this.gl;
    if (mode === 'none') { gl.disable(gl.BLEND); return; }
    gl.enable(gl.BLEND);
    if (mode === 'add') gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    else gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  drawPoints(pts, o = {}) {
    if (!pts || !pts.count) return;
    const gl = this.gl, { prog, u } = this.p.points;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(u.uViewProj, false, this.viewProj);
    gl.uniform3fv(u.uEye, this.eye);
    gl.uniform1f(u.uPx, this.pxPerUnit);
    gl.uniform1f(u.uSizeMul, o.sizeMul ?? 1);
    gl.uniform1f(u.uAlphaMul, o.alphaMul ?? 1);
    gl.uniform1f(u.uMaxSize, Math.min(this.maxPoint, o.maxSize ?? 160));
    gl.uniform1fv(u.uBatchA, o.batchA || ONES16);
    gl.uniform1fv(u.uClassA, o.classA || ONES8);
    gl.uniform1i(u.uShape, SHAPES[o.shape || 'glow']);
    gl.uniform1f(u.uCore, o.core ?? 0.55);
    this._blend(o.blend || (o.shape === 'disc' ? 'alpha' : 'add'));
    gl.depthMask(!!o.depthWrite);
    gl.bindVertexArray(pts.vao);
    gl.drawArrays(gl.POINTS, 0, pts.count);
    gl.depthMask(true);
  }

  drawLines(lines, o = {}) {
    if (!lines || !lines.count) return;
    const gl = this.gl, { prog, u } = this.p.lines;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(u.uViewProj, false, this.viewProj);
    gl.uniform1f(u.uAlphaMul, o.alphaMul ?? 1);
    this._blend(o.blend || 'alpha');
    gl.depthMask(false);
    gl.bindVertexArray(lines.vao);
    gl.drawArrays(gl.LINES, 0, lines.count);
    gl.depthMask(true);
  }

  drawMesh(mesh, o = {}) {
    if (!mesh || !mesh.indexCount) return;
    const gl = this.gl, { prog, u } = this.p.mesh;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(u.uViewProj, false, this.viewProj);
    gl.uniform3fv(u.uEye, this.eye);
    gl.uniform3fv(u.uLight, o.light || [0.45, 0.85, 0.35]);
    gl.uniform1f(u.uOpacity, o.opacity ?? 1);
    gl.uniform1f(u.uContours, o.contours ? 1 : 0);
    gl.uniform1f(u.uMinorStep, o.minorStep || 0.5);
    gl.uniform3fv(u.uZeroColor, o.zeroColor || [1, 1, 1]);
    gl.uniform3fv(u.uMarginColor, o.marginColor || [0.8, 0.8, 0.9]);
    gl.uniform3fv(u.uFogColor, this.fogColor);
    gl.uniform2fv(u.uFog, o.fog || [14, 40]);
    const opaque = (o.opacity ?? 1) >= 1;
    this._blend(opaque ? 'none' : 'alpha');
    gl.depthMask(o.depthWrite ?? true);
    if (o.polygonOffset) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 2); }
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);
  }

  /** A rectangle in the plane y = center[1]: grid lines and/or a translucent fill. */
  drawPlane(o) {
    const gl = this.gl, { prog, u } = this.p.plane;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(u.uViewProj, false, this.viewProj);
    gl.uniform3fv(u.uCenter, o.center || [0, 0, 0]);
    gl.uniform2fv(u.uHalf, o.half || [20, 20]);
    gl.uniform3fv(u.uEye, this.eye);
    gl.uniform1f(u.uCell, o.cell || 1);
    gl.uniform1f(u.uFade, o.fade ?? 0.4);
    gl.uniform1f(u.uRound, o.round ?? 1);
    gl.uniform1f(u.uShimmer, o.shimmer || 0);
    gl.uniform4fv(u.uLine, o.line || [0.5, 0.55, 0.7, 0.2]);
    gl.uniform4fv(u.uFill, o.fill || [0, 0, 0, 0]);
    this._blend('alpha');
    gl.depthMask(false);
    if (o.polygonOffset) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-1, -2); }
    gl.bindVertexArray(this.planeVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);
  }

  /** World -> CSS pixel coordinates; null when behind the camera. */
  project(x, y, z) {
    const m = this.viewProj;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0.01) return null;
    const cx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
    const cy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
    return { x: (cx * 0.5 + 0.5) * this.cssW, y: (0.5 - cy * 0.5) * this.cssH, w };
  }

  /** Index of the projected point nearest to (mx, my) within `radius` px, or -1. */
  pick(pos, mx, my, { radius = 12, filter } = {}) {
    let best = -1, bestD = radius * radius;
    const n = pos.length / 3;
    for (let i = 0; i < n; i++) {
      if (filter && !filter(i)) continue;
      const p = this.project(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
      if (!p) continue;
      const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }
}
