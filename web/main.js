// main.js — Three.js knot viewer + pull-the-ends demo for jaher/knots.
//
// Loads web/cases.json (diagrams + invariants precomputed from the repo's own
// solvers), renders the string as a 3D tube on a table, and pulls the two free
// ends apart with the verlet rope in rope.js. The pull is a real simulation:
// an unknot straightens, a knot tightens and jams.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { gridToPath, resample, trace } from './grid.js?v=20261213-02';
import { Rope } from './rope.js?v=20261213-02';

const R = 0.12;                 // rope radius (grid units), same as the Node tests
const DT = 1 / 240;             // physics substep
const SUBSTEP_BUDGET_MS = 16;   // max physics wall-time per frame
const SUBSTEP_CAP = 12;         // max substeps per frame

const canvas = document.getElementById('scene');
const statusEl = document.getElementById('status');
const readoutEl = document.getElementById('pull-readout');
const pullBtn = document.getElementById('pull-btn');
const resetBtn = document.getElementById('reset-btn');

let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
} catch (e) {
  // e.g. WebGL unavailable/blocked on some mobile browsers: say so in the
  // status box instead of leaving a blank canvas with "Loading…" forever.
  statusEl.textContent = 'WebGL could not start on this device/browser (' + e.message +
    '). The text and invariants still work; try another browser for the 3D rope.';
  throw e;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
canvas.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  statusEl.textContent = 'The 3D view lost its WebGL context (common when folding/unfolding or switching apps) — reload the page to restore it.';
});
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe8e2d6);
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xfff6e6, 0x8a7a5f, 0.95));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(20, 30, 12);
scene.add(sun);

// table
const table = new THREE.Mesh(
  new THREE.PlaneGeometry(1, 1),
  new THREE.MeshStandardMaterial({ color: 0xd8cdb8, roughness: 0.95 }));
table.rotation.x = -Math.PI / 2;
scene.add(table);
const gridHelper = new THREE.GridHelper(1, 10, 0xb9ac93, 0xc9bda2);
gridHelper.position.y = 0.001;
scene.add(gridHelper);

const ropeMat = new THREE.MeshStandardMaterial({ color: 0xc0392b, roughness: 0.55, metalness: 0.05 });
let tube = null;
const endMatA = new THREE.MeshStandardMaterial({ color: 0xc0392b, roughness: 0.4 });
const endMatB = new THREE.MeshStandardMaterial({ color: 0x2471a3, roughness: 0.4 });
const endA = new THREE.Mesh(new THREE.SphereGeometry(R * 1.9, 20, 14), endMatA);
const endB = new THREE.Mesh(new THREE.SphereGeometry(R * 1.9, 20, 14), endMatB);
scene.add(endA, endB);

let cases = [];
let current = null;      // current case object (or custom {name, grid, ...})
let rope = null;
let pulling = false;
let pullDone = false;
let lastEndDist = 0, stillFrames = 0, pullFrames = 0;

function setStatus(t) { statusEl.dataset.ready = '1'; statusEl.textContent = t; }

function fitCamera(points) {
  let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
  for (const p of points) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z);
  }
  const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
  const span = Math.max(maxX - minX, maxZ - minZ, 6);
  table.scale.set(span * 1.7, span * 1.7, 1);
  table.position.set(cx, 0, cz);
  gridHelper.scale.set(span * 1.7, 1, span * 1.7);
  gridHelper.position.set(cx, 0.001, cz);
  controls.target.set(cx, 0, cz);
  // Narrow (fold-phone) canvases crop the rope horizontally at the desktop
  // framing; pull the camera back as aspect drops below ~1.25.
  const fit = Math.max(1, 1.25 / Math.max(camera.aspect || 1, 0.5));
  camera.position.set(cx + span * 0.55 * fit, span * 0.85 * fit, cz + span * 0.75 * fit);
  camera.lookAt(cx, 0, cz);
  controls.update();
}

function buildRope(grid) {
  const g = gridToPath(grid, R);
  if (!g.ok) return { ok: false, error: g.error };
  const rs = resample(g.points, 0.35);
  rope = new Rope(rs.points, R);
  rope.setPull(false);
  pulling = false; pullDone = false; stillFrames = 0; pullFrames = 0;
  lastEndDist = rope.endDistance();
  pullBtn.disabled = false;
  pullBtn.textContent = 'Pull the ends';
  fitCamera(g.points);
  return { ok: true, crossings: g.crossings, rows: g.rows, cols: g.cols };
}

function tubePoints() {
  // downsample the rope particles to ~120 points for the tube curve
  const n = rope.n;
  const step = Math.max(1, Math.floor(n / 120));
  const pts = [];
  for (let i = 0; i < n; i += step) pts.push(new THREE.Vector3(rope.px[i], rope.py[i], rope.pz[i]));
  pts.push(new THREE.Vector3(rope.px[n - 1], rope.py[n - 1], rope.pz[n - 1]));
  return pts;
}

function rebuildTube() {
  const pts = tubePoints();
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const segs = Math.min(420, pts.length * 3);
  const geo = new THREE.TubeGeometry(curve, segs, R, 8, false);
  if (tube) { tube.geometry.dispose(); tube.geometry = geo; }
  else { tube = new THREE.Mesh(geo, ropeMat); scene.add(tube); }
  endA.position.set(rope.px[0], rope.py[0], rope.pz[0]);
  endB.position.set(rope.px[rope.n - 1], rope.py[rope.n - 1], rope.pz[rope.n - 1]);
}

function updateReadout() {
  const d = rope.endDistance();
  const pct = Math.round(100 * d / rope.length);
  if (!pulling && !pullDone) {
    readoutEl.textContent = `ends ${d.toFixed(1)} apart, rope length ${rope.length.toFixed(1)} — press Pull the ends.`;
  } else if (pulling) {
    readoutEl.textContent = `pulling… ends ${d.toFixed(1)} apart (${pct}% of the rope's length).`;
  } else {
    readoutEl.textContent = pct >= 95
      ? `the ends reached ${pct}% — the string straightened out.`
      : `the ends stopped at ${pct}% — the knot held, with the rest of the rope caught in it.`;
  }
}

function stepPhysics() {
  const t0 = performance.now();
  let n = 0;
  while (n < SUBSTEP_CAP && performance.now() - t0 < SUBSTEP_BUDGET_MS) {
    rope.substep(DT);
    n++;
  }
  if (pulling) {
    pullFrames++;
    const d = rope.endDistance();
    if (d - lastEndDist < 0.02) stillFrames++; else stillFrames = 0;
    lastEndDist = d;
    // done when the ends stop advancing, or after ~20 s of pulling
    if ((stillFrames > 90 && pullFrames > 120) || pullFrames > 20 * 60) {
      pulling = false; pullDone = true;
      rope.setPull(false);
      pullBtn.textContent = 'Pull the ends';
      setStatus(pullDone ? 'Pull finished — see the readout below.' : '');
    }
  }
}

// ---- invariants panel -------------------------------------------------
function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); }

function matrixHtml(mat, label) {
  const n = mat.length;
  if (n === 0) return '<p class="note">No crossings, so no matrix — the Alexander polynomial is 1.</p>';
  const show = Math.min(n, 5);
  let h = `<p>${label} (${n}×${n}):</p><table class="matrix">`;
  for (let i = 0; i < show; i++) {
    h += '<tr>';
    for (let j = 0; j < show; j++) h += `<td>${esc(mat[i][j]) || '0'}</td>`;
    if (n > show) h += '<td>…</td>';
    h += '</tr>';
  }
  if (n > show) h += `<tr><td colspan="${show + 1}" style="text-align:left">… (${n}×${n} matrix — the full matrix is in <code>web/cases.json</code>)</td></tr>`;
  return h + '</table>';
}

function renderInvariants(c) {
  const el = document.getElementById('invariants');
  const inv = c.invariants;
  if (!inv) {
    // custom grid: only what the tracer gives us
    const t = trace(c.grid);
    const w = t.ok ? t.crossings.reduce((a, x) => a + x[3], 0) : 0;
    el.innerHTML = `<p>This is a custom grid, so the polynomials were <b>not</b> precomputed for it. ` +
      `What the tracer sees: <b>${t.ok ? t.crossings.length : '?'}</b> crossings, writhe <b>${w}</b>. ` +
      `The verdict is whatever the pull does — try it.</p>` +
      `<p class="why">For a bundled case the panel shows the Alexander, Jones and quandle ` +
      `invariants precomputed from the repo's own solvers. A live Alexander computation for ` +
      `custom grids is not built into this page.</p>`;
    return;
  }
  const n = inv.ncross;
  const rels = inv.wirtinger.map((r, i) => `crossing ${i}: ${esc(r)}`).join('\n');
  const alexNote = inv.delta === '1'
    ? `Δ(t) = 1 — the same as the unknot's. That does <b>not</b> prove the string is unknotted: ` +
      `Δ(t) = 1 is exactly why the Alexander solver calls the pretzel (case 37) straightened when it is knotted.`
    : `Δ(t) ≠ 1, so this is <b>provably knotted</b> — a non-monomial Alexander polynomial cannot come from the unknot.`;
  const jonesNote = inv.jones_pretty === '1'
    ? `V(t) = 1, the unknot's value — the Jones polynomial does not detect a knot here.`
    : `V(t) ≠ 1, so this is <b>provably knotted</b>. The Jones polynomial is what catches the ` +
      `pretzel: its Alexander polynomial is 1, but its Jones polynomial is not.`;
  const quandleNote = (inv.quandle_R3 > 3 || inv.quandle_R5 > 5)
    ? `More colourings than the trivial ones — the determinant is divisible by ${inv.quandle_R3 > 3 ? '3' : '5'}, ` +
      `which is another proof of knottedness.`
    : `Only the trivial colourings (one colour everywhere) — the small dihedral quandles R₃ and R₅ ` +
      `do not detect this knot. The pretzel fools them too: its determinant is 1.`;
  const dynNote = inv.dynnikov_finalN <= 2
    ? `The Dynnikov solver reduced the diagram all the way to N = 2 — the trivial grid diagram — ` +
      `so the string is the unknot.`
    : `The Dynnikov solver got stuck at N = ${inv.dynnikov_finalN}: no exchange move or ` +
      `destabilisation reduces it further, so the string stays knotted.`;
  el.innerHTML = `
    <p><b>${n}</b> crossing${n === 1 ? '' : 's'} · writhe <b>${inv.writhe}</b> ·
    Δ(t) = <span class="poly">${esc(inv.delta_pretty)}</span></p>
    <h3>Alexander polynomial Δ(t) — the first solver</h3>
    <p>Steps, as in <code>uva11767-alexander.cc</code> and <code>tests/generator/core.py</code>:</p>
    <details><summary>1 · Wirtinger presentation — ${n} generators, ${n} relations</summary>
      <pre>${rels || 'no crossings — no relations'}</pre>
      <p class="why">One generator per arc of the string; at each crossing the outgoing arc is the
      over-arc conjugating the incoming arc (x<sub>out</sub> = x<sub>over</sub><sup>±1</sup> x<sub>in</sub> x<sub>over</sub><sup>∓1</sup>).
      The two free ends are joined outside the diagram, so the first and last arcs are one arc.</p></details>
    <details><summary>2 · Fox derivatives — the Alexander matrix</summary>
      ${matrixHtml(inv.reduced_matrix, 'Reduced Alexander matrix (last row and column deleted)')}
      <p class="why">Differentiate each relation with respect to each generator (Fox calculus),
      then send every generator to <i>t</i>. Each row is one crossing, each column one arc.</p></details>
    <p>3 · Determinant of that matrix, normalised symmetric with Δ(1) = 1: <span class="poly">Δ(t) = ${esc(inv.delta_pretty)}</span></p>
    <p class="why">${alexNote}</p>
    <h3>Jones polynomial V(t) — the hybrid solver's layer 4A</h3>
    <p>V(t) = <span class="poly">${esc(inv.jones_pretty)}</span></p>
    <p class="why">Computed by the Kauffman-bracket state sum (2<sup>${n}</sup> smoothings of the
    ${n} crossings), normalised by the writhe. ${jonesNote}</p>
    <h3>Quandle colourings — the hybrid solver's layer 4B</h3>
    <p>Dihedral quandle R₃: <b>${inv.quandle_R3}</b> colourings · R₅: <b>${inv.quandle_R5}</b> colourings</p>
    <p class="why">Colour each arc with an element of Z/p so that at every crossing
    out&nbsp;=&nbsp;2·over&nbsp;−&nbsp;in (mod p). The unknot has only the p trivial colourings.
    ${quandleNote}</p>
    <h3>Dynnikov grid complexity — the Dynnikov solver</h3>
    <p>Grid diagram N = <b>${inv.dynnikov_N0}</b> → <b>${inv.dynnikov_finalN}</b> after reduction</p>
    <p class="why">The diagram converts to an N×N grid diagram; exchange moves and destabilisation
    reduce N monotonically, never increasing it. ${dynNote}</p>`;
}

function showCase(c) {
  current = c;
  document.getElementById('case-name').textContent = c.name;
  const v = document.getElementById('case-verdict');
  v.textContent = c.verdict;
  v.className = 'verdict ' + c.verdict;
  document.getElementById('case-meta').textContent =
    c.invariants ? ` · ${c.invariants.ncross} crossings · case ${c.n} of the 1000-case suite` : ' · custom grid';
  document.getElementById('case-desc').textContent = c.desc;
  document.getElementById('case-pull').textContent = c.pull;
  const r = buildRope(c.grid);
  if (!r.ok) { setStatus('Could not trace this grid: ' + r.error); return; }
  renderInvariants(c);
  rebuildTube();
  updateReadout();
  setStatus(c.verdict === 'knotted'
    ? 'A knot — pull the ends and watch it jam.'
    : 'An unknot — pull the ends and watch it come undone.');
  document.querySelectorAll('#case-buttons .casebtn').forEach(b =>
    b.setAttribute('aria-pressed', String(b.dataset.n === String(c.n))));
}

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

function animate() {
  requestAnimationFrame(animate);
  // Fold/unfold and rotation can change the canvas box without a resize
  // event reaching us in time; keep the drawing buffer matched to layout.
  if (canvas.width !== Math.round(canvas.clientWidth * renderer.getPixelRatio()) ||
      canvas.height !== Math.round(canvas.clientHeight * renderer.getPixelRatio())) resize();
  if (rope) {
    // let the rope settle for a moment, then step physics every frame
    stepPhysics();
    rebuildTube();
    if (pulling || pullDone) updateReadout();
  }
  controls.update();
  renderer.render(scene, camera);
}

pullBtn.addEventListener('click', () => {
  if (!rope) return;
  pulling = true; pullDone = false; stillFrames = 0; pullFrames = 0;
  lastEndDist = rope.endDistance();
  rope.setPull(true);
  pullBtn.textContent = 'Pulling…';
  setStatus('Pulling the ends apart…');
});
resetBtn.addEventListener('click', () => { if (current) showCase(current); });

document.getElementById('load-custom').addEventListener('click', () => {
  const raw = document.getElementById('custom-grid').value.split('\n')
    .map(s => s.replace(/\s+$/, '')).filter(s => s.length > 0);
  const msg = document.getElementById('custom-msg');
  if (raw.length === 0) { msg.textContent = 'Paste a grid first.'; return; }
  const t = trace(raw);
  if (!t.ok) { msg.textContent = 'Not a valid diagram: ' + t.error; return; }
  msg.textContent = `${t.crossings.length} crossings — loaded. Pull it and see.`;
  showCase({
    n: 'custom', name: 'Your diagram', verdict: 'unknown',
    desc: 'A diagram you pasted. No precomputed invariants — the only verdict is the pull itself.',
    pull: 'Pull the ends: if it straightens out, it was the unknot; if it jams, it was a knot.',
    grid: raw, invariants: null,
  });
});

async function init() {
  const res = await fetch('./cases.json?v=20261213-02');
  cases = await res.json();
  resize();
  const btns = document.getElementById('case-buttons');
  for (const c of cases) {
    const b = document.createElement('button');
    b.className = 'casebtn';
    b.dataset.n = String(c.n);
    b.textContent = c.name;
    b.addEventListener('click', () => showCase(c));
    btns.appendChild(b);
  }
  showCase(cases[0]);
  // settle the rope before the first frame so it starts lying flat
  for (let i = 0; i < 60; i++) rope.substep(DT);
  rebuildTube();
  animate();
}
init().catch(e => setStatus('Failed to load cases.json: ' + e.message));
