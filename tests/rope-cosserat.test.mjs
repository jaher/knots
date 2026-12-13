// Headless tests for the XPBD Cosserat rope (web/rope.js).
// Run: node tests/rope-cosserat.test.mjs
import { readFileSync } from 'node:fs';
import { Rope } from '../web/rope.js';
import { gridToPath, resample } from '../web/grid.js';

const R = 0.12, DT = 1 / 240;
let failures = 0;
const check = (name, ok, detail = '') => {
    console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ' — ' + detail : ''}`);
    if (!ok) failures++;
};
const finite = (rope) => [...rope.px, ...rope.py, ...rope.pz, ...rope.theta].every(Number.isFinite);
const segLen = (rope) => {
    let L = 0;
    for (let i = 0; i < rope.n - 1; i++)
        L += Math.hypot(rope.px[i + 1] - rope.px[i], rope.py[i + 1] - rope.py[i], rope.pz[i + 1] - rope.pz[i]);
    return L;
};
// min distance between non-adjacent segments, sampled (lower bound approx)
function minSegDist(rope) {
    const S = 16, pts = [];
    for (let i = 0; i < rope.n - 1; i++) {
        const seg = [];
        for (let k = 0; k <= S; k++) {
            const t = k / S;
            seg.push([rope.px[i] + (rope.px[i + 1] - rope.px[i]) * t,
                      rope.py[i] + (rope.py[i + 1] - rope.py[i]) * t,
                      rope.pz[i] + (rope.pz[i + 1] - rope.pz[i]) * t]);
        }
        pts.push(seg);
    }
    let m = Infinity;
    for (let i = 0; i < pts.length; i++) for (let j = i + 3; j < pts.length; j++)
        for (const a of pts[i]) for (const b of pts[j])
            m = Math.min(m, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
    return m;
}
function pullCase(idx, seconds = 25) {
    const cases = JSON.parse(readFileSync(new URL('../web/cases.json', import.meta.url)));
    const g = gridToPath(cases[idx].grid, R);
    const rope = new Rope(resample(g.points, 0.35).points, R);
    rope.setPull(true);
    for (let s = 0; s < seconds / DT; s++) rope.substep(DT);
    rope.setPull(false);
    for (let s = 0; s < 2 / DT; s++) rope.substep(DT); // settle
    return rope;
}

// Trefoil tightens and jams; strand never passes through itself.
{
    const rope = pullCase(0);
    const pct = rope.endDistance() / rope.length;
    check('trefoil finite', finite(rope));
    check('trefoil knot held (ends < 95% of length)', pct < 0.95, `ends ${(100 * pct).toFixed(1)}% of length`);
    check('trefoil still knotted (deviation > diameter)', rope.maxDeviation() > 2 * R,
        `maxDeviation ${rope.maxDeviation().toFixed(3)}`);
    check('trefoil length conserved', Math.abs(segLen(rope) / rope.length - 1) < 0.02,
        `segLen/length ${(segLen(rope) / rope.length).toFixed(4)}`);
    const md = minSegDist(rope);
    check('trefoil no self-intersection (min seg dist >= 0.8 diameter)', md >= 0.8 * 2 * R,
        `minSegDist ${md.toFixed(3)} vs diameter ${(2 * R).toFixed(3)}`);
}
// Unknot (one crossing flipped) straightens.
{
    const rope = pullCase(1);
    const pct = rope.endDistance() / rope.length;
    check('unknot finite', finite(rope));
    check('unknot straightened (ends > 90% of length)', pct > 0.90, `ends ${(100 * pct).toFixed(1)}% of length`);
    check('unknot length conserved', Math.abs(segLen(rope) / rope.length - 1) < 0.02,
        `segLen/length ${(segLen(rope) / rope.length).toFixed(4)}`);
}
// Bending stiffness: a sharp kink smooths out with the default
// compliance, and (control) stays put with huge compliance. (Global
// straightening of a gentle arc is rightly negligible — this is string,
// not wire; bending mainly removes kinks / tightens bend radius limits.)
{
    const kink = () => Array.from({ length: 41 }, (_, i) =>
        ({ x: (i - 20) * 0.35, y: 2, z: Math.abs(i - 20) * 0.12 }));
    const kinkC = (r) => Math.hypot(r.px[20] - (r.px[19] + r.px[21]) / 2,
        r.py[20] - (r.py[19] + r.py[21]) / 2, r.pz[20] - (r.pz[19] + r.pz[21]) / 2);
    const stiff = new Rope(kink(), R, { gravity: 0, friction: 0 });
    const soft = new Rope(kink(), R, { gravity: 0, friction: 0, bendCompliance: 1e9 });
    const c0 = kinkC(stiff);
    for (let s = 0; s < 2 / DT; s++) { stiff.substep(DT); soft.substep(DT); }
    check('bending smooths kink', kinkC(stiff) < 0.5 * c0,
        `kink C ${c0.toFixed(3)} -> ${kinkC(stiff).toFixed(3)}`);
    check('soft control keeps kink', kinkC(soft) > 0.9 * c0,
        `kink C ${c0.toFixed(3)} -> ${kinkC(soft).toFixed(3)}`);
    check('bending finite', finite(stiff) && finite(soft));
}
// Twist: frames orthonormal, imposed twist relaxes.
{
    const pts = Array.from({ length: 31 }, (_, i) => ({ x: i * 0.35, y: R, z: 0 }));
    const rope = new Rope(pts, R, { gravity: 0 });
    rope.setTwist(4 * Math.PI);
    const spread0 = Math.max(...rope.theta) - Math.min(...rope.theta);
    for (let s = 0; s < 2 / DT; s++) rope.substep(DT);
    const spread1 = Math.max(...rope.theta) - Math.min(...rope.theta);
    check('twist relaxes', spread1 < 0.5 * spread0, `spread ${spread0.toFixed(2)} -> ${spread1.toFixed(2)} rad`);
    let ortho = true;
    for (const f of rope.frames()) {
        const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
        if (Math.abs(dot(f.t, f.d1)) > 1e-9 || Math.abs(dot(f.t, f.d2)) > 1e-9 ||
            Math.abs(dot(f.d1, f.d2)) > 1e-9 || Math.abs(dot(f.d1, f.d1) - 1) > 1e-9) ortho = false;
    }
    check('material frames orthonormal', ortho);
    check('twist finite', finite(rope));
}
console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL PASS');
process.exit(failures ? 1 : 0);
