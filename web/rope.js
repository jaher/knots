// rope.js — a verlet rope with self-collision, for the knot pull demo.
//
// The string is a chain of particles with fixed rest lengths (inextensible
// rope), lying on a table (y = radius). Two free ends are pulled apart
// along the table. Self-collision between non-adjacent parts of the rope
// is what makes the demo honest: a knotted rope cannot pass through
// itself, so the knot tightens and jams; an unknot slides apart and
// straightens. No canned morph — the outcome is whatever the simulation
// does. Pure JS, no dependencies, usable from Node for testing.
//
// Cosserat-rod upgrade (branch xpbd-cosserat-rope): on top of the verlet
// chain, each segment carries a material frame — a parallel-transport
// reference frame along the centerline plus a twist angle theta_i — and
// the rope gets bending and torsional stiffness as XPBD constraints with
// physical compliance (alpha, smaller = stiffer), so stiffness is
// timestep-independent instead of iteration-count-dependent:
//   bending:  C_i = |p_i - (p_{i-1}+p_{i+1})/2|  (zero for a straight
//             rope; proportional to curvature x segment length^2)
//   twist:    C_i = theta_{i+1} - theta_i        (torsional strain)
// Self-collision broadphase is a spatial hash over segments (was O(n^2));
// the segment/segment narrow phase and strand friction are unchanged.
// For an isotropic circular rope twist does not feed back into the
// centerline (physically correct); frames() exposes the material frames
// so a textured/asymmetric rope rendering can show twist later.

export class Rope {
    constructor(points, radius, opts = {}) {
        this.n = points.length;
        this.r = radius;
        this.px = new Float64Array(this.n);
        this.py = new Float64Array(this.n);
        this.pz = new Float64Array(this.n);
        this.ox = new Float64Array(this.n);
        this.oy = new Float64Array(this.n);
        this.oz = new Float64Array(this.n);
        for (let i = 0; i < this.n; i++) {
            this.px[i] = this.ox[i] = points[i].x;
            this.py[i] = this.oy[i] = points[i].y;
            this.pz[i] = this.oz[i] = points[i].z;
        }
        this.rest = new Float64Array(this.n - 1);
        this.length = 0;
        for (let i = 0; i < this.n - 1; i++) {
            const l = Math.hypot(this.px[i + 1] - this.px[i], this.py[i + 1] - this.py[i], this.pz[i + 1] - this.pz[i]);
            this.rest[i] = l; this.length += l;
        }
        this.gravity = opts.gravity ?? 6.0;
        this.damping = opts.damping ?? 0.995;      // velocity retained per substep
        this.friction = opts.friction ?? 0.05;     // horizontal velocity lost per substep while on the table
        this.iterations = opts.iterations ?? 10;   // distance-constraint passes per substep
        this.collideDist = 2 * radius * 0.98;
        this.pullSpeed = opts.pullSpeed ?? 3.0;     // how fast the end targets move outward (units/s)
        this.slackLimit = opts.slackLimit ?? 1.02; // an end only advances while
        // its first segment stays within this multiple of rest length — once
        // the rope is taut the end stops, so a knot is never force-undone
        // XPBD compliances (alpha): 0 = rigid, larger = softer. Defaults
        // tuned at DT=1/240, segment ~0.35, radius 0.12: the rope holds a
        // gentle curve and springs back slowly, but still tightens and
        // jams in a trefoil and straightens fully as an unknot.
        this.bendCompliance = opts.bendCompliance ?? 1e-3;
        this.twistCompliance = opts.twistCompliance ?? 1e-4;
        // Cosserat state: twist angle per segment (material frame =
        // parallel-transport reference frame rotated by theta about the
        // tangent), XPBD Lagrange multipliers, reference-frame directors.
        this.theta = new Float64Array(Math.max(0, this.n - 1));
        this._lambdaBend = new Float64Array(Math.max(0, this.n - 2));
        this._lambdaTwist = new Float64Array(Math.max(0, this.n - 2));
        this._refNx = new Float64Array(Math.max(0, this.n - 1));
        this._refNy = new Float64Array(Math.max(0, this.n - 1));
        this._refNz = new Float64Array(Math.max(0, this.n - 1));
        this._stamp = new Int32Array(Math.max(0, this.n - 1)).fill(-1);
        this.strandFriction = opts.strandFriction ?? 0.8; // tangential grip
        // between strands in contact: without it an over-strand slides
        // across the under-strand with no resistance and crossings evaporate
        this.maxStep = this.collideDist * 0.5;      // velocity clamp: no particle
        // may move more than half the rope diameter per substep, so a strand
        // can never jump through another one between collision checks
        this.pull = { active: false, moved: 0 };   // pull state: how far the
        // targets have travelled outward from the initial half spread
        // pull axis: unit vector in the table plane joining the two ends
        const dx = this.px[this.n - 1] - this.px[0];
        const dz = this.pz[this.n - 1] - this.pz[0];
        const dl = Math.hypot(dx, dz) || 1;
        this.axisX = dx / dl; this.axisZ = dz / dl;
        this.cx = (this.px[0] + this.px[this.n - 1]) / 2;
        this.cz = (this.pz[0] + this.pz[this.n - 1]) / 2;
        this.half0 = dl / 2;                        // initial half spread of the ends
        this.halfMax = this.length * 0.5 * 0.98;    // ends never go further than this
        this.endY = radius;                         // ends are pulled along the table
    }

    setPull(active) { this.pull.active = active; if (!active) this.pull.moved = 0; }

    // Pin an end to its target, but only as far as the rope allows: the end
    // may not stretch its first segment beyond slackLimit x rest length.
    // When the knot is tight the first segment is taut, the end stops, and
    // the knot stays — the pull can never demand more rope than the knot leaves.
    _pinEnd(i, tx, ty, tz, ni) {
        const dx = tx - this.px[ni], dy = ty - this.py[ni], dz = tz - this.pz[ni];
        const dist = Math.hypot(dx, dy, dz) || 1e-9;
        const maxD = this.slackLimit * this.rest[Math.min(i, ni)];
        const f = Math.min(dist, maxD) / dist;
        this.px[i] = this.ox[i] = this.px[ni] + dx * f;
        this.py[i] = this.oy[i] = this.py[ni] + dy * f;
        this.pz[i] = this.oz[i] = this.pz[ni] + dz * f;
    }

    // One fixed substep. While pulling, the end targets move outward at
    // pullSpeed along the pull axis; the ends follow them subject to the
    // slack limit, so an unknot feeds all the way out and a knot goes taut
    // and stops with the knot tight in the middle.
    substep(dt) {
        const n = this.n, r = this.r;
        const g = this.gravity * dt * dt;
        const ms = this.maxStep;
        // --- advance the pull targets ---
        if (this.pull.active) {
            this.pull.moved = Math.min(this.pull.moved + this.pullSpeed * dt, this.halfMax - this.half0);
        }
        const half = this.half0 + (this.pull.active ? this.pull.moved : 0);
        const t0x = this.cx - this.axisX * half, t0z = this.cz - this.axisZ * half;
        const t1x = this.cx + this.axisX * half, t1z = this.cz + this.axisZ * half;
        // --- verlet integration, with a velocity clamp so nothing tunnels ---
        for (let i = 0; i < n; i++) {
            let vx = (this.px[i] - this.ox[i]) * this.damping;
            let vy = (this.py[i] - this.oy[i]) * this.damping;
            let vz = (this.pz[i] - this.oz[i]) * this.damping;
            // table friction: strands resting on the table drag
            if (this.py[i] <= r * 1.02) { vx *= (1 - this.friction); vz *= (1 - this.friction); }
            const vl = Math.hypot(vx, vy, vz);
            if (vl > ms) { const s = ms / vl; vx *= s; vy *= s; vz *= s; }
            this.ox[i] = this.px[i]; this.oy[i] = this.py[i]; this.oz[i] = this.pz[i];
            this.px[i] += vx;
            this.py[i] += vy - g;
            this.pz[i] += vz;
        }
        if (this.pull.active) {
            this._pinEnd(0, t0x, this.endY, t0z, 1);
            this._pinEnd(n - 1, t1x, this.endY, t1z, n - 2);
        }
        // --- distance + bending + twist constraints + floor (iterated),
        // then ONE collision pass. XPBD multipliers reset each substep. ---
        this._lambdaBend.fill(0);
        this._lambdaTwist.fill(0);
        const bendAlphaTilde = this.bendCompliance / (dt * dt);
        const twistAlphaTilde = this.twistCompliance / (dt * dt);
        for (let it = 0; it < this.iterations; it++) {
            for (let i = 0; i < n - 1; i++) {
                let dx = this.px[i + 1] - this.px[i];
                let dy = this.py[i + 1] - this.py[i];
                let dz = this.pz[i + 1] - this.pz[i];
                const d = Math.hypot(dx, dy, dz) || 1e-9;
                const diff = (d - this.rest[i]) / d;
                // kinematic ends (while pulling) don't move in constraints
                const w0 = (this.pull.active && i === 0) ? 0 : 0.5;
                const w1 = (this.pull.active && i === n - 2) ? 0 : 0.5;
                const s = w0 + w1;
                if (s === 0) continue;
                dx *= diff; dy *= diff; dz *= diff;
                this.px[i] += dx * (w0 / s); this.py[i] += dy * (w0 / s); this.pz[i] += dz * (w0 / s);
                this.px[i + 1] -= dx * (w1 / s); this.py[i + 1] -= dy * (w1 / s); this.pz[i + 1] -= dz * (w1 / s);
            }
            // XPBD bending: C = |p_i - midpoint(p_{i-1}, p_{i+1})|
            // (proportional to curvature x segment length^2), rest 0
            // (a naturally straight rope). Gradients: dc/dp_i = chat,
            // dc/dp_{i+-1} = -chat/2. Pinned pull ends have weight 0.
            // NOTE: a real string is very floppy — compliance much below
            // the default makes the rope springy enough that bending
            // tension stalls the pull (slack limit) and the unknot no
            // longer straightens; that regime is a wire, not a string.
            for (let i = 1; i < n - 1; i++) {
                const cx = this.px[i] - (this.px[i - 1] + this.px[i + 1]) / 2;
                const cy = this.py[i] - (this.py[i - 1] + this.py[i + 1]) / 2;
                const cz = this.pz[i] - (this.pz[i - 1] + this.pz[i + 1]) / 2;
                const C = Math.hypot(cx, cy, cz);
                if (C < 1e-12) continue;
                const wPrev = (this.pull.active && i - 1 === 0) ? 0 : 1;
                const wNext = (this.pull.active && i + 1 === n - 1) ? 0 : 1;
                const denom = 1 + (wPrev + wNext) / 4 + bendAlphaTilde;
                const dLambda = (-C - bendAlphaTilde * this._lambdaBend[i - 1]) / denom;
                this._lambdaBend[i - 1] += dLambda;
                const s = dLambda / C;
                // Shift previous positions by the same correction: bending
                // is shape relaxation, and letting the correction become
                // verlet velocity injects energy that fights the pull and
                // the collision pass (observed: knot stops tightening).
                this.px[i] += cx * s; this.py[i] += cy * s; this.pz[i] += cz * s;
                this.ox[i] += cx * s; this.oy[i] += cy * s; this.oz[i] += cz * s;
                if (wPrev) { this.px[i - 1] -= cx * s / 2; this.py[i - 1] -= cy * s / 2; this.pz[i - 1] -= cz * s / 2;
                             this.ox[i - 1] -= cx * s / 2; this.oy[i - 1] -= cy * s / 2; this.oz[i - 1] -= cz * s / 2; }
                if (wNext) { this.px[i + 1] -= cx * s / 2; this.py[i + 1] -= cy * s / 2; this.pz[i + 1] -= cz * s / 2;
                             this.ox[i + 1] -= cx * s / 2; this.oy[i + 1] -= cy * s / 2; this.oz[i + 1] -= cz * s / 2; }
            }
            // XPBD twist: C = theta_{i+1} - theta_i, rest 0 (untwisted
            // rope), unit generalized inertia per segment, ends free.
            for (let i = 0; i < n - 2; i++) {
                const C = this.theta[i + 1] - this.theta[i];
                if (Math.abs(C) < 1e-15) continue;
                const dLambda = (-C - twistAlphaTilde * this._lambdaTwist[i]) / (2 + twistAlphaTilde);
                this._lambdaTwist[i] += dLambda;
                this.theta[i] -= dLambda;
                this.theta[i + 1] += dLambda;
            }
            for (let i = 0; i < n; i++) if (this.py[i] < r) this.py[i] = r;
            if (this.pull.active) {
                this._pinEnd(0, t0x, this.endY, t0z, 1);
                this._pinEnd(n - 1, t1x, this.endY, t1z, n - 2);
            }
        }
        this._collide();
        for (let i = 0; i < n; i++) if (this.py[i] < r) this.py[i] = r;
        if (this.pull.active) {
            this._pinEnd(0, t0x, this.endY, t0z, 1);
            this._pinEnd(n - 1, t1x, this.endY, t1z, n - 2);
        }
    }

    // Distribute a total twist (radians) linearly along the rope, e.g.
    // rope.setTwist(4*Math.PI) winds two full turns end to end; the XPBD
    // twist constraint then relaxes it like a real torsionally elastic rod.
    setTwist(totalAngle) {
        const m = this.n - 1;
        for (let i = 0; i < m; i++) this.theta[i] = totalAngle * (m === 1 ? 1 : i / (m - 1));
    }

    // Parallel-transport reference frames: directors normal to each
    // segment tangent, propagated with minimal rotation so the reference
    // frame itself carries no twist; all material twist lives in theta.
    _updateRefFrames() {
        const m = this.n - 1;
        let nx = 0, ny = 0, nz = 0;
        for (let i = 0; i < m; i++) {
            let tx = this.px[i + 1] - this.px[i];
            let ty = this.py[i + 1] - this.py[i];
            let tz = this.pz[i + 1] - this.pz[i];
            const tl = Math.hypot(tx, ty, tz) || 1e-9;
            tx /= tl; ty /= tl; tz /= tl;
            if (i === 0) {
                // seed with the world axis least aligned with the tangent
                const ax = Math.abs(tx) < 0.9 ? 1 : 0, ay = Math.abs(tx) < 0.9 ? 0 : 1;
                nx = ax - tx * (ax * tx + ay * ty);
                ny = ay - ty * (ax * tx + ay * ty);
                nz = -tz * (ax * tx + ay * ty);
            } else {
                const d = nx * tx + ny * ty + nz * tz; // project out tangent
                nx -= tx * d; ny -= ty * d; nz -= tz * d;
            }
            let nl = Math.hypot(nx, ny, nz);
            if (nl < 1e-9) { // tangent flipped: reseed perpendicular
                nx = Math.abs(tx) < 0.9 ? 1 - tx * tx : -tx * ty;
                ny = Math.abs(tx) < 0.9 ? -tx * ty : 1 - ty * ty;
                nz = -tx * tz;
                nl = Math.hypot(nx, ny, nz) || 1e-9;
            }
            nx /= nl; ny /= nl; nz /= nl;
            this._refNx[i] = nx; this._refNy[i] = ny; this._refNz[i] = nz;
        }
    }

    // Material frame per segment: {t, d1, d2} unit vectors, where
    // d1/d2 are the reference directors rotated by theta about t.
    frames() {
        this._updateRefFrames();
        const out = [];
        for (let i = 0; i < this.n - 1; i++) {
            let tx = this.px[i + 1] - this.px[i];
            let ty = this.py[i + 1] - this.py[i];
            let tz = this.pz[i + 1] - this.pz[i];
            const tl = Math.hypot(tx, ty, tz) || 1e-9;
            tx /= tl; ty /= tl; tz /= tl;
            const nx = this._refNx[i], ny = this._refNy[i], nz = this._refNz[i];
            const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
            const c = Math.cos(this.theta[i]), s = Math.sin(this.theta[i]);
            out.push({
                t: { x: tx, y: ty, z: tz },
                d1: { x: c * nx + s * bx, y: c * ny + s * by, z: c * nz + s * bz },
                d2: { x: -s * nx + c * bx, y: -s * ny + c * by, z: -s * nz + c * bz },
                theta: this.theta[i],
            });
        }
        return out;
    }

    // Self-collision between SEGMENTS (not just particles): the rope is a
    // continuous tube, and two segments can cross between their particles
    // while every particle-particle distance stays large — a particle-only
    // check lets the tube pass through itself. Segment/segment closest
    // points (Ericson, Real-Time Collision Detection 5.1.9) close that hole.
    // Contacts also get tangential friction, so strands in contact grip
    // instead of sliding freely across each other.
    _collide() {
        const n = this.n, d = this.collideDist, d2 = d * d;
        const px = this.px, py = this.py, pz = this.pz, ox = this.ox, oy = this.oy, oz = this.oz;
        // Spatial-hash broadphase (replaces the O(n^2) all-pairs scan):
        // insert each segment into every hash cell its AABB, expanded by
        // the collision distance plus one maxStep of in-pass motion,
        // overlaps; candidates for segment i are the segments sharing a
        // cell, deduplicated with a stamp array. Hash-key collisions only
        // add candidates — the narrow phase below rejects them exactly as
        // the old midpoint-reach test did.
        const expand = d + this.maxStep;
        let maxSeg = 0;
        for (let i = 0; i < n - 1; i++) maxSeg = Math.max(maxSeg, this.rest[i]);
        const cell = d + maxSeg;
        const hash = new Map();
        const key = (x, y, z) => (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
        const cellRange = (i) => [
            Math.floor((Math.min(px[i], px[i + 1]) - expand) / cell),
            Math.floor((Math.max(px[i], px[i + 1]) + expand) / cell),
            Math.floor((Math.min(py[i], py[i + 1]) - expand) / cell),
            Math.floor((Math.max(py[i], py[i + 1]) + expand) / cell),
            Math.floor((Math.min(pz[i], pz[i + 1]) - expand) / cell),
            Math.floor((Math.max(pz[i], pz[i + 1]) + expand) / cell),
        ];
        for (let i = 0; i < n - 1; i++) {
            const [x0, x1, y0, y1, z0, z1] = cellRange(i);
            for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
                const k = key(x, y, z);
                let bucket = hash.get(k);
                if (!bucket) hash.set(k, bucket = []);
                bucket.push(i);
            }
        }
        this._stamp.fill(-1);
        for (let i = 0; i < n - 1; i++) {
            const ax = px[i], ay = py[i], az = pz[i];
            const bx = px[i + 1], by = py[i + 1], bz = pz[i + 1];
            const d1x = bx - ax, d1y = by - ay, d1z = bz - az;
            const mx = (ax + bx) / 2, my = (ay + by) / 2, mz = (az + bz) / 2;
            const candidates = [];
            const [x0, x1, y0, y1, z0, z1] = cellRange(i);
            for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
                const bucket = hash.get(key(x, y, z));
                if (!bucket) continue;
                for (const j of bucket) {
                    if (j <= i + 2 || this._stamp[j] === i) continue;
                    this._stamp[j] = i;
                    candidates.push(j);
                }
            }
            for (const j of candidates) {
                const cx = px[j], cy = py[j], cz = pz[j];
                const dx2 = px[j + 1], dy2 = py[j + 1], dz2 = pz[j + 1];
                // cheap reject: segment midpoints further apart than the two
                // half-lengths + the collision distance cannot touch
                const mdx = (cx + dx2) / 2 - mx, mdy = (cy + dy2) / 2 - my, mdz = (cz + dz2) / 2 - mz;
                const reach = (Math.hypot(d1x, d1y, d1z) + Math.hypot(dx2 - cx, dy2 - cy, dz2 - cz)) / 2 + d;
                if (Math.abs(mdx) > reach || Math.abs(mdy) > reach || Math.abs(mdz) > reach) continue;
                const e1x = dx2 - cx, e1y = dy2 - cy, e1z = dz2 - cz;
                const rx = ax - cx, ry = ay - cy, rz = az - cz;
                const a = d1x * d1x + d1y * d1y + d1z * d1z;
                const e = e1x * e1x + e1y * e1y + e1z * e1z;
                const f = e1x * rx + e1y * ry + e1z * rz;
                let s, t;
                const EPS = 1e-12;
                if (a <= EPS && e <= EPS) { s = 0; t = 0; }
                else if (a <= EPS) { s = 0; t = Math.max(0, Math.min(1, f / e)); }
                else {
                    const c = d1x * rx + d1y * ry + d1z * rz;
                    if (e <= EPS) { t = 0; s = Math.max(0, Math.min(1, -c / a)); }
                    else {
                        const b = d1x * e1x + d1y * e1y + d1z * e1z;
                        const denom = a * e - b * b;
                        s = denom > EPS ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0;
                        t = (b * s + f) / e;
                        if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -c / a)); }
                        else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - c) / a)); }
                    }
                }
                // closest points and separation
                const qx = ax + d1x * s - (cx + e1x * t);
                const qy = ay + d1y * s - (cy + e1y * t);
                const qz = az + d1z * s - (cz + e1z * t);
                const dist2 = qx * qx + qy * qy + qz * qz;
                if (dist2 >= d2 || dist2 < 1e-12) continue;
                const dist = Math.sqrt(dist2);
                const nx = qx / dist, ny = qy / dist, nz = qz / dist;
                const D = d - dist; // total separation needed between the closest points
                // Per-endpoint weights: interpolation weight (all particles
                // are dynamic now — the ends are pulled by a force, not pinned).
                const uA0 = (1 - s), uA1 = s, uB0 = (1 - t), uB1 = t;
                const mobA = 1, mobB = 1;
                if (mobA + mobB === 0) continue;
                const DA = D * (mobB / (mobA + mobB));
                const DB = D * (mobA / (mobA + mobB));
                // n points from B(t) toward A(s): A moves along +n, B along
                // -n, so the closest points separate. (Sign matters — the
                // first version had this backwards and the "collision" was
                // pulling strands together through each other.)
                const denA = (1 - s) * uA0 + s * uA1, denB = (1 - t) * uB0 + t * uB1;
                if (denA > 0) {
                    px[i] += nx * DA * uA0 / denA; py[i] += ny * DA * uA0 / denA; pz[i] += nz * DA * uA0 / denA;
                    px[i + 1] += nx * DA * uA1 / denA; py[i + 1] += ny * DA * uA1 / denA; pz[i + 1] += nz * DA * uA1 / denA;
                }
                if (denB > 0) {
                    px[j] -= nx * DB * uB0 / denB; py[j] -= ny * DB * uB0 / denB; pz[j] -= nz * DB * uB0 / denB;
                    px[j + 1] -= nx * DB * uB1 / denB; py[j + 1] -= ny * DB * uB1 / denB; pz[j + 1] -= nz * DB * uB1 / denB;
                }
                // strand friction: damp the tangential relative velocity at
                // the contact points (verlet: shift previous positions)
                const vAx = (1 - s) * (px[i] - ox[i]) + s * (px[i + 1] - ox[i + 1]);
                const vAy = (1 - s) * (py[i] - oy[i]) + s * (py[i + 1] - oy[i + 1]);
                const vAz = (1 - s) * (pz[i] - oz[i]) + s * (pz[i + 1] - oz[i + 1]);
                const vBx = (1 - t) * (px[j] - ox[j]) + t * (px[j + 1] - ox[j + 1]);
                const vBy = (1 - t) * (py[j] - oy[j]) + t * (py[j + 1] - oy[j + 1]);
                const vBz = (1 - t) * (pz[j] - oz[j]) + t * (pz[j + 1] - oz[j + 1]);
                let rvx = vAx - vBx, rvy = vAy - vBy, rvz = vAz - vBz;
                const vn = rvx * nx + rvy * ny + rvz * nz;
                rvx = (rvx - vn * nx) * this.strandFriction;
                rvy = (rvy - vn * ny) * this.strandFriction;
                rvz = (rvz - vn * nz) * this.strandFriction;
                // split the friction over the endpoints with the same weights
                // as the positional push (half to each segment's endpoints)
                if (denA > 0) {
                    ox[i] += rvx * 0.5 * uA0 / denA; oy[i] += rvy * 0.5 * uA0 / denA; oz[i] += rvz * 0.5 * uA0 / denA;
                    ox[i + 1] += rvx * 0.5 * uA1 / denA; oy[i + 1] += rvy * 0.5 * uA1 / denA; oz[i + 1] += rvz * 0.5 * uA1 / denA;
                }
                if (denB > 0) {
                    ox[j] -= rvx * 0.5 * uB0 / denB; oy[j] -= rvy * 0.5 * uB0 / denB; oz[j] -= rvz * 0.5 * uB0 / denB;
                    ox[j + 1] -= rvx * 0.5 * uB1 / denB; oy[j + 1] -= rvy * 0.5 * uB1 / denB; oz[j + 1] -= rvz * 0.5 * uB1 / denB;
                }
            }
        }
    }

    // current positions as [{x,y,z}]
    positions() {
        const out = new Array(this.n);
        for (let i = 0; i < this.n; i++) out[i] = { x: this.px[i], y: this.py[i], z: this.pz[i] };
        return out;
    }

    endDistance() {
        return Math.hypot(this.px[this.n - 1] - this.px[0], this.py[this.n - 1] - this.py[0], this.pz[this.n - 1] - this.pz[0]);
    }

    // max distance of any particle from the straight line through the ends
    maxDeviation() {
        const ax = this.px[0], ay = this.py[0], az = this.pz[0];
        const bx = this.px[this.n - 1] - ax, by = this.py[this.n - 1] - ay, bz = this.pz[this.n - 1] - az;
        const bl2 = bx * bx + by * by + bz * bz || 1;
        let m = 0;
        for (let i = 0; i < this.n; i++) {
            const t = Math.max(0, Math.min(1, ((this.px[i] - ax) * bx + (this.py[i] - ay) * by + (this.pz[i] - az) * bz) / bl2));
            const dx = this.px[i] - (ax + bx * t), dy = this.py[i] - (ay + by * t), dz = this.pz[i] - (az + bz * t);
            m = Math.max(m, Math.hypot(dx, dy, dz));
        }
        return m;
    }
}
