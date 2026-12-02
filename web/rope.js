// rope.js — a verlet rope with self-collision, for the knot pull demo.
//
// The string is a chain of particles with fixed rest lengths (inextensible
// rope), lying on a table (y = radius). Two free ends are pulled apart
// along the table. Self-collision between non-adjacent parts of the rope
// is what makes the demo honest: a knotted rope cannot pass through
// itself, so the knot tightens and jams; an unknot slides apart and
// straightens. No canned morph — the outcome is whatever the simulation
// does. Pure JS, no dependencies, usable from Node for testing.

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
        // --- distance constraints + floor (iterated), then ONE collision pass ---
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
        for (let i = 0; i < n - 1; i++) {
            const ax = px[i], ay = py[i], az = pz[i];
            const bx = px[i + 1], by = py[i + 1], bz = pz[i + 1];
            const d1x = bx - ax, d1y = by - ay, d1z = bz - az;
            const mx = (ax + bx) / 2, my = (ay + by) / 2, mz = (az + bz) / 2;
            for (let j = i + 3; j < n - 1; j++) {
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
