// grid.js — parse a UVa 11767 ASCII knot diagram into a 3D string path.
//
// The diagram is a grid over {'.','-','|','+','H','I'}:
//   '-' horizontal strand, '|' vertical strand, '+' corner,
//   'H' crossing with the horizontal strand OVER the vertical one,
//   'I' crossing with the horizontal strand UNDER the vertical one.
// The string has exactly two free ends, both on the border.
//
// This is a faithful port of the tracer in tests/generator/core.py (ports
// + walk rules), extended to 3D: the string lies on a table (y = r), and at
// a crossing the over-strand rides above the under-strand (y = 3.4r).
// No THREE dependency — pure geometry, usable from Node for testing.

export const DR = [-1, 0, 1, 0]; // directions: 0=N, 1=E, 2=S, 3=W
export const DC = [0, 1, 0, -1];
export const OPP = [2, 3, 0, 1];

export function ports(grid, r, c) {
    const ch = grid[r][c];
    const R = grid.length, C = grid[0].length;
    const ps = new Set();
    const inside = (rr, cc) => rr >= 0 && rr < R && cc >= 0 && cc < C;
    if (ch === '-') {
        for (const d of [1, 3]) {
            const nr = r + DR[d], nc = c + DC[d];
            if (inside(nr, nc) && grid[nr][nc] !== '.' && grid[nr][nc] !== '|') ps.add(d);
        }
    } else if (ch === '|') {
        for (const d of [0, 2]) {
            const nr = r + DR[d], nc = c + DC[d];
            if (inside(nr, nc) && grid[nr][nc] !== '.' && grid[nr][nc] !== '-') ps.add(d);
        }
    } else if (ch === 'H' || ch === 'I') {
        ps.add(0); ps.add(1); ps.add(2); ps.add(3);
    } else if (ch === '+') {
        for (const d of [0, 1, 2, 3]) {
            const nr = r + DR[d], nc = c + DC[d];
            if (!inside(nr, nc)) continue;
            const nch = grid[nr][nc];
            if (nch === '.') continue;
            if ((d === 1 || d === 3) && nch === '|') continue;
            if ((d === 0 || d === 2) && nch === '-') continue;
            ps.add(d);
        }
    }
    return ps;
}

// Trace the string from one border endpoint to the other.
// Returns { ok, path, crossings, endpoints, error }.
// path: list of { r, c, din, dout } in traversal order (din = direction the
// string entered the cell from the previous cell, dout = direction it leaves;
// for the first cell din is the outside entry, for the last cell dout is null).
export function trace(grid) {
    const R = grid.length, C = grid[0].length;
    const cells = [];
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++)
        if (grid[r][c] !== '.') cells.push([r, c]);
    if (!cells.length) return { ok: false, error: 'empty diagram' };

    const endpoints = [];
    for (const [r, c] of cells) {
        const ps = ports(grid, r, c);
        const want = (grid[r][c] === 'H' || grid[r][c] === 'I') ? 4 : 2;
        if (ps.size === 1) endpoints.push([r, c]);
        else if (ps.size !== want) return { ok: false, error: `cell ${r},${c} ${grid[r][c]} has ${ps.size} ports` };
    }
    if (endpoints.length !== 2) return { ok: false, error: `expected 2 endpoints, found ${endpoints.length}` };
    for (const [r, c] of endpoints)
        if (!(r === 0 || r === R - 1 || c === 0 || c === C - 1))
            return { ok: false, error: `endpoint ${r},${c} not on border` };

    const [sr, sc] = endpoints[0];
    const [er, ec] = endpoints[1];
    const startPort = [...ports(grid, sr, sc)][0];
    const path = [];
    let r = sr, c = sc, d = startPort;
    const seen = new Set();
    while (true) {
        const state = `${r},${c},${d}`;
        if (seen.has(state)) return { ok: false, error: `loop without reaching end at ${state}` };
        seen.add(state);
        const ps = ports(grid, r, c);
        const ch = grid[r][c];
        if (!ps.has(d)) return { ok: false, error: `port ${d} not present at ${r},${c} ${ch}` };
        if (r === er && c === ec) { path.push({ r, c, din: d, dout: null }); break; }
        let out;
        if (r === sr && c === sc && path.length === 0) out = d; // start: enter from outside, leave via the port
        else if (ch === 'H' || ch === 'I') out = OPP[d];        // crossings: go straight through
        else {
            const others = [...ps].filter(p => p !== d);
            if (others.length !== 1) return { ok: false, error: `bad pairing at ${r},${c}` };
            out = others[0];
        }
        path.push({ r, c, din: d, dout: out });
        const nr = r + DR[out], nc = c + DC[out];
        if (!(nr >= 0 && nr < R && nc >= 0 && nc < C) || grid[nr][nc] === '.')
            return { ok: false, error: `string leaves diagram at ${r},${c} -> ${nr},${nc}` };
        r = nr; c = nc; d = OPP[out];
    }
    // every non-empty cell must be visited exactly as often as it is used
    const visited = {};
    for (const p of path) visited[`${p.r},${p.c}`] = (visited[`${p.r},${p.c}`] || 0) + 1;
    for (const [rr, cc] of cells) {
        const want = (grid[rr][cc] === 'H' || grid[rr][cc] === 'I') ? 2 : 1;
        if ((visited[`${rr},${cc}`] || 0) !== want)
            return { ok: false, error: `cell ${rr},${cc} visited ${visited[`${rr},${cc}`] || 0}x, want ${want}x` };
    }
    // crossings: per-visit (entry dir, exit dir) so we know which strand is over
    const visits = {};
    for (const p of path)
        if (grid[p.r][p.c] === 'H' || grid[p.r][p.c] === 'I')
            (visits[`${p.r},${p.c}`] = visits[`${p.r},${p.c}`] || []).push([p.din, p.dout]);
    const crossings = [];
    for (const key of Object.keys(visits)) {
        const [rr, cc] = key.split(',').map(Number);
        const ch = grid[rr][cc];
        const vs = visits[key];
        // horizontal visit = entry dir E/W (1/3); vertical visit = N/S (0/2)
        const overIsHorizontal = (ch === 'H');
        crossings.push({ r: rr, c: cc, ch, overIsHorizontal, visits: vs });
    }
    return { ok: true, path, crossings, endpoints };
}

// Height of the string centre at a path point: the string rests on the
// table (y = r) except at crossings, where the over-strand rides ON the
// under-strand (y = 2r, centres exactly one diameter apart). The contact
// matters: it is what lets the strands grip each other — an over-strand
// floating above the under-strand could slide across it with no resistance
// and the knot would come undone for free.
export function heightAt(grid, step, r, overGap = 2.05) {
    const ch = grid[step.r][step.c];
    if (ch !== 'H' && ch !== 'I') return r;
    const horizontal = (step.din === 1 || step.din === 3);
    const over = (ch === 'H') ? horizontal : !horizontal;
    return over ? overGap * r : r;
}

// Build the traced 3D polyline for a grid: points {x, y, z} in grid units
// (x = column, z = row, y = height above the table), plus crossing info.
// The polyline goes through cell centres, with a midpoint inserted on
// every cell-to-cell step so heights ramp smoothly near crossings.
export function gridToPath(grid, r) {
    const t = trace(grid);
    if (!t.ok) return t;
    const raw = [];
    for (let i = 0; i < t.path.length; i++) {
        const s = t.path[i];
        raw.push({ x: s.c, z: s.r, y: heightAt(grid, s, r) });
        if (i + 1 < t.path.length) {
            const n = t.path[i + 1];
            raw.push({ x: (s.c + n.c) / 2, z: (s.r + n.r) / 2,
                       y: (heightAt(grid, s, r) + heightAt(grid, n, r)) / 2 });
        }
    }
    // gentle smoothing of heights only (x/z stay exact so the diagram shape is kept)
    for (let pass = 0; pass < 2; pass++) {
        for (let i = 1; i < raw.length - 1; i++)
            raw[i].y = (raw[i - 1].y + 2 * raw[i].y + raw[i + 1].y) / 4;
    }
    return { ok: true, points: raw, crossings: t.crossings, endpoints: t.endpoints,
             rows: grid.length, cols: grid[0].length };
}

// Uniform arc-length resampling of a polyline (keeps the first/last points).
export function resample(points, spacing, maxPoints = 450) {
    const segLen = [];
    let total = 0;
    for (let i = 0; i + 1 < points.length; i++) {
        const dx = points[i + 1].x - points[i].x;
        const dy = points[i + 1].y - points[i].y;
        const dz = points[i + 1].z - points[i].z;
        const l = Math.hypot(dx, dy, dz);
        segLen.push(l); total += l;
    }
    if (total / spacing > maxPoints) spacing = total / maxPoints;
    const out = [{ ...points[0] }];
    let acc = 0, target = spacing;
    for (let i = 0; i + 1 < points.length; i++) {
        while (acc + segLen[i] >= target && out.length < maxPoints) {
            const f = (target - acc) / segLen[i];
            out.push({
                x: points[i].x + (points[i + 1].x - points[i].x) * f,
                y: points[i].y + (points[i + 1].y - points[i].y) * f,
                z: points[i].z + (points[i + 1].z - points[i].z) * f,
            });
            target += spacing;
        }
        acc += segLen[i];
    }
    out.push({ ...points[points.length - 1] });
    return { points: out, length: total };
}
