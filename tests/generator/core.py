"""Core: ASCII knot-diagram canvas, tracer/validator, Alexander polynomial.

A diagram is a list of equal-length strings over {'.','-','|','+','H','I'}.
Connectivity (per PROBLEM.md): two horizontally adjacent non-empty cells are
connected iff neither is '|'; two vertically adjacent non-empty cells are
connected iff neither is '-'.  'H': horizontal over vertical. 'I': horizontal
under vertical (vertical over).  A valid knot diagram is one closed string:
every non-empty cell lies on a single cycle; crossings are traversed straight.
"""
import math
from fractions import Fraction

# ---------------------------------------------------------------- canvas
class Canvas:
    def __init__(self, rows, cols):
        self.g = [['.'] * cols for _ in range(rows)]
        self.R, self.C = rows, cols

    def set(self, r, c, ch):
        assert 0 <= r < self.R and 0 <= c < self.C, (r, c)
        cur = self.g[r][c]
        assert cur == '.' or cur == ch, f"cell {(r,c)} already {cur!r}, want {ch!r}"
        self.g[r][c] = ch

    def hseg(self, r, c1, c2):
        for c in range(min(c1, c2), max(c1, c2) + 1):
            if self.g[r][c] == '.':
                self.g[r][c] = '-'

    def vseg(self, c, r1, r2):
        for r in range(min(r1, r2), max(r1, r2) + 1):
            if self.g[r][c] == '.':
                self.g[r][c] = '|'

    def lines(self):
        return [''.join(row) for row in self.g]

    def cells(self):
        return {(r, c) for r in range(self.R) for c in range(self.C)
                if self.g[r][c] != '.'}

# Directions: 0=N, 1=E, 2=S, 3=W
DR = [-1, 0, 1, 0]
DC = [0, 1, 0, -1]
OPP = [2, 3, 0, 1]

def ports(grid, r, c):
    """Ports (directions) the string uses at cell (r,c), from the cell char
    and its non-empty neighbours, per the problem's connection rules."""
    ch = grid[r][c]
    R, C = len(grid), len(grid[0])
    ps = set()
    if ch == '-':
        for d in (1, 3):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '.' and grid[nr][nc] != '|':
                ps.add(d)
    elif ch == '|':
        for d in (0, 2):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '.' and grid[nr][nc] != '-':
                ps.add(d)
    elif ch in 'HI':
        ps = {0, 1, 2, 3}
    elif ch == '+':
        # one horizontal + one vertical neighbour (non-empty, unblocked)
        for d in (0, 1, 2, 3):
            nr, nc = r + DR[d], c + DC[d]
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            nch = grid[nr][nc]
            if nch == '.':
                continue
            if d in (1, 3) and nch == '|':
                continue
            if d in (0, 2) and nch == '-':
                continue
            ps.add(d)
    return ps

def trace(grid):
    """Trace the string. The diagram is an OPEN string with exactly two
    endpoints on the border (per the problem), closed outside the diagram.
    Returns (ok, info). info has crossings (list of (r, c, ch, sign)),
    ncross, ncells, endpoints, and the oriented path (list of
    (r, c, entered_dir, exited_dir))."""
    R, C = len(grid), len(grid[0])
    cells = {(r, c) for r in range(R) for c in range(C) if grid[r][c] != '.'}
    if not cells:
        return False, {'error': 'empty diagram'}
    endpoints = []
    for (r, c) in cells:
        ps = ports(grid, r, c)
        want = 4 if grid[r][c] in 'HI' else 2
        if len(ps) == 1:
            endpoints.append((r, c))
        elif len(ps) != want:
            return False, {'error': f'cell {(r,c)} {grid[r][c]!r} has {len(ps)} ports {ps}'}
    if len(endpoints) != 2:
        return False, {'error': f'expected 2 endpoints, found {len(endpoints)}: {endpoints}'}
    for (r, c) in endpoints:
        if not (r == 0 or r == R - 1 or c == 0 or c == C - 1):
            return False, {'error': f'endpoint {(r,c)} not on border'}
    sr, sc = endpoints[0]
    start_port = next(iter(ports(grid, sr, sc)))
    er, ec = endpoints[1]
    path = []
    r, c, d = sr, sc, start_port
    seen_states = set()
    while True:
        state = (r, c, d)
        if state in seen_states:
            return False, {'error': f'loop without reaching end at {state}'}
        seen_states.add(state)
        ps = ports(grid, r, c)
        ch = grid[r][c]
        if d not in ps:
            return False, {'error': f'port {d} not present at {(r,c)} {ch!r}'}
        if (r, c) == (er, ec):
            # final cell: only one port, which is the entry; done.
            path.append((r, c, d, None))
            break
        if (r, c) == (sr, sc) and not path:
            # start cell: single port; the string enters from outside and
            # leaves via that same port.
            out = d
        elif ch in 'HI':
            out = OPP[d]
        else:
            others = [p for p in ps if p != d]
            if len(others) != 1:
                return False, {'error': f'bad pairing at {(r,c)}'}
            out = others[0]
        path.append((r, c, d, out))
        nr, nc = r + DR[out], c + DC[out]
        if not (0 <= nr < R and 0 <= nc < C) or grid[nr][nc] == '.':
            return False, {'error': f'string leaves diagram at {(r,c)}->{(nr,nc)}'}
        r, c, d = nr, nc, OPP[out]
    visited = {}
    for (r, c, _, _) in path:
        visited[(r, c)] = visited.get((r, c), 0) + 1
    for cell in cells:
        want = 2 if grid[cell[0]][cell[1]] in 'HI' else 1
        if visited.get(cell, 0) != want:
            return False, {'error': f'cell {cell} visited {visited.get(cell,0)}x, want {want}x'}
    visits = {}
    for (r, c, din, dout) in path:
        if grid[r][c] in 'HI':
            visits.setdefault((r, c), []).append((din, dout))
    crossings = []
    for (r, c), vs in visits.items():
        assert len(vs) == 2
        ch = grid[r][c]
        def odir(din, dout):
            return (DR[dout], DC[dout])
        over_v = under_v = None
        for (din, dout) in vs:
            if ch == 'H':
                if din in (1, 3):
                    over_v = odir(din, dout)
                else:
                    under_v = odir(din, dout)
            else:
                if din in (0, 2):
                    over_v = odir(din, dout)
                else:
                    under_v = odir(din, dout)
        ox, oy = over_v[1], over_v[0]
        ux, uy = under_v[1], under_v[0]
        cross_grid = ox * uy - oy * ux
        sign = -cross_grid
        assert sign in (1, -1), (over_v, under_v)
        crossings.append((r, c, ch, sign))
    return True, {'crossings': crossings, 'ncross': len(crossings),
                  'ncells': len(cells), 'path_len': len(path),
                  'endpoints': endpoints, 'path': path}

# ---------------------------------------------------------------- Alexander
def alexander_polynomial(grid):
    """Alexander polynomial as dict {exp: coeff}, normalized symmetric with
    Delta(1) = 1. Fox calculus on the Wirtinger presentation; the open string
    is closed outside the diagram, so the first and last arcs are one arc."""
    ok, info = trace(grid)
    if not ok:
        raise ValueError(f"invalid diagram: {info}")
    crossings = info['crossings']
    n = len(crossings)
    if n == 0:
        return {0: 1}
    path = info['path']
    xidx = {(r, c): i for i, (r, c, _, _) in enumerate(crossings)}
    xsign = {(r, c): s for (r, c, _, s) in crossings}
    arc = 0
    rels = {}
    for (r, c, din, dout) in path:
        ch = grid[r][c]
        if ch in 'HI':
            is_over = (ch == 'H' and din in (1, 3)) or (ch == 'I' and din in (0, 2))
            i = xidx[(r, c)]
            if is_over:
                rels.setdefault(i, {})['over'] = arc
            else:
                rels.setdefault(i, {})['in'] = arc
                arc += 1
                rels[i]['out'] = arc
    # the closure arc joins the last arc back to arc 0
    last_arc = arc
    for i in range(n):
        rel = rels.get(i, {})
        if not all(k in rel for k in ('over', 'in', 'out')):
            raise ValueError(f'crossing {i} missing relation data: {rel}')
        if rel['out'] == last_arc:
            rel['out'] = 0
        if rel['in'] == last_arc:
            rel['in'] = 0
        if rel['over'] == last_arc:
            rel['over'] = 0
    narcs = last_arc  # arcs 0..last_arc-1 after identification
    if narcs != n:
        raise ValueError(f'not a knot: {narcs} arcs vs {n} crossings')
    def poly_add(a, b):
        d = dict(a)
        for k, v in b.items():
            d[k] = d.get(k, 0) + v
            if d[k] == 0:
                del d[k]
        return d
    M = [[{} for _ in range(n)] for _ in range(n)]
    for i in range(n):
        rel = rels[i]
        eps = xsign[(crossings[i][0], crossings[i][1])]
        a, b, cc = rel['in'], rel['over'], rel['out']
        if eps == 1:
            M[i][a] = poly_add(M[i][a], {0: 1})
            M[i][b] = poly_add(M[i][b], {0: -1, 1: 1})
            M[i][cc] = poly_add(M[i][cc], {1: -1})
        else:
            M[i][a] = poly_add(M[i][a], {1: 1})
            M[i][b] = poly_add(M[i][b], {0: 1, 1: -1})
            M[i][cc] = poly_add(M[i][cc], {0: -1})
    m = n - 1
    A = [[M[i][j] for j in range(m)] for i in range(m)]
    def eval_det(tval):
        Mx = [[sum(coef * (tval ** e) for e, coef in A[i][j].items())
               for j in range(m)] for i in range(m)]
        return bareiss_det(Mx)
    pts = list(range(2, 2 + 2 * m + 3))
    vals = [eval_det(t) for t in pts]
    coeffs = lagrange_interp(pts, vals)
    exps = [k for k, v in enumerate(coeffs) if v != 0]
    if not exps:
        return {0: 0}
    emin, emax = min(exps), max(exps)
    d = {k - emin: coeffs[k] for k in exps}
    top = d[max(d)]
    if top < 0:
        d = {k: -v for k, v in d.items()}
    s = sum(d.values())
    if s not in (1, -1):
        raise ValueError(f'Delta(1) = {s}, expected +-1; det values suspect')
    if s == -1:
        d = {k: -v for k, v in d.items()}
    return d

def bareiss_det(Mx):
    m = len(Mx)
    if m == 0:
        return 1
    A = [row[:] for row in Mx]
    det_sign = 1
    prev = 1
    for k in range(m - 1):
        if A[k][k] == 0:
            piv = None
            for i in range(k + 1, m):
                if A[i][k] != 0:
                    piv = i
                    break
            if piv is None:
                return 0
            A[k], A[piv] = A[piv], A[k]
            det_sign = -det_sign
        for i in range(k + 1, m):
            for j in range(k + 1, m):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
            A[i][k] = 0
        prev = A[k][k]
        if prev == 0:
            return 0
    return det_sign * A[m - 1][m - 1]

def lagrange_interp(xs, ys):
    """Coefficients of the interpolating polynomial (degree < len(xs)) as
    exact Fractions, lowest degree first."""
    n = len(xs)
    coeffs = [Fraction(0)] * n
    for i in range(n):
        # basis polynomial prod_{j!=i} (x - xs[j]) / (xs[i]-xs[j])
        poly = [Fraction(1)]
        den = Fraction(1)
        for j in range(n):
            if j == i:
                continue
            poly = poly_mul_frac(poly, [Fraction(-xs[j]), Fraction(1)])
            den *= (xs[i] - xs[j])
        scale = Fraction(ys[i], 1) / den
        for k, c in enumerate(poly):
            coeffs[k] += c * scale
    # convert to ints if integral
    out = []
    for c in coeffs:
        if c.denominator != 1:
            raise ValueError(f'non-integral interpolation coefficient {c}')
        out.append(int(c))
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out

def poly_mul_frac(a, b):
    d = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            d[i + j] += x * y
    return d

def delta_str(d):
    if not d:
        return '0'
    terms = []
    for e in sorted(d):
        c = d[e]
        if c == 0:
            continue
        if e == 0:
            terms.append(f'{c}')
        elif e == 1:
            terms.append(f'{c}t' if c != 1 else 't')
        else:
            terms.append(f'{c}t^{e}' if c != 1 else f't^{e}')
    return ' + '.join(terms) if terms else '0'

def delta_is_one(d):
    return d == {0: 1}
