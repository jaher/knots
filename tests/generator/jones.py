"""Jones polynomial via the Kauffman bracket state sum, computed from an
ASCII diagram (core.trace). Used to verify that a built diagram is the
knot it claims to be: Alexander alone does not distinguish mirrors, and
does not distinguish the Conway/KT mutant pair from each other (they
share Delta and Jones); the Jones polynomial here pins the handedness
and, together with the construction source (the knot's own braid word),
identifies the diagram.

Method: for each of the 2^n states (a choice of smoothing at each
crossing), the number of components is the number of connected
components of the port graph: vertices are the ports (cell, direction);
edges are the within-cell pairings, the adjacencies between neighbouring
cells, and the outside closure arc joining the two border endpoints.
<D> = sum_states A^(a-b) (-A^2 - A^-2)^(c-1); V(t) = (-A^3)^(-writhe)
<D> with A = t^(-1/4).

A-smoothing rule (calibrated on the trefoil, 5_1, 5_2, 6_2, 6_3 and the
figure-eight against KnotInfo): at a crossing, let oe/oo be the
over-strand's entry/exit ports and ue/uu the under-strand's. The
A-smoothing pairs (oe, ue) and (oo, uu) iff the crossing sign is -1,
else (oe, uu) and (oo, ue).
"""
import os
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import trace, ports, DR, DC, OPP


def _crossing_passes(grid, info):
    """For each crossing, the over/under entry/exit ports, from the trace."""
    path = info['path']
    out = {}
    for (r, c, din, dout) in path:
        ch = grid[r][c]
        if ch not in 'HI':
            continue
        is_over = (ch == 'H' and din in (1, 3)) or (ch == 'I' and din in (0, 2))
        slot = 'over' if is_over else 'under'
        out.setdefault((r, c), {})[slot] = (din, dout)
    return out


def jones_polynomial(grid):
    """Jones polynomial as dict {exp: coeff} in t, normalized V(unknot)=1."""
    ok, info = trace(grid)
    if not ok:
        raise ValueError(f'invalid diagram: {info}')
    crossings = info['crossings']
    n = len(crossings)
    passes = _crossing_passes(grid, info)
    # port vertices: (r, c, port) -> index
    R, C = len(grid), len(grid[0])
    pidx = {}
    plist = []
    for r in range(R):
        for c in range(C):
            if grid[r][c] == '.':
                continue
            for p in sorted(ports(grid, r, c)):
                pidx[(r, c, p)] = len(plist)
                plist.append((r, c, p))
    np_ = len(plist)
    # fixed edges (independent of state): within-cell pairings at
    # non-crossing cells, adjacencies between cells, closure arc
    base_parent = list(range(np_))

    def find(par, x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(par, a, b):
        ra, rb = find(par, a), find(par, b)
        if ra != rb:
            par[ra] = rb

    for (r, c, p) in plist:
        if grid[r][c] in 'HI':
            continue
        ps = sorted(ports(grid, r, c))
        if len(ps) == 2:
            union(base_parent, pidx[(r, c, ps[0])], pidx[(r, c, ps[1])])
        # adjacency: port p faces the neighbour cell in direction p
        nr, nc = r + DR[p], c + DC[p]
        if (nr, nc, OPP[p]) in pidx:
            union(base_parent, pidx[(r, c, p)], pidx[(nr, nc, OPP[p])])
    # closure arc joins the two endpoint ports
    (sr, sc), (er, ec) = info['endpoints'][0], info['endpoints'][1]
    start_port = next(iter(ports(grid, sr, sc)))
    end_port = next(iter(ports(grid, er, ec)))
    union(base_parent, pidx[(sr, sc, start_port)], pidx[(er, ec, end_port)])
    # crossing data: (over_entry, over_exit, under_entry, under_exit, sign)
    xdata = []
    for (r, c, ch, sign) in crossings:
        p = passes[(r, c)]
        (oe, oo) = p['over']
        (ue, uu) = p['under']
        xdata.append((r, c, oe, oo, ue, uu, sign))

    def count_components(state):
        par = base_parent[:]  # copy
        for i, (r, c, oe, oo, ue, uu, sign) in enumerate(xdata):
            bit = (state >> i) & 1
            a_pairs_oe_ue = (sign == -1)
            if bit == 1:  # A-smoothing
                pairs = ((oe, ue), (oo, uu)) if a_pairs_oe_ue else ((oe, uu), (oo, ue))
            else:  # B-smoothing
                pairs = ((oe, uu), (oo, ue)) if a_pairs_oe_ue else ((oe, ue), (oo, uu))
            for (p, q) in pairs:
                union(par, pidx[(r, c, p)], pidx[(r, c, q)])
        roots = set()
        for i in range(np_):
            roots.add(find(par, i))
        return len(roots)

    writhe = sum(s for (_r, _c, _ch, s) in crossings)
    bracket = {}
    for state in range(1 << n):
        a = bin(state).count('1')
        b = n - a
        c = count_components(state)
        m = c - 1
        for j in range(m + 1):
            coef = comb(m, j) * ((-1) ** m)
            exp = (a - b) + (4 * j - 2 * m)
            bracket[exp] = bracket.get(exp, 0) + coef
    # V(t) = (-A^3)^(-w) * <D>, A = t^(-1/4): A^k -> t^(-k/4); (-A^3)^(-w) = (-1)^w t^(3w/4)
    V = {}
    sgn = -1 if (writhe % 2) else 1
    for k, cf in bracket.items():
        num = 3 * writhe - k
        if num % 4 != 0:
            raise ValueError(f'Jones exponent {num}/4 not integral (k={k}, w={writhe})')
        e = num // 4
        V[e] = V.get(e, 0) + sgn * cf
    return {e: c for e, c in V.items() if c != 0}


def jones_str(d):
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
