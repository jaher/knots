#!/usr/bin/env python3
"""Generate the giant-benchmark cases (tests/uva11767-giant-knotted.in and
tests/uva11767-giant-unknot.in): a size sweep of very large diagrams built
to test whether a GPU (CUDA) Dynnikov solver would show a gigantic speedup
over CPU Dynnikov. It did not -- see tests/uva11767-giant.summary.txt --
and the CUDA solution was removed from the repo as a consequence; the
inputs and the summary are kept as the record of that benchmark.

Knotted sweep: random dense grids (grids.random_grid). A random grid of
size n has ~n^2/9 crossings and is knotted with probability -> 1 as n
grows; ground truth rests on solver agreement plus the hybrid solver's
Jones polynomial (see the summary file). Single-component diagrams only
(core.trace must pass; retry on failure).

Unknot sweep: Phi-biased commutation scramble of the trivial grid.
Commutations preserve the knot type (Cromwell), so every scrambled
diagram is PROVABLY the unknot, however tangled it looks. A plain uniform
commutation walk barely tangles (n=150, 10k steps -> 201 crossings), so
the walk is biased toward moves that increase Phi (total cyclic edge
length): at each step it samples a few legal moves and takes the best
Phi gain (occasionally a random move to escape local maxima). This drives
the diagram toward random-like permutations with ~n^2/9 crossings while
staying provably trivial. Phi deltas are computed incrementally (a row
swap only affects 2 rows and <= 4 columns); a self-check asserts the
incremental Phi equals a full recomputation.

Deterministic: fixed seed; re-running reproduces both .in files exactly.
Note: these diagrams EXCEED the UVa problem's 120x120 limit (up to
601x599) -- they are benchmark cases for the repo's solvers, which loop
with no size cap; they are not UVa submissions.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import grids
from grids import open_top, commutation_moves, apply_move

RNG = random.Random(20261203)
SWEEP_N = [58, 80, 100, 120, 150, 200, 250, 300]
# biased-scramble steps per unknot case (scales with n)
STEPS_PER_N = 200


def cdist(a, b, n):
    d = abs(a - b)
    return min(d, n - d)


def full_phi(px, po):
    n = len(px)
    s = 0
    for i in range(n):
        s += cdist(px[i], po[i], n)
    invx = [0] * n
    invo = [0] * n
    for i in range(n):
        invx[px[i]] = i
        invo[po[i]] = i
    for j in range(n):
        s += cdist(invx[j], invo[j], n)
    return s


def inverses(px, po):
    n = len(px)
    invx = [0] * n
    invo = [0] * n
    for i in range(n):
        invx[px[i]] = i
        invo[po[i]] = i
    return invx, invo


def delta_row_swap(px, po, invx, invo, i):
    """Phi change from swapping adjacent rows i, i+1 (assumed legal)."""
    n = len(px)
    cols = {px[i], po[i], px[i + 1], po[i + 1]}
    before = (cdist(px[i], po[i], n) + cdist(px[i + 1], po[i + 1], n)
              + sum(cdist(invx[j], invo[j], n) for j in cols))
    # after the swap, rows i/i+1 exchange their X/O
    npx_i, npo_i = px[i + 1], po[i + 1]
    npx_j, npo_j = px[i], po[i]
    # inverse maps after the swap: entries pointing at rows i/i+1 flip
    def new_inv(inv, js):
        out = {}
        for j in js:
            v = inv[j]
            out[j] = (i + 1) if v == i else (i if v == i + 1 else v)
        return out
    ninvx = new_inv(invx, {px[i], px[i + 1]})
    ninvo = new_inv(invo, {po[i], po[i + 1]})
    after = (cdist(npx_i, npo_i, n) + cdist(npx_j, npo_j, n)
             + sum(cdist(ninvx.get(j, invx[j]), ninvo.get(j, invo[j]), n)
                   for j in cols))
    return after - before


def delta_col_swap(px, po, invx, invo, j):
    """Phi change from swapping adjacent columns j, j+1 (assumed legal)."""
    n = len(px)
    rows = {invx[j], invo[j], invx[j + 1], invo[j + 1]}
    before = (cdist(invx[j], invo[j], n) + cdist(invx[j + 1], invo[j + 1], n)
              + sum(cdist(px[i], po[i], n) for i in rows))
    # Column-phi terms cancel exactly: swapping columns j/j+1 exchanges the
    # two columns' (invx, invo) pairs, so their sum is unchanged. Only the
    # rows holding an X/O in columns j/j+1 change their row phi.
    def swap_val(v):
        return (j + 1) if v == j else (j if v == j + 1 else v)
    after = (cdist(invx[j + 1], invo[j + 1], n) + cdist(invx[j], invo[j], n)
             + sum(cdist(swap_val(px[i]), swap_val(po[i]), n) for i in rows))
    return after - before


def biased_scramble(px, po, steps, rng):
    """Phi-biased random commutation walk. Returns (px, po)."""
    px, po = list(px), list(po)
    n = len(px)
    invx, invo = inverses(px, po)
    phi = full_phi(px, po)
    for _ in range(steps):
        moves = commutation_moves(px, po)
        if not moves:
            break
        best = None
        bestd = None
        for _ in range(8):
            m = rng.choice(moves)
            kind, idx = m
            d = (delta_row_swap(px, po, invx, invo, idx) if kind == 'row'
                 else delta_col_swap(px, po, invx, invo, idx))
            if bestd is None or d > bestd:
                bestd = d
                best = m
        if best is None or (bestd <= 0 and rng.random() > 0.1):
            m = rng.choice(moves)
        else:
            m = best
        kind, idx = m
        d = (delta_row_swap(px, po, invx, invo, idx) if kind == 'row'
             else delta_col_swap(px, po, invx, invo, idx))
        if kind == 'row':
            a, b = px[idx], px[idx + 1]
            c, e = po[idx], po[idx + 1]
        px, po = apply_move(px, po, m)
        if kind == 'row':
            invx[a], invx[b] = idx + 1, idx
            invo[c], invo[e] = idx + 1, idx
        else:
            invx[idx], invx[idx + 1] = invx[idx + 1], invx[idx]
            invo[idx], invo[idx + 1] = invo[idx + 1], invo[idx]
        phi += d
        # self-check the incremental Phi every 997 steps
        if _ % 997 == 0:
            assert phi == full_phi(px, po), f'phi drift at step {_}: {phi} vs {full_phi(px, po)}'
    assert phi == full_phi(px, po), 'final phi mismatch'
    return px, po


def build_knotted(n):
    for _ in range(500):
        px, po = grids.random_grid(n, RNG)
        op = open_top(grids.render(px, po))
        ok, info = core.trace(op)
        if ok:
            return op, info['ncross']
    raise RuntimeError(f'no single-component random grid at n={n}')


def build_unknot(n):
    steps = STEPS_PER_N * n
    px, po = biased_scramble(*grids.trivial_grid(n), steps, RNG)
    op = open_top(grids.render(px, po))
    ok, info = core.trace(op)
    assert ok, f'scrambled unknot n={n}: invalid diagram: {info}'
    return op, info['ncross']


def write_file(path, cases):
    with open(path, 'w') as f:
        for (lines, _label, _desc, _nc) in cases:
            f.write(f'{len(lines)} {len(lines[0])}\n')
            f.write('\n'.join(lines) + '\n')
        f.write('0 0\n')


def write_expected(path, cases):
    with open(path, 'w') as f:
        for i, (_lines, label, desc, nc) in enumerate(cases, 1):
            f.write(f'Case {i}: {label}  # {desc} | crossings={nc}\n')


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
    outdir = os.path.join(repo, 'tests')
    knotted, unknot = [], []
    for n in SWEEP_N:
        lines, nc = build_knotted(n)
        knotted.append((lines, 'knotted',
                        f'giant knotted: random dense grid n={n}', nc))
        print(f'knotted n={n}: crossings={nc} size={len(lines)}x{len(lines[0])}',
              file=sys.stderr)
    for n in SWEEP_N:
        lines, nc = build_unknot(n)
        unknot.append((lines, 'straightened',
                       f'giant unknot: Phi-biased scramble of trivial grid '
                       f'n={n} ({STEPS_PER_N * n} commutations, proven unknot)',
                       nc))
        print(f'unknot  n={n}: crossings={nc} size={len(lines)}x{len(lines[0])}',
              file=sys.stderr)
    write_file(os.path.join(outdir, 'uva11767-giant-knotted.in'), knotted)
    write_expected(os.path.join(outdir, 'uva11767-giant-knotted.expected'), knotted)
    write_file(os.path.join(outdir, 'uva11767-giant-unknot.in'), unknot)
    write_expected(os.path.join(outdir, 'uva11767-giant-unknot.expected'), unknot)
    print('wrote giant-knotted and giant-unknot files', file=sys.stderr)


if __name__ == '__main__':
    main()
