#!/usr/bin/env python3
"""Experiment: build a HARD unknot -- a provable unknot that greedy
Phi-descent cannot reduce.

Take a Phi-biased scramble of the trivial grid (provably the unknot) and
run a greedy simplifier on it in Python: repeatedly (a) destabilize any
length-1 edge, else (b) apply the most Phi-reducing legal commutation,
until neither is possible. The result is a diagram at a Phi local minimum
with no length-1 edge: single-move greedy cannot proceed at all, and only
a random exchange walk (which accepts Phi-increasing moves) can find the
way down. That is exactly the case the CPU Dynnikov solver's budgeted
stage-3 walk struggles with -- a diagram where greedy descent stalls and
only a random exchange walk (which accepts Phi-increasing moves) can find
the way down. (This experiment was originally motivated by a CUDA Dynnikov
implementation, since a parallel swarm was the natural tool for such a
walk; that implementation was removed from the repo after the giant
benchmark showed no gigantic speedup -- see
tests/uva11767-giant.summary.txt.)

Destabilization (row): row i has X at column x and O at column o with
cdist(x, o) == 1. Delete row i and merge columns x and o into one column
(the O from column x and the X from column o survive in the merged
column); all other columns shift to fill the gap. Column destabilization
is the same operation on the transposed grid.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import grids
from grids import open_top, commutation_moves, apply_move
from gen_giant import (biased_scramble, cdist, full_phi, inverses,
                       delta_row_swap, delta_col_swap)


def destabilize_row(px, po):
    """Find and remove one length-1 row kink. Returns (npx, npo) or None."""
    n = len(px)
    for i in range(n):
        x, o = px[i], po[i]
        if cdist(x, o, n) != 1:
            continue
        # remove row i and column o; merge columns x and o
        def new_col(c):
            if c == o:
                return x if x < o else x - 1
            return c if c < o else c - 1
        npx, npo = [], []
        for r in range(n):
            if r == i:
                continue
            npx.append(new_col(px[r]) if px[r] != o else new_col(x))
            npo.append(new_col(po[r]))
        return npx, npo
    return None


def transpose(px, po):
    invx, invo = inverses(px, po)
    return list(invx), list(invo)


def destabilize_col(px, po):
    """Destabilize a length-1 column kink via the transposed grid."""
    tx, to = transpose(px, po)
    d = destabilize_row(tx, to)
    if d is None:
        return None
    return transpose(*d)


def greedy_stall(px, po, rng):
    """Greedy-simplify until stuck. Returns (px, po, n_destab, n_comm)."""
    px, po = list(px), list(po)
    n_destab = n_comm = 0
    while len(px) > 2:
        d = destabilize_row(px, po) or destabilize_col(px, po)
        if d is not None:
            px, po = d
            n_destab += 1
            continue
        invx, invo = inverses(px, po)
        moves = commutation_moves(px, po)
        best, bestd = None, 0
        for m in moves:
            kind, idx = m
            dd = (delta_row_swap(px, po, invx, invo, idx) if kind == 'row'
                  else delta_col_swap(px, po, invx, invo, idx))
            if dd < bestd:
                bestd, best = dd, m
        if best is None:
            break
        px, po = apply_move(px, po, best)
        n_comm += 1
    return px, po, n_destab, n_comm


def has_len1(px, po):
    n = len(px)
    invx, invo = inverses(px, po)
    for i in range(n):
        if cdist(px[i], po[i], n) == 1:
            return True
    for j in range(n):
        if cdist(invx[j], invo[j], n) == 1:
            return True
    return False


def main():
    rng = random.Random(20261203)
    for n, steps in [(100, 200 * 100), (150, 200 * 150), (200, 200 * 200)]:
        px, po = biased_scramble(*grids.trivial_grid(n), steps, rng)
        op = open_top(grids.render(px, po))
        ok, info = core.trace(op)
        print(f'n={n}: scrambled crossings={info["ncross"]} phi={full_phi(px, po)}',
              file=sys.stderr)
        qx, qo, nd, nc = greedy_stall(px, po, rng)
        op2 = open_top(grids.render(qx, qo))
        ok2, info2 = core.trace(op2)
        print(f'n={n}: stalled N={len(qx)} crossings={info2["ncross"]} '
              f'phi={full_phi(qx, qo)} destabs={nd} commutations={nc} '
              f'len1={has_len1(qx, qo)} ok={ok2}', file=sys.stderr)
        out = f'/tmp/hard-unknot-n{n}.in'
        with open(out, 'w') as f:
            f.write(f'{len(op2)} {len(op2[0])}\n')
            f.write('\n'.join(op2) + '\n0 0\n')
        print(f'wrote {out}', file=sys.stderr)


if __name__ == '__main__':
    main()
