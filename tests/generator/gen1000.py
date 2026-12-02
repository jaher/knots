#!/usr/bin/env python3
"""Generate the 1000-case UVa 11767 test suite (tests/uva11767-1000.in).

Supersedes the 200-case suite (gen200.py): same spectrum, scaled ~5x.
Every case is a VALID open-string diagram in the problem format (single
string, two border endpoints, r,c <= 120), built by one of:
  * torus knots T(2,q) via the braid closure of sigma^q (twist.py),
  * twist / pretzel knots P(p,q,r) (twist.py; overs auto-derived from signs),
  * ASCII connected sums (twist.ascii_connected_sum; Delta multiplies),
  * grid diagrams (grids.py): scrambled unknots / scrambled known knots
    (commutation + stabilization preserve knot type), random grids, and
    dense large random grids.
Ground truth: 'knotted'/'straightened' when known by construction or by
Alexander polynomial != 1; 'unknown' when the Alexander polynomial is 1
without a construction proof, or when the diagram is too large for the
Python Alexander computation (dense grids) -- those rely on the agreement
of the solvers. Never faked: a case is included only if it traces as a
single valid string. Pretzels with Delta=1 are labelled 'unknown' unless
they are one of the two documented Alexander-trivial knots below.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import grids
import twist
from grids import open_top

RNG = random.Random(20261202)
MAX_RC = 120
DELTA_MAX_CROSS = 120  # skip the (slow) Python Alexander computation above this

# The two documented Alexander-trivial (Delta=1) pretzel knots, labelled
# 'knotted' by construction (classical examples; see the 200-case suite).
KNOWN_DELTA1_KNOTTED = {(-3, 5, 7), (-5, 7, 17)}

cases = []  # (lines, label, description, delta_str or '')
seen_diagrams = set()


class DuplicateDiagram(Exception):
    """Raised when a generated diagram duplicates an earlier case. The
    stochastic sections retry on this; the deterministic sections treat
    it as a bug (they never catch it)."""


def add(lines, label, desc, delta='', compute_delta=True):
    """Validate and append one open-string diagram."""
    key = tuple(lines)
    if key in seen_diagrams:
        raise DuplicateDiagram(f'{desc}: duplicate diagram')
    seen_diagrams.add(key)
    R, C = len(lines), len(lines[0])
    assert R <= MAX_RC and C <= MAX_RC, f'{desc}: size {R}x{C} exceeds 120'
    assert all(len(ln) == C for ln in lines), f'{desc}: ragged rows'
    assert all(set(ln) <= set('.-|+HI') for ln in lines), f'{desc}: bad chars'
    ok, info = core.trace(lines)
    assert ok, f'{desc}: invalid diagram: {info}'
    ncross = info['ncross']
    d = ''
    if compute_delta and delta == '' and ncross <= DELTA_MAX_CROSS:
        d = core.delta_str(core.alexander_polynomial(lines))
    elif delta:
        d = delta
    cases.append((lines, label, desc, d, ncross))
    return d


def opened(lines):
    return open_top(lines)


def pretzel_label_and_delta(p, q, r):
    """Build a pretzel diagram, compute Delta, and decide its label:
    'knotted' if Delta != 1, or if it is one of the documented Delta=1
    knots; 'unknown' otherwise (never faked). Returns (lines, label, d)."""
    lines = opened(twist.pretzel(p, q, r))
    ok, info = core.trace(lines)
    assert ok, f'pretzel P({p},{q},{r}): invalid diagram: {info}'
    d = core.delta_str(core.alexander_polynomial(lines))
    if d != '1' or (p, q, r) in KNOWN_DELTA1_KNOTTED:
        label = 'knotted'
    else:
        label = 'unknown'
    return lines, label, d


# ---------------------------------------------------------------- existing 6
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
for fname, labels in [('uva11767-sample.in', ['knotted', 'straightened']),
                      ('uva11767-extra.in', ['straightened', 'straightened']),
                      ('uva11767-mirror.in', ['knotted', 'straightened'])]:
    path = os.path.join(REPO, 'tests', fname)
    text = open(path).read().splitlines()
    i, k = 0, 0
    while text[i].strip() != '0 0':
        r, c = map(int, text[i].split())
        lines = text[i + 1:i + 1 + r]
        add(lines, labels[k], f'existing {fname} case {k + 1}')
        i += 1 + r
        k += 1

# ---------------------------------------------------------------- torus knots
for q in [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]:
    add(opened(twist.torus_2q_braid(q)), 'knotted', f'torus knot T(2,{q})')

# ---------------------------------------------------------------- twist knots
for n in [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]:
    add(opened(twist.pretzel(1, 1, n)), 'knotted', f'twist knot P(1,1,{n})')
for n in [-3, -5, -7, -9, -11, -13, -15, -17, -19, -21]:
    add(opened(twist.pretzel(1, 1, n)), 'knotted', f'twist knot P(1,1,{n})')

# ---------------------------------------------------------------- pretzels A
PRETZEL_A = [(-3, 5, 7), (-5, 7, 17), (3, 5, 7), (1, 3, 3), (5, 5, 5),
             (3, 3, 5), (1, 3, 5), (3, 3, 7), (-3, 3, 5), (1, 5, 7)]
for (p, q, r) in PRETZEL_A:
    lines, label, d = pretzel_label_and_delta(p, q, r)
    add(lines, label, f'pretzel P({p},{q},{r})', delta=d)

# ------------------------------------------------- pretzels B/C: sampled triples
# Candidates: odd a<=b<=c in 1..21 with any sign pattern; B sums <= 45,
# C allows a few larger sums (<= 63). Dedupe against A and each other.
ODD = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
cands = []
for ia, a in enumerate(ODD):
    for b in ODD[ia:]:
        for c in ODD[ODD.index(b):]:
            for sa in (1, -1):
                for sb in (1, -1):
                    for sc in (1, -1):
                        t = (sa * a, sb * b, sc * c)
                        if t in PRETZEL_A or tuple(sorted(t)) in [tuple(sorted(x)) for x in PRETZEL_A]:
                            continue
                        # twist knots P(1,1,n), n=+-3..+-21, are already added
                        # above; a (1,1,n) pretzel triple would duplicate one
                        if a == 1 and b == 1 and c in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21):
                            continue
                        cands.append(t)
RNG.shuffle(cands)
chosen_b, chosen_c = [], []
for t in cands:
    s = sum(abs(x) for x in t)
    if len(chosen_b) < 40 and s <= 45:
        chosen_b.append(t)
    elif len(chosen_c) < 54 and s <= 63:
        chosen_c.append(t)
    if len(chosen_b) == 40 and len(chosen_c) == 54:
        break
assert len(chosen_b) == 40 and len(chosen_c) == 54, (len(chosen_b), len(chosen_c))
for (p, q, r) in chosen_b:
    lines, label, d = pretzel_label_and_delta(p, q, r)
    add(lines, label, f'pretzel P({p},{q},{r})', delta=d)
for (p, q, r) in chosen_c:
    lines, label, d = pretzel_label_and_delta(p, q, r)
    add(lines, label, f'pretzel P({p},{q},{r})', delta=d)
print(f'cases so far: {len(cases)}', file=sys.stderr)

# ---------------------------------------------------------------- composites
TRE = opened(twist.torus_2q_braid(3))
FIG8 = opened(twist.pretzel(1, 1, -3))
FIVE2 = opened(twist.pretzel(1, 1, 3))
SIX1 = opened(twist.pretzel(1, 1, -5))    # 6_1
SEVEN2 = opened(twist.pretzel(1, 1, 5))   # 7_2
EIGHT1 = opened(twist.pretzel(1, 1, -7))  # 8_1
FIVE1 = opened(twist.torus_2q_braid(5))   # 5_1
SEVEN1 = opened(twist.torus_2q_braid(7))  # 7_1
TWIST9 = opened(twist.pretzel(1, 1, 9))   # 11-crossing twist knot
TWISTM9 = opened(twist.pretzel(1, 1, -9))  # 10-crossing twist knot
BASES = [('trefoil', TRE), ('figure-8', FIG8), ('5_2', FIVE2),
         ('6_1', SIX1), ('7_2', SEVEN2), ('8_1', EIGHT1),
         ('5_1', FIVE1), ('7_1', SEVEN1), ('twist9', TWIST9),
         ('twist-9', TWISTM9)]


def composite_sum(names):
    """Connected sum of the named base knots, left to right."""
    lines = dict(BASES)[names[0]]
    for nm in names[1:]:
        lines = twist.ascii_connected_sum(lines, dict(BASES)[nm])
    return lines


def add_composite(names):
    lines = composite_sum(names)
    desc = 'composite ' + ' # '.join(names)
    d = add(lines, 'knotted', desc)
    assert d != '1', f'{desc}: Delta=1, construction suspect'


# fixed showcase sums (the 200-case suite's 20, extended)
for (a, b, desc) in [('trefoil', 'trefoil', 'trefoil # trefoil'),
                     ('trefoil', 'figure-8', 'trefoil # figure-8'),
                     ('figure-8', 'figure-8', 'figure-8 # figure-8'),
                     ('trefoil', '5_2', 'trefoil # 5_2'),
                     ('figure-8', '5_2', 'figure-8 # 5_2'),
                     ('5_2', '5_2', '5_2 # 5_2'),
                     ('6_1', '6_1', '6_1 # 6_1'),
                     ('7_2', '8_1', '7_2 # 8_1')]:
    add_composite([a, b])
# sampled sums: 60 two-fold, 50 three-fold, 32 four-fold
names = [nm for nm, _ in BASES]
plan = [(2, 60), (3, 50), (4, 32)]
made = 0
for k, want in plan:
    got = 0
    guard = 0
    while got < want and guard < 10000:
        guard += 1
        pick = [RNG.choice(names) for _ in range(k)]
        try:
            add_composite(pick)
        except DuplicateDiagram:
            continue
        got += 1
        made += 1
    assert got == want, f'{k}-fold composites: got {got}, want {want}'
print(f'cases so far: {len(cases)}', file=sys.stderr)

# ---------------------------------------------------------------- grid helpers
BASE = {'tre': ([4, 0, 1, 2, 3], [1, 2, 3, 4, 0]), 'fig8': ([1, 3, 2, 5, 4, 0], [5, 0, 4, 3, 1, 2]), '5_2': ([0, 6, 5, 2, 1, 4, 3], [5, 4, 1, 0, 3, 2, 6])}


def grid_case(px, po, label, desc):
    op = open_top(grids.render(px, po))
    add(op, label, desc)


# ------------------------------------------------- scrambled unknots (proven)
# Small n0 grids have few distinct scrambles; retry on duplicates.
i = 0
attempts = 0
while i < 150 and attempts < 5000:
    attempts += 1
    n0 = RNG.choice([2, 3, 4, 5, 6, 7, 8, 10, 12])
    px, po = grids.scramble(*grids.trivial_grid(n0), RNG.randrange(5, 60), RNG)
    try:
        grid_case(px, po, 'straightened',
                  f'scrambled unknot #{i + 1} (grid moves from trivial, n0={n0})')
    except DuplicateDiagram:
        continue
    i += 1
assert i == 150, f'scrambled unknots: got {i}, want 150'

# ------------------------------------------- scrambled known knots (proven)
# NOTE: the 200-case suite's three literal base grids (tre/fig8/5_2) admit
# NO legal commutation moves, so its 20 "scrambled known knot" cases were
# just those 3 diagrams repeated. Here the scramble bases are random grids
# with Delta != 1 (proven knotted); commutation preserves knot type, and
# each such base yields thousands of distinct scrambles.
SCR_BASES = []
_guard = 0
while len(SCR_BASES) < 12 and _guard < 20000:
    _guard += 1
    _n = RNG.choice([7, 8, 9, 10])
    _px, _po = grids.random_grid(_n, RNG)
    _op = open_top(grids.render(_px, _po))
    _ok, _info = core.trace(_op)
    if not _ok:
        continue
    _d = core.delta_str(core.alexander_polynomial(_op))
    if _d != '1':
        SCR_BASES.append((_px, _po, _d, _n))
assert len(SCR_BASES) == 12, f'found {len(SCR_BASES)} scramble bases'
print(f'scramble bases: {[(b[3], b[2][:20]) for b in SCR_BASES]}', file=sys.stderr)
i = 0
attempts = 0
while i < 100 and attempts < 5000:
    attempts += 1
    bx, bo, bd, bn = SCR_BASES[i % len(SCR_BASES)]
    px, po = grids.scramble(bx, bo, RNG.randrange(5, 40), RNG)
    try:
        grid_case(px, po, 'knotted',
                  f'scrambled known knot #{i + 1} (base n={bn} Delta={bd}, grid moves preserve type)')
    except DuplicateDiagram:
        continue
    i += 1
assert i == 100, f'scrambled known knots: got {i}, want 100'

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ---------------------------------------------------------------- random grids
random_knotted = 0
random_unknown = 0
tries = 0
while random_knotted + random_unknown < 250 and tries < 100000:
    tries += 1
    n = RNG.choice([5, 6, 7, 8, 9, 10, 11, 12])
    px, po = grids.random_grid(n, RNG)
    op = open_top(grids.render(px, po))
    ok, info = core.trace(op)
    if not ok:
        continue
    d = core.delta_str(core.alexander_polynomial(op)) if info['ncross'] <= DELTA_MAX_CROSS else ''
    try:
        if d and d != '1':
            add(op, 'knotted', f'random grid n={n} (Delta={d})', delta=d)
            random_knotted += 1
        else:
            add(op, 'unknown', f'random grid n={n} (Delta=1, ground truth unknown)',
                delta=d or '')
            random_unknown += 1
    except DuplicateDiagram:
        continue
print(f'random grids: {random_knotted} knotted-by-Delta, {random_unknown} Delta=1 unknown',
      file=sys.stderr)

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------------------ dense large grids
i = 0
attempts = 0
while i < 200 and attempts < 5000:
    attempts += 1
    n = RNG.choice([20, 25, 30, 35, 40, 45, 50, 55, 58])
    ok = False
    for _ in range(200):
        px, po = grids.random_grid(n, RNG)
        op = open_top(grids.render(px, po))
        ok, info = core.trace(op)
        if ok:
            break
    assert ok, f'dense grid n={n} #{i + 1}: no single-component grid found'
    # Delta skipped: too slow at this size; ground truth unknown
    try:
        add(op, 'unknown', f'dense large grid n={n} (ground truth unknown)',
            delta='', compute_delta=False)
    except DuplicateDiagram:
        continue
    i += 1
assert i == 200, f'dense large grids: got {i}, want 200'

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------------- torus mirrors
for q in [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]:
    add(opened(twist.torus_2q_braid(q, over='I')), 'knotted',
        f'torus knot T(2,{q}) mirror (over=I)')

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ---------------------------------------------------------------- write outputs
assert len(cases) == 1000, f'got {len(cases)} cases, want 1000'
outdir = os.path.join(REPO, 'tests')
with open(os.path.join(outdir, 'uva11767-1000.in'), 'w') as f:
    for (lines, label, desc, d, ncross) in cases:
        f.write(f'{len(lines)} {len(lines[0])}\n')
        f.write('\n'.join(lines) + '\n')
    f.write('0 0\n')
with open(os.path.join(outdir, 'uva11767-1000.expected'), 'w') as f:
    for i, (lines, label, desc, d, ncross) in enumerate(cases, 1):
        f.write(f'Case {i}: {label}  # {desc} | crossings={ncross}'
                + (f' | Delta={d}' if d else '') + '\n')
nkn = sum(1 for c in cases if c[1] == 'knotted')
nstr = sum(1 for c in cases if c[1] == 'straightened')
nunk = sum(1 for c in cases if c[1] == 'unknown')
print(f'1000 cases: {nkn} knotted, {nstr} straightened, {nunk} unknown', file=sys.stderr)
print(f'max size: {max(len(c[0]) for c in cases)}x{max(len(c[0][0]) for c in cases)}; '
      f'max crossings: {max(c[4] for c in cases)}', file=sys.stderr)
