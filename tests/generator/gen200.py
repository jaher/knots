#!/usr/bin/env python3
"""Generate the 200-case UVa 11767 test suite (tests/uva11767-200.in).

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
Python Alexander computation (dense grids) -- those rely on the three-way
agreement of the three solvers. Never faked: a case is included only if it
traces as a single valid string.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import grids
import twist
from grids import open_top

RNG = random.Random(20261201)
MAX_RC = 120
DELTA_MAX_CROSS = 120  # skip the (slow) Python Alexander computation above this

cases = []  # (lines, label, description, delta_str or '')


def add(lines, label, desc, delta='', compute_delta=True):
    """Validate and append one open-string diagram."""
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


def opened(lines):
    return open_top(lines)


def label_knotted(desc):
    return 'knotted'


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
for n in [3, 5, 7, 9, 11, 13, 15]:
    add(opened(twist.pretzel(1, 1, n)), 'knotted', f'twist knot P(1,1,{n})')
for n in [-3, -5, -7, -9, -11, -13, -15]:
    add(opened(twist.pretzel(1, 1, n)), 'knotted', f'twist knot P(1,1,{n})')

# ---------------------------------------------------------------- pretzels
for (p, q, r) in [(-3, 5, 7), (-5, 7, 17), (3, 5, 7), (1, 3, 3), (5, 5, 5),
                  (3, 3, 5), (1, 3, 5), (3, 3, 7), (-3, 3, 5), (1, 5, 7)]:
    add(opened(twist.pretzel(p, q, r)), 'knotted', f'pretzel P({p},{q},{r})')

# ---------------------------------------------------------------- composites
TRE = opened(twist.torus_2q_braid(3))
FIG8 = opened(twist.pretzel(1, 1, -3))
FIVE2 = opened(twist.pretzel(1, 1, 3))
for (a, b, desc) in [(TRE, TRE, 'trefoil # trefoil'),
                     (TRE, FIG8, 'trefoil # figure-8'),
                     (FIG8, FIG8, 'figure-8 # figure-8'),
                     (TRE, FIVE2, 'trefoil # 5_2'),
                     (FIG8, FIVE2, 'figure-8 # 5_2'),
                     (FIVE2, FIVE2, '5_2 # 5_2'),
                     (TRE, twist.ascii_connected_sum(TRE, TRE), 'trefoil # trefoil # trefoil'),
                     (TRE, twist.ascii_connected_sum(FIG8, FIVE2), 'trefoil # figure-8 # 5_2')]:
    add(twist.ascii_connected_sum(a, b), 'knotted', f'composite {desc}')

# ---------------------------------------------------------------- grid helpers
# Base knot grids (trefoil, figure-8, 5_2), found once by random search
# and embedded as literals so the generator is fully deterministic.
BASE = {'tre': ([4, 0, 1, 2, 3], [1, 2, 3, 4, 0]), 'fig8': ([1, 3, 2, 5, 4, 0], [5, 0, 4, 3, 1, 2]), '5_2': ([0, 6, 5, 2, 1, 4, 3], [5, 4, 1, 0, 3, 2, 6])}
print('base grids loaded', file=sys.stderr)


def grid_case(px, po, label, desc):
    op = open_top(grids.render(px, po))
    add(op, label, desc)


print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------- scrambled unknots (proven)
for i in range(30):
    n0 = RNG.choice([2, 3, 4, 5, 6, 7, 8, 10, 12])
    px, po = grids.scramble(*grids.trivial_grid(n0), RNG.randrange(5, 60), RNG)
    grid_case(px, po, 'straightened',
              f'scrambled unknot #{i + 1} (grid moves from trivial, n0={n0})')

# ------------------------------------------- scrambled known knots (proven)
for i in range(20):
    name = ['tre', 'fig8', '5_2'][i % 3]
    px, po = grids.scramble(*BASE[name], RNG.randrange(5, 40), RNG)
    grid_case(px, po, 'knotted',
              f'scrambled {name} #{i // 3 + 1} (grid moves preserve type)')

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ---------------------------------------------------------------- random grids
random_knotted = 0
random_unknown = 0
tries = 0
while random_knotted + random_unknown < 40 and tries < 20000:
    tries += 1
    n = RNG.choice([5, 6, 7, 8, 9, 10, 11, 12])
    px, po = grids.random_grid(n, RNG)
    op = open_top(grids.render(px, po))
    ok, info = core.trace(op)
    if not ok:
        continue
    d = core.delta_str(core.alexander_polynomial(op)) if info['ncross'] <= DELTA_MAX_CROSS else ''
    if d and d != '1':
        add(op, 'knotted', f'random grid n={n} (Delta={d})', delta=d)
        random_knotted += 1
    else:
        add(op, 'unknown', f'random grid n={n} (Delta=1, ground truth unknown)',
            delta=d or '')
        random_unknown += 1
print(f'random grids: {random_knotted} knotted-by-Delta, {random_unknown} Delta=1 unknown',
      file=sys.stderr)

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------------------ dense large grids
for i in range(30):
    n = RNG.choice([20, 25, 30, 35, 40, 45, 50, 55, 58])
    for _ in range(200):
        px, po = grids.random_grid(n, RNG)
        op = open_top(grids.render(px, po))
        ok, info = core.trace(op)
        if ok:
            break
    assert ok, f'dense grid n={n} #{i + 1}: no single-component grid found'
    # Delta skipped: too slow at this size; ground truth unknown
    add(op, 'unknown', f'dense large grid n={n} (ground truth unknown)',
        delta='', compute_delta=False)

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------------- torus mirrors + extras
for q in [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]:
    add(opened(twist.torus_2q_braid(q, over='I')), 'knotted',
        f'torus knot T(2,{q}) mirror (over=I)')
for (p, q, r) in [(3, 3, 3), (1, 1, 17), (1, 1, -17), (1, 3, 7), (3, 5, 9),
                  (-3, 7, 9), (1, 5, 9), (3, 7, 7), (5, 7, 7), (-5, 5, 9)]:
    add(opened(twist.pretzel(p, q, r)), 'knotted', f'pretzel P({p},{q},{r})')

print(f'cases so far: {len(cases)}', file=sys.stderr)
# ------------------------------------------------------------ more composites
TRIPLE_TRE = twist.ascii_connected_sum(TRE, twist.ascii_connected_sum(TRE, TRE))
for (a, b, desc) in [
        (TRE, twist.ascii_connected_sum(TRE, FIG8), 'trefoil # trefoil # figure-8'),
        (FIG8, twist.ascii_connected_sum(FIG8, FIG8), 'figure-8 # figure-8 # figure-8'),
        (TRE, twist.ascii_connected_sum(FIVE2, FIG8), 'trefoil # 5_2 # figure-8'),
        (FIVE2, twist.ascii_connected_sum(FIVE2, FIVE2), '5_2 # 5_2 # 5_2'),
        (TRE, twist.ascii_connected_sum(TRE, FIVE2), 'trefoil # trefoil # 5_2'),
        (FIG8, twist.ascii_connected_sum(TRE, FIG8), 'figure-8 # trefoil # figure-8'),
        (TRIPLE_TRE, TRE, 'trefoil # trefoil # trefoil # trefoil'),
        (TRIPLE_TRE, FIG8, 'trefoil # trefoil # trefoil # figure-8'),
        (twist.ascii_connected_sum(TRE, FIG8), twist.ascii_connected_sum(FIVE2, FIG8),
         '(trefoil # figure-8) # (5_2 # figure-8)'),
        (twist.ascii_connected_sum(TRE, TRE), twist.ascii_connected_sum(FIG8, FIG8),
         '(trefoil # trefoil) # (figure-8 # figure-8)'),
        (twist.ascii_connected_sum(TRE, FIVE2), twist.ascii_connected_sum(TRE, FIVE2),
         '(trefoil # 5_2) # (trefoil # 5_2)'),
        (twist.ascii_connected_sum(FIG8, FIVE2), twist.ascii_connected_sum(FIG8, FIVE2),
         '(figure-8 # 5_2) # (figure-8 # 5_2)')]:
    add(twist.ascii_connected_sum(a, b), 'knotted', f'composite {desc}')

# ---------------------------------------------------------------- write outputs
assert len(cases) == 200, f'got {len(cases)} cases, want 200'
outdir = os.path.join(REPO, 'tests')
with open(os.path.join(outdir, 'uva11767-200.in'), 'w') as f:
    for (lines, label, desc, d, ncross) in cases:
        f.write(f'{len(lines)} {len(lines[0])}\n')
        f.write('\n'.join(lines) + '\n')
    f.write('0 0\n')
with open(os.path.join(outdir, 'uva11767-200.expected'), 'w') as f:
    for i, (lines, label, desc, d, ncross) in enumerate(cases, 1):
        f.write(f'Case {i}: {label}  # {desc} | crossings={ncross}'
                + (f' | Delta={d}' if d else '') + '\n')
nkn = sum(1 for c in cases if c[1] == 'knotted')
nstr = sum(1 for c in cases if c[1] == 'straightened')
nunk = sum(1 for c in cases if c[1] == 'unknown')
print(f'200 cases: {nkn} knotted, {nstr} straightened, {nunk} unknown', file=sys.stderr)
print(f'max size: {max(len(c[0]) for c in cases)}x{max(len(c[0][0]) for c in cases)}; '
      f'max crossings: {max(c[4] for c in cases)}', file=sys.stderr)
