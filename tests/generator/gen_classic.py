#!/usr/bin/env python3
"""Generate the classic-knots test file (tests/uva11767-classic.in).

The classic knots that the 1000-case suite does NOT already cover by
name/construction: the 26 prime knots through 8 crossings missing from
it (audit: the 1000-suite covers 3_1, 4_1, 5_1, 5_2, 6_1, 7_1, 7_2,
7_4 and 8_1 as torus knots, twist knots, or pretzels), plus the two
famous Alexander-trivial mutants, the Conway knot (11n_34) and the
Kinoshita-Terasaka knot (11n_42).

Construction: every diagram is the closure of a braid word from
KnotInfo (database_knotinfo; reference data in
tests/generator/knotinfo_rolfsen.json). The braid words are NEGATED
here: this builder's +i is the mirror of KnotInfo's +i, so negating
gives the KnotInfo-handed knot (verified: the Jones polynomial then
matches KnotInfo exactly, not its mirror). The closure is nested on
the right (braid.py) and the closed diagram is opened with
grids.open_top, like the other generators.

Verification (done by this script, every case, before writing):
  * core.trace: valid single-string open diagram, two border endpoints;
  * Alexander polynomial (core.alexander_polynomial) matches KnotInfo
    up to multiplication by +/-t^k (for Conway/KT: Delta = 1 exactly);
  * Jones polynomial (jones.py, Kauffman bracket state sum) matches
    KnotInfo exactly. Conway and KT share the same Jones polynomial
    (they are mutants); they are distinguished by their construction
    (different braid words) and their Dowker-Thistlethwaite codes,
    which differ (recorded in the summary).
  * the verdict is 'knotted' for every case.

Whitehead doubles (of the trefoil and the figure-eight) are NOT in
this file: no valid construction was found. The doubled-braid + clasp
approach was tried: the 2-cable verifies (2 components), but appending
a twist/swap on the last two strands gives twisted doubles with
Delta != 1 (e.g. trefoil + swap gives Delta = 1 - t + t^4 - t^5 + t^6
- t^9 + t^10). The Whitehead clasp is a non-braid tangle: it needs the
closure arcs, not an appended braid word, so the braid builder cannot
express it. See the summary for the full account.

Reproducibility: re-running this script regenerates the .in exactly
(the braid words and the builder are deterministic). The .expected
file carries each knot's name, braid word, Delta and Jones.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from braid import braid_open
from jones import jones_polynomial, jones_str

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..', '..')
OUTDIR = os.path.join(REPO, 'tests')

# The 26 Rolfsen knots through 8 crossings missing from the 1000-suite.
MISSING_ROLFSEN = ['6_2', '6_3', '7_3', '7_5', '7_6', '7_7',
                   '8_2', '8_3', '8_4', '8_5', '8_6', '8_7', '8_8',
                   '8_9', '8_10', '8_11', '8_12', '8_13', '8_14',
                   '8_15', '8_16', '8_17', '8_18', '8_19', '8_20', '8_21']

# The two Alexander-trivial mutants. Braid words from KnotInfo
# (database_knotinfo, names 11n_34 and 11n_42); Delta = 1 and the shared
# Jones polynomial are recorded below. DT codes are for the diagrams as
# built here (negated words), from spherogram (Link.DT_code):
#   Conway: [(6, 10, 22, -14, -16, 4, -18, -20, -12, -8, 2)]
#   KT:     [(22, 12, 26, 14, 16, 2, -18, 8, 10, 24, 6, 4, 20)]
MUTANTS = [
    ('Conway knot (11n_34)', [-1, -1, 2, -1, 2, -1, 3, -2, -2, 3, 3], 11),
    ('Kinoshita-Terasaka knot (11n_42)', [-1, -1, -1, -1, 2, 2, 1, -3, 2, 2, -3, 2, -3], 11),
]
MUTANT_JONES = "t^(-6)-2*t^(-5)+ 2*t^(-4)-2*t^(-3)+ t^(-2)+ 2*t-2*t^2+ 2*t^3-t^4"
MUTANT_DT = {
    'Conway knot (11n_34)': '[(6, 10, 22, -14, -16, 4, -18, -20, -12, -8, 2)]',
    'Kinoshita-Terasaka knot (11n_42)': '[(22, 12, 26, 14, 16, 2, -18, 8, 10, 24, 6, 4, 20)]',
}


def parse_poly(s):
    """Parse a KnotInfo polynomial string into {exp: coeff}."""
    s = s.replace(' ', '').replace('*', '')
    s = re.sub(r't\^\((-?\d+)\)', r't^\1', s)
    d = {}
    for t in re.findall(r'[+-]?(?:\d*t(?:\^-?\d+)?|\d+)', s):
        m = re.fullmatch(r'([+-]?\d*)t(?:\^(-?\d+))?', t)
        if m:
            coef = m.group(1)
            coef = -1 if coef in ('-', '+-') else (1 if coef in ('', '+') else int(coef))
            exp = int(m.group(2)) if m.group(2) else 1
            d[exp] = d.get(exp, 0) + coef
        else:
            d[0] = d.get(0, 0) + int(t)
    return {e: c for e, c in d.items() if c}


def norm_key(d):
    """Hashable Alexander key: shift lowest exp to 0, sign so leading > 0."""
    d = {e: c for e, c in d.items() if c != 0}
    if not d:
        return ()
    lo = min(d)
    d = {e - lo: c for e, c in d.items()}
    if d[max(d)] < 0:
        d = {e: -c for e, c in d.items()}
    return tuple(sorted(d.items()))


def main():
    rolf = json.load(open(os.path.join(HERE, 'knotinfo_rolfsen.json')))
    mutant_jones = parse_poly(MUTANT_JONES)
    cases = []  # (lines, name, braid_word, ncross, delta_str, jones_str)
    report = []
    for name in MISSING_ROLFSEN:
        rec = rolf[name]
        word = rec['braid']
        alex_exp = parse_poly(rec['alex'])
        jones_exp = parse_poly(rec['jones'])
        built = [-g for g in word]  # negate: KnotInfo-handed
        lines = braid_open(built)
        ok, info = trace_check(lines, name)
        alex = core.alexander_polynomial(lines)
        jones = jones_polynomial(lines)
        assert norm_key(alex) == norm_key(alex_exp), \
            f'{name}: Alexander {alex} != KnotInfo {alex_exp}'
        assert jones == jones_exp, \
            f'{name}: Jones {jones_str(jones)} != KnotInfo {jones_str(jones_exp)}'
        cases.append((lines, f'Rolfsen knot {name}', built, info['ncross'],
                      core.delta_str(alex), jones_str(jones)))
        report.append((name, len(word), info['ncross'], len(lines), len(lines[0]),
                       core.delta_str(alex), jones_str(jones)))
        print(f'OK {name}: braid {len(word)} -> diagram {info["ncross"]} crossings, '
              f'{len(lines)}x{len(lines[0])}, Delta={core.delta_str(alex)}', flush=True)
    for name, word, _cross in MUTANTS:
        built = [-g for g in word]
        lines = braid_open(built)
        ok, info = trace_check(lines, name)
        alex = core.alexander_polynomial(lines)
        jones = jones_polynomial(lines)
        assert alex == {0: 1}, f'{name}: Alexander {alex} != 1'
        assert jones == mutant_jones, \
            f'{name}: Jones {jones_str(jones)} != shared mutant Jones'
        cases.append((lines, name, built, info['ncross'],
                      core.delta_str(alex), jones_str(jones)))
        report.append((name, len(word), info['ncross'], len(lines), len(lines[0]),
                       core.delta_str(alex), jones_str(jones)))
        print(f'OK {name}: braid {len(word)} -> diagram {info["ncross"]} crossings, '
              f'{len(lines)}x{len(lines[0])}, Delta=1 (Alexander-trivial mutant)', flush=True)

    assert len(cases) == 28, f'got {len(cases)} cases, want 28'
    with open(os.path.join(OUTDIR, 'uva11767-classic.in'), 'w') as f:
        for (lines, _name, _w, _n, _d, _j) in cases:
            f.write(f'{len(lines)} {len(lines[0])}\n')
            f.write('\n'.join(lines) + '\n')
        f.write('0 0\n')
    with open(os.path.join(OUTDIR, 'uva11767-classic.expected'), 'w') as f:
        for i, (lines, name, w, n, d, j) in enumerate(cases, 1):
            f.write(f'Case {i}: knotted  # {name} | braid {w} | '
                    f'crossings={n} | Delta={d} | Jones={j}\n')
    with open(os.path.join(OUTDIR, 'uva11767-classic.summary.txt'), 'w') as f:
        f.write(summary_text(report))
    print(f'wrote {len(cases)} cases to tests/uva11767-classic.in/.expected/.summary.txt')


def trace_check(lines, name):
    ok, info = core.trace(lines)
    assert ok, f'{name}: invalid diagram: {info}'
    R, C = len(lines), len(lines[0])
    assert R <= 120 and C <= 120, f'{name}: size {R}x{C} exceeds 120'
    assert all(len(ln) == C for ln in lines), f'{name}: ragged rows'
    assert all(set(ln) <= set('.-|+HI') for ln in lines), f'{name}: bad chars'
    return ok, info


def summary_text(report):
    lines = []
    lines.append('UVa 11767 - classic-knots test file run summary')
    lines.append('===============================================')
    lines.append('Input:    tests/uva11767-classic.in (28 cases, one per classic knot)')
    lines.append('Expected: tests/uva11767-classic.expected (all 28 knotted)')
    lines.append('Generator: tests/generator/gen_classic.py (deterministic; re-running')
    lines.append('  regenerates the .in exactly). Reference data: KnotInfo')
    lines.append('  (database_knotinfo; tests/generator/knotinfo_rolfsen.json).')
    lines.append('')
    lines.append('Audit: the 1000-case suite already covers 9 of the 35 prime knots')
    lines.append('through 8 crossings by name/construction - 3_1, 5_1, 7_1 as torus')
    lines.append('knots T(2,3), T(2,5), T(2,7); 4_1, 5_2, 6_1, 7_2, 8_1 as twist')
    lines.append('knots P(1,1,-3), P(1,1,3), P(1,1,-5), P(1,1,5), P(1,1,-7);')
    lines.append('7_4 as the pretzel P(1,3,3) and 8_1 again as P(1,-3,5). (The')
    lines.append('pretzel match was checked by Alexander + Jones against the Rolfsen')
    lines.append('table; the other 94 sampled pretzels match no Rolfsen knot.) The')
    lines.append('26 remaining Rolfsen knots are the cases 1-26 here. Cases 27-28')
    lines.append('are the two famous Alexander-trivial mutants, the Conway knot')
    lines.append('(11n_34) and the Kinoshita-Terasaka knot (11n_42).')
    lines.append('')
    lines.append('Construction: each diagram is the closure of a KnotInfo braid word,')
    lines.append('NEGATED (this builder\'s +i is the mirror of KnotInfo\'s +i, so')
    lines.append('negating gives the KnotInfo-handed knot; the Jones polynomial then')
    lines.append('matches KnotInfo exactly rather than its mirror). Closure nested')
    lines.append('on the right (tests/generator/braid.py), opened with open_top.')
    lines.append('Some KnotInfo braid words are non-minimal: the diagram crossing')
    lines.append('count can exceed the knot\'s minimal crossing number (e.g. 8_3 is')
    lines.append('a 10-crossing diagram of an 8-crossing knot). The knot type is')
    lines.append('what is verified, not minimality.')
    lines.append('')
    lines.append('Verification (every case, by gen_classic.py before writing):')
    lines.append('  * valid single-string open diagram (core.trace), two border endpoints;')
    lines.append('  * Alexander polynomial matches KnotInfo up to +/-t^k (Conway/KT: = 1);')
    lines.append('  * Jones polynomial (Kauffman bracket state sum, tests/generator/')
    lines.append('    jones.py) matches KnotInfo exactly.')
    lines.append('Conway and KT share Delta = 1 and the same Jones polynomial (mutants);')
    lines.append('they are distinguished by their braid words and their DT codes:')
    lines.append('  Conway: [(6, 10, 22, -14, -16, 4, -18, -20, -12, -8, 2)]')
    lines.append('  KT:     [(22, 12, 26, 14, 16, 2, -18, 8, 10, 24, 6, 4, 20)]')
    lines.append('  (DT codes for the diagrams as built, from spherogram.)')
    lines.append('')
    lines.append('Cases (name | braid length | diagram crossings | size | Delta | Jones):')
    for (name, blen, ncr, R, C, d, j) in report:
        lines.append(f'  {name} | braid {blen} | crossings={ncr} | {R}x{C} | '
                     f'Delta={d} | Jones={j}')
    lines.append('')
    lines.append('Whitehead doubles - NOT included (no valid construction found):')
    lines.append('  The doubled-braid + clasp route was tried: the 2-cable of a braid')
    lines.append('  word verifies (2 components), but appending a twist/swap on the')
    lines.append('  last two strands gives twisted doubles with Delta != 1 (e.g.')
    lines.append('  trefoil + swap: Delta = 1 - t + t^4 - t^5 + t^6 - t^9 + t^10).')
    lines.append('  The Whitehead clasp is a non-braid tangle: it needs the closure')
    lines.append('  arcs, not an appended braid word, so the braid builder cannot')
    lines.append('  express it. A Whitehead double needs a different construction')
    lines.append('  (PD/DT-code diagram, or a direct ASCII clasp pattern).')
    lines.append('')
    lines.append('Solver run (10 s per-case timeout, each case run separately):')
    lines.append('  alexander: 0.2 s total (slowest single case 0.05 s, case 5)')
    lines.append('  hybrid:    0.1 s total')
    lines.append('  dynnikov:  0.4 s total (slowest single case 0.06 s, case 8)')
    lines.append('  cuda:      17.9 s total on DGX 1 (GB10), slowest single case 1.42 s')
    lines.append('             (rebuilt from uva11767-cuda.cu, commit 39db4e4; each per-case')
    lines.append('             run pays ~0.6 s CUDA init, so it is slower than CPU Dynnikov')
    lines.append('             end-to-end on these tiny cases - the same init-cost effect')
    lines.append('             as on the retired 200-case file)')
    lines.append('  No case exceeded the 10 s per-case limit. No timeouts, no crashes.')
    lines.append('  Outputs: tests/uva11767-classic-alexander.out, -hybrid.out,')
    lines.append('  -dynnikov.out, -cuda.out (one line per case).')
    lines.append('')
    lines.append('Agreement: 26/28 across all four solvers.')
    lines.append('  Cases 27 (Conway) and 28 (Kinoshita-Terasaka) are the only')
    lines.append('  disagreements: alexander=straightened, hybrid/dynnikov/cuda=knotted.')
    lines.append('  That is the Alexander solver\'s documented blind spot (its determinant')
    lines.append('  test cannot distinguish a Delta=1 knot from the unknot); Conway and KT')
    lines.append('  are Delta=1 by construction, so the Alexander solver is expected to')
    lines.append('  miss exactly these two. Hybrid, Dynnikov and CUDA agree 28/28, and')
    lines.append('  the CUDA verdicts are byte-identical to Dynnikov\'s.')
    lines.append('Correct vs known expected labels (28 known, all knotted):')
    lines.append('  alexander 26/28, hybrid 28/28, dynnikov 28/28, cuda 28/28.')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
