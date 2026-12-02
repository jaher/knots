#!/usr/bin/env python3
"""Run each solver on each case of tests/uva11767-1000.in separately.

Per-case runs give exact per-case runtimes and enforce the 10 s per-case
limit (a whole-file run would hide a single slow case). Outputs are
renumbered to the global case number and written to
tests/uva11767-1000-<prog>.out, one line per case.
Usage: run1000.py <bindir>   (bindir holds uva11767-alexander etc.)
Prints a timing summary to stdout; exits nonzero on any timeout or crash.
"""
import subprocess
import sys
import time
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
IN = os.path.join(REPO, 'tests', 'uva11767-1000.in')
TIMEOUT = 10.0


def parse_cases(path):
    lines = open(path).read().splitlines()
    cases = []
    i = 0
    while True:
        r, c = map(int, lines[i].split())
        if r == 0 and c == 0:
            break
        cases.append(lines[i:i + 1 + r])
        i += 1 + r
    return cases


def main():
    bindir = sys.argv[1]
    cases = parse_cases(IN)
    print(f'{len(cases)} cases', file=sys.stderr)
    progs = ['alexander', 'hybrid', 'dynnikov']
    # also include cuda if its binary was built alongside (not required)
    if os.path.exists(os.path.join(bindir, 'uva11767-cuda')):
        progs.append('cuda')
    results = {}
    for prog in progs:
        exe = os.path.join(bindir, f'uva11767-{prog}')
        out_lines = []
        times = []
        timeouts = []
        crashes = []
        t_start = time.time()
        for idx, case in enumerate(cases, 1):
            inp = '\n'.join(case) + '\n0 0\n'
            t0 = time.time()
            try:
                p = subprocess.run([exe], input=inp, capture_output=True,
                                   text=True, timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                timeouts.append(idx)
                out_lines.append(f'Case {idx}: TIMEOUT')
                times.append(TIMEOUT)
                continue
            dt = time.time() - t0
            times.append(dt)
            if p.returncode != 0:
                crashes.append((idx, p.returncode, p.stderr.strip()[:200]))
                out_lines.append(f'Case {idx}: CRASH rc={p.returncode}')
                continue
            line = p.stdout.strip().splitlines()
            assert len(line) == 1 and line[0].startswith('Case 1: '), \
                f'{prog} case {idx}: unexpected output {line!r}'
            out_lines.append(f'Case {idx}: ' + line[0][len('Case 1: '):])
        total = time.time() - t_start
        out_path = os.path.join(REPO, 'tests', f'uva11767-1000-{prog}.out')
        with open(out_path, 'w') as f:
            f.write('\n'.join(out_lines) + '\n')
        slow = sorted(range(len(times)), key=lambda k: -times[k])[:5]
        print(f'{prog}: whole-file {total:.1f}s '
              f'(sum of per-case {sum(times):.1f}s); '
              f'slowest cases: {[(i + 1, round(times[i], 2)) for i in slow]}; '
              f'timeouts: {timeouts or "none"}; '
              f'crashes: {crashes or "none"}')
        results[prog] = (out_lines, times, timeouts, crashes)
    bad = [(p, r[2], r[3]) for p, r in results.items() if r[2] or r[3]]
    if bad:
        print(f'FAILURES: {bad}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
