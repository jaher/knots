#!/usr/bin/env python3
"""Run each solver on each case of tests/uva11767-classic.in separately.

Per-case runs give exact per-case runtimes and enforce the 10 s per-case
limit (a whole-file run would hide a single slow case). Outputs are
renumbered to the global case number and written to
tests/uva11767-classic-<prog>.out, one line per case. Also compares
against tests/uva11767-classic.expected and prints the agreement.
Usage: run_classic.py <bindir>   (bindir holds uva11767-alexander etc.)
Prints a timing summary to stdout; exits nonzero on any timeout or crash.
"""
import subprocess
import sys
import time
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
IN = os.path.join(REPO, 'tests', 'uva11767-classic.in')
EXPECTED = os.path.join(REPO, 'tests', 'uva11767-classic.expected')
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


def expected_labels():
    labels = {}
    for ln in open(EXPECTED):
        # 'Case N: knotted  # ...'
        head = ln.split('#')[0].strip()
        num, verdict = head.split(':', 1)
        labels[int(num.split()[1])] = verdict.strip()
    return labels


def main():
    bindir = sys.argv[1]
    cases = parse_cases(IN)
    print(f'{len(cases)} cases', file=sys.stderr)
    progs = ['alexander', 'hybrid', 'dynnikov']
    # also include cuda if its binary was built alongside (not required)
    if os.path.exists(os.path.join(bindir, 'uva11767-cuda')):
        progs.append('cuda')
    expected = expected_labels()
    all_out = {}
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
        out_path = os.path.join(REPO, 'tests', f'uva11767-classic-{prog}.out')
        with open(out_path, 'w') as f:
            f.write('\n'.join(out_lines) + '\n')
        all_out[prog] = [ln.split(': ', 1)[1] for ln in out_lines]
        slow = sorted(range(len(times)), key=lambda k: -times[k])[:3]
        print(f'{prog}: whole-file {total:.1f}s '
              f'(sum of per-case {sum(times):.1f}s); '
              f'slowest cases: {[(i + 1, round(times[i], 2)) for i in slow]}; '
              f'timeouts: {timeouts or "none"}; '
              f'crashes: {crashes or "none"}')
    # agreement vs expected
    n = len(cases)
    agree = sum(1 for i in range(1, n + 1)
                if all(all_out[p][i - 1] == expected[i] for p in progs))
    print(f'\nAll-solver agreement with expected: {agree}/{n}')
    for p in progs:
        ok = sum(1 for i in range(1, n + 1) if all_out[p][i - 1] == expected[i])
        bad = [i for i in range(1, n + 1) if all_out[p][i - 1] != expected[i]]
        print(f'  {p}: {ok}/{n} correct' + (f' (wrong: {bad})' if bad else ''))
    if agree != n:
        sys.exit(1)


if __name__ == '__main__':
    main()
