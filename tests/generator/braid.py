"""Build ASCII knot diagrams from braid words (closure of a braid).

A braid word is a list of signed generator indices (KnotInfo/Sage
convention: +i means strand i crosses OVER strand i+1, -i means under;
strands numbered 1..n, braid flowing downward). Each generator occupies
a 5-row band (the twist_crossing geometry from twist.py: the left
strand turns right along the crossing row, the right strand jogs left
and passes vertically through the crossing cell). Strand columns are
tracked by position and spaced S=10 apart, so gaps stay >= 2 through
any run of equal generators in our words (max run 5 on 3+ strands).

The closure is nested on the right: position j connects bottom-to-top
via margin column M_j (larger j = inner arc), top row T_j = 2j, bottom
row B_j = R_end + 1 + 2*(n-1-j). Nesting (larger j inner) is what keeps
the closure arcs from crossing each other or the entry strands. The
closed diagram is opened with grids.open_top, like the other generators.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import Canvas
from grids import open_top

SPACING = 10


def _crossing(cv, r, a, b, over):
    """One braid crossing in rows r..r+4. Strands enter vertically at
    (r, a) and (r, b) and exit vertically at (r+4, a) and (r+4, b+1):
    the left-entering strand turns right along the crossing row and
    exits at b+1; the right-entering strand jogs left, passes vertically
    through the crossing cell, jogs left again and exits at a."""
    assert b - a >= 2, f'crossing gap {b - a} < 2 at cols {a},{b}'
    assert over in 'HI'
    cv.set(r, a, '|')
    cv.set(r + 1, a, '+')
    cv.set(r + 1, a + 1, over)
    cv.set(r + 1, b + 1, '+')
    cv.set(r, b, '+')
    cv.set(r, a + 1, '+')
    cv.set(r + 3, a + 1, '+')
    cv.set(r + 3, a, '+')
    cv.hseg(r + 1, a, b + 1)
    cv.vseg(b + 1, r + 2, r + 4)
    cv.hseg(r, a + 1, b)
    cv.vseg(a + 1, r, r + 3)
    cv.hseg(r + 3, a, a + 1)
    cv.vseg(a, r + 4, r + 4)


def braid_closure(word, spacing=SPACING):
    """Closure of the braid `word` (list of signed generator indices,
    1-based). Returns a CLOSED diagram (list of strings)."""
    assert word, 'empty braid word'
    n = max(abs(g) for g in word) + 1
    assert n >= 2
    L = len(word)
    # rows: top arcs at 0..2(n-1); first band starts at F
    F = 2 * (n - 1) + 2
    R_end = F + 5 * L - 1  # last row of the last band
    B0 = R_end + 1 + 2 * (n - 1)  # outermost (position 0) bottom row
    total_rows = B0 + 1
    # columns: strand positions start at 0, S, 2S, ...; margins to the right
    cols = [j * spacing for j in range(n)]
    # final strand columns after the braid (upper bound: drift <= L)
    max_col = (n - 1) * spacing + L
    M0 = max_col + 2 * n  # outermost margin column (position 0)
    width = M0 + 1
    cv = Canvas(total_rows, width)
    # braid bands: strands not involved in a crossing run straight down
    # through the band (otherwise they would be missing from those rows
    # and the diagram would fall apart into several endpoints).
    cur = list(cols)
    for k, g in enumerate(word):
        i = abs(g) - 1
        a, b = cur[i], cur[i + 1]
        over = 'H' if g > 0 else 'I'
        _crossing(cv, F + 5 * k, a, b, over)
        for j in range(n):
            if j not in (i, i + 1):
                cv.vseg(cur[j], F + 5 * k, F + 5 * k + 4)
        cur[i], cur[i + 1] = a, b + 1
    # bottom exits: strands vertical at cur[j] from R_end down to B_j
    for j in range(n):
        Bj = R_end + 1 + 2 * (n - 1 - j)
        cv.vseg(cur[j], R_end, Bj - 1)
    # closure arcs: position j via margin M_j, top row T_j = 2j, bottom B_j
    for j in range(n):
        Mj = M0 - 2 * j
        Tj = 2 * j
        Bj = R_end + 1 + 2 * (n - 1 - j)
        # bottom arc: (Bj, cur[j]) -> (Bj, Mj)
        cv.set(Bj, cur[j], '+')
        cv.set(Bj, Mj, '+')
        cv.hseg(Bj, cur[j], Mj)
        # right margin vertical: (Tj+1, Mj) .. (Bj-1, Mj) (corners are '+')
        cv.vseg(Mj, Tj + 1, Bj - 1)
        # top arc: (Tj, j*spacing) -> (Tj, Mj)
        cv.set(Tj, j * spacing, '+')
        cv.set(Tj, Mj, '+')
        cv.hseg(Tj, j * spacing, Mj)
        # entry vertical: (Tj, j*spacing) down to F
        cv.vseg(j * spacing, Tj + 1, F - 1)
    return cv.lines()


def braid_open(word, spacing=SPACING):
    """Braid closure opened into the problem's open-string format
    (two endpoints on the top border)."""
    return open_top(braid_closure(word, spacing))
