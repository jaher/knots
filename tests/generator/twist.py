"""Twist regions, torus knots T(2,q), pretzel knots P(p,q,r), twist knots,
built directly on an ASCII canvas. A twist crossing occupies 4 rows x (s+2)
cols for entry spacing s; entry columns (a, b), crossing cell (r+1, a+1).
Pattern Q: 'H' cell (left strand over). Pattern P: 'I' cell (right over).
The cell layout is identical; only the crossing char differs."""
from core import Canvas
from grids import open_top

def twist_crossing(cv, r, a, b, over='H'):
    """One half-twist. Strands enter vertically at columns a (left) and b
    (right) above row r, exit vertically at columns a and b+1 below row r+3
    (swapped: the left-entering strand exits at b+1, right-entering at a)."""
    assert over in 'HI'
    # corners and crossing first, then fill runs (hseg/vseg only fill '.')
    cv.set(r, a, '|')  # left strand passes vertically through row r
    cv.set(r + 1, a, '+')
    cv.set(r + 1, a + 1, over)
    cv.set(r + 1, b + 1, '+')
    cv.set(r, b, '+')
    cv.set(r, a + 1, '+')
    cv.set(r + 3, a + 1, '+')
    cv.set(r + 3, a, '+')
    # left strand: down col a, right at row r+1, down col b+1
    cv.vseg(a, 0, r + 1) if False else None
    cv.hseg(r + 1, a, b + 1)
    cv.vseg(b + 1, r + 2, r + 4)
    # right strand: down col b, left at row r, down col a+1, left at r+3, down col a
    cv.hseg(r, a + 1, b)
    cv.vseg(a + 1, r, r + 3)
    cv.hseg(r + 3, a, a + 1)
    cv.vseg(a, r + 4, r + 4)

def twist_region(cv, r0, a, b, n, over='H'):
    """n consecutive half-twists starting at row r0, entry columns (a,b).
    Returns (exit_left_col, exit_right_col, end_row) where end_row is the
    first row below the region (strands vertical there)."""
    r = r0
    for _ in range(n):
        twist_crossing(cv, r, a, b, over)
        b = b + 1
        r += 5
    return a, b, r

def cap_top(cv, r, a, b):
    cv.set(r, a, '+')
    cv.set(r, b, '+')
    cv.hseg(r, a, b)
    cv.vseg(a, r + 1, r + 1)
    cv.vseg(b, r + 1, r + 1)

def cap_bottom(cv, r, a, b):
    cv.set(r, a, '+')
    cv.set(r, b, '+')
    cv.hseg(r, a, b)
    cv.vseg(a, r - 1, r - 1)
    cv.vseg(b, r - 1, r - 1)

def torus_2q(q, over='H'):
    """Torus knot T(2,q), q odd. Returns list of strings (closed diagram)."""
    assert q % 2 == 1 and q >= 3
    rows = 2 + 5 * q + 3
    cols = 2 + q + 2
    cv = Canvas(rows, cols)
    cap_top(cv, 0, 0, 2)
    a, b, r_end = twist_region(cv, 2, 0, 2, q, over)
    cap_bottom(cv, r_end + 1, a, b)
    return cv.lines()

def pretzel(p, q, r, overs=None):
    """Pretzel knot P(p,q,r), p,q,r odd (nonzero). Returns closed diagram.
    A negative twist count is the mirror-handed twist, so its over/under
    is flipped: overs defaults to 'I' for a negative region, 'H' else."""
    assert p % 2 == 1 and q % 2 == 1 and r % 2 == 1
    assert p != 0 and q != 0 and r != 0
    if overs is None:
        overs = tuple('I' if x < 0 else 'H' for x in (p, q, r))
    ns = [abs(p), abs(q), abs(r)]
    # entry columns for the three regions
    X = [0]
    for i in range(2):
        X.append(X[-1] + 2 + ns[i] + 3)
    width = X[2] + 2 + ns[2] + 1
    top = 4  # regions start at row 4 (top arcs at rows 0 and 2)
    height = top + 5 * max(ns) + 8
    cv = Canvas(height, width)
    # top arcs: long arc row 0 (region3-right to region1-left), short arcs row 2
    # region i entry columns: (X[i], X[i]+2); exit columns: (X[i], X[i]+2+ns[i])
    # long top arc: from X[2]+2 (region3 right entry) to X[0] (region1 left)
    cv.set(0, X[0], '+')
    cv.set(0, X[2] + 2, '+')
    cv.hseg(0, X[0], X[2] + 2)
    cv.vseg(X[0], 1, 3)
    cv.vseg(X[2] + 2, 1, 3)
    # short top arcs at row 2: region i right entry -> region i+1 left entry
    for i in range(2):
        a, b = X[i] + 2, X[i + 1]
        cv.set(2, a, '+')
        cv.set(2, b, '+')
        cv.hseg(2, a, b)
        cv.vseg(a, 3, 3)
        cv.vseg(b, 3, 3)
    # twist regions
    exits = []
    for i in range(3):
        a, b, r_end = twist_region(cv, top, X[i], X[i] + 2, ns[i], overs[i])
        exits.append((a, b, r_end))
    # bottom: rows below the tallest region
    brow = top + 5 * max(ns) + 2  # short bottom arcs row
    lrow = brow + 2               # long bottom arc row
    # extend exit verticals down to brow
    for (a, b, r_end) in exits:
        cv.vseg(a, r_end, brow - 1)
        cv.vseg(b, r_end, brow - 1)
    # short bottom arcs at brow: region i right exit -> region i+1 left exit
    for i in range(2):
        a, b = exits[i][1], exits[i + 1][0]
        cv.set(brow, a, '+')
        cv.set(brow, b, '+')
        cv.hseg(brow, a, b)
    # long bottom arc at lrow: region3 right exit -> region1 left exit
    a, b = exits[2][1], exits[0][0]
    cv.set(lrow, a, '+')
    cv.set(lrow, b, '+')
    cv.hseg(lrow, a, b)
    cv.vseg(a, brow, lrow - 1)
    cv.vseg(b, brow, lrow - 1)
    return cv.lines()

def torus_2q_braid(q, over='H'):
    """Torus knot T(2,q), q odd, via the BRAID closure of sigma^q.
    Twist region flows down (entries cols a,b0 at row top, exits cols a,b1
    at row r_end). The braid closure connects by POSITION: the bottom exit
    of a column routes via the side margin back to the top entry of the
    SAME column (bottom-left -> left margin -> top-left; bottom-right ->
    right margin -> top-right). No swap, no extra crossing. (The strand-wise
    pairing is wrong: it closes each strand on itself and gives two loops.)"""
    assert q % 2 == 1 and q >= 3
    a, b0 = 2, 4
    top = 6
    r_end = top + 5 * q
    b1 = b0 + q
    width = q + 7
    height = r_end + 2
    cv = Canvas(height, width)
    ea, eb, rend = twist_region(cv, top, a, b0, q, over)
    assert (ea, eb, rend) == (a, b1, r_end)
    # corners first (vseg/hseg only fill '.' so they must not pre-empt them)
    cv.g[r_end + 1][b1] = '+'  # override the '|' the last crossing left
    for (r, c) in [(r_end + 1, 0), (r_end + 1, a), (r_end + 1, b1),
                   (r_end + 1, q + 6), (2, 0), (2, a), (0, b0), (0, q + 6)]:
        cv.set(r, c, '+')
    # exit verticals (down to the bottom-arc row)
    cv.vseg(a, r_end, r_end)
    cv.vseg(b1, r_end, r_end)
    # bottom arcs at row r_end+1
    cv.hseg(r_end + 1, 0, a)
    cv.hseg(r_end + 1, b1, q + 6)
    # side verticals
    cv.vseg(0, 2, r_end + 1)
    cv.vseg(q + 6, 0, r_end + 1)
    # top arcs: arc A row 2 (left margin -> col a), arc B row 0 (col b0 -> right margin)
    cv.hseg(2, 0, a)
    cv.hseg(0, b0, q + 6)
    # entry verticals: arc A down col a (rows 2..top-1), arc B down col b0 (rows 0..top-1)
    cv.vseg(a, 2, top - 1)
    cv.vseg(b0, 0, top - 1)
    return cv.lines()

def ascii_connected_sum(linesA, linesB, gap=3):
    """Connected sum of two OPEN diagrams (2 endpoints on row 0 each).
    Places B to the right of A, joins A's right endpoint to B's left
    endpoint with a horizontal segment along row 0. Returns one open
    diagram whose endpoints are A's left and B's right endpoints."""
    def endpoints(lines):
        row = lines[0]
        return [c for c, ch in enumerate(row) if ch == '|']
    eA = endpoints(linesA)
    eB = endpoints(linesB)
    assert len(eA) == 2 and len(eB) == 2, (eA, eB)
    WA, WB = len(linesA[0]), len(linesB[0])
    H = max(len(linesA), len(linesB))
    off = WA + gap
    W = off + WB
    g = [['.'] * W for _ in range(H)]
    for r, ln in enumerate(linesA):
        for c, ch in enumerate(ln):
            g[r][c] = ch
    for r, ln in enumerate(linesB):
        for c, ch in enumerate(ln):
            g[r][off + c] = ch
    a2 = eA[1]
    b1 = off + eB[0]
    # horizontal segment along row 0 from a2 to b1
    for c in range(a2, b1 + 1):
        if g[0][c] == '.':
            g[0][c] = '-'
    g[0][a2] = '+'
    g[0][b1] = '+'
    return [''.join(row) for row in g]
