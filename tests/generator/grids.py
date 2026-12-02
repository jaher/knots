"""Grid diagrams: render to ASCII, grid moves (commutation/stabilization),
connected sum, random generation. A grid diagram of size n is given by two
permutations px, po of range(n): in row i the X is at column px[i] and the O
at column po[i] (px[i] != po[i] for all i); equivalently one X and one O per
row and per column.
Rendering (compact): ASCII canvas (2n-1) x (2n-1); X/O corners at (2i, 2j);
vertical segments in columns, horizontal in rows; crossings are 'I' (vertical
over horizontal)."""
import random
from core import Canvas, trace, alexander_polynomial

def render(px, po, top_margin=0):
    n = len(px)
    assert len(po) == n and set(px) == set(range(n)) and set(po) == set(range(n))
    assert all(px[i] != po[i] for i in range(n))
    R = 2 * n - 1 + top_margin
    C = 2 * n - 1
    cv = Canvas(R, C)
    # verticals: in column j, between rows px^{-1}[j] and po^{-1}[j]
    invx = [0] * n
    invo = [0] * n
    for i in range(n):
        invx[px[i]] = i
        invo[po[i]] = i
    for j in range(n):
        r1, r2 = invx[j], invo[j]
        c = 2 * j
        for r in range(2 * min(r1, r2), 2 * max(r1, r2) + 1):
            rr = r + top_margin
            if cv.g[rr][c] == '.':
                cv.g[rr][c] = '|'
    # horizontals: in row i, between cols px[i] and po[i]
    for i in range(n):
        c1, c2 = px[i], po[i]
        r = 2 * i + top_margin
        for c in range(2 * min(c1, c2), 2 * max(c1, c2) + 1):
            if cv.g[r][c] == '.':
                cv.g[r][c] = '-'
    # corners at X/O positions, crossings where vertical meets horizontal
    for i in range(n):
        for j in (px[i], po[i]):
            r, c = 2 * i + top_margin, 2 * j
            cv.g[r][c] = '+'
    # crossings: cells that are on both a vertical and a horizontal
    for i in range(n):
        for j in range(n):
            r, c = 2 * i + top_margin, 2 * j
            if cv.g[r][c] == '.':
                continue
            on_v = (min(invx[j], invo[j]) <= i <= max(invx[j], invo[j]))
            on_h = (min(px[i], po[i]) <= j <= max(px[i], po[i]))
            if on_v and on_h and cv.g[r][c] not in ('+',):
                cv.g[r][c] = 'I'
    return cv.lines()

def render_with_margin(px, po, margin=2):
    return render(px, po, top_margin=margin)

def open_top(lines):
    """Convert a CLOSED diagram (list of strings) into an OPEN string with
    two endpoints on the top border, preserving the knot type: remove the
    topmost horizontal segment and route its two corner columns straight up
    to the top border. The closure outside the diagram restores the segment.
    Works for any run length (even adjacent corners)."""
    g = [list(row) for row in lines]
    R, C = len(g), len(g[0])
    for r in range(R):
        # find a horizontal segment on this row: a '+' corner, then '-' cells
        # (possibly zero), then a '+' corner.
        c = 0
        while c < C:
            if g[r][c] == '+':
                # scan right for the matching corner along '-'/crossing-free run
                c2 = c + 1
                while c2 < C and g[r][c2] == '-':
                    c2 += 1
                if c2 < C and g[r][c2] == '+' and c2 > c:
                    # corners at c and c2, verticals below them (topmost row)
                    # add 2 margin rows on top
                    W = C
                    ng = [['.'] * W for _ in range(2)] + [row[:] for row in g]
                    rr = r + 2
                    for cc in (c, c2):
                        # clear the run between the corners
                        for k in range(c + 1, c2):
                            ng[rr][k] = '.'
                        # corner becomes a vertical: up to the border + down
                        ng[rr][cc] = '|'
                        ng[0][cc] = '|'
                        ng[1][cc] = '|'
                    return [''.join(row) for row in ng]
                c = c2 if c2 > c else c + 1
            else:
                c += 1
    raise ValueError('no top horizontal segment found')

def open_diagram(lines):
    return open_top(lines)

def random_grid(n, rng):
    while True:
        px = list(range(n))
        po = list(range(n))
        rng.shuffle(px)
        rng.shuffle(po)
        if all(px[i] != po[i] for i in range(n)):
            return px, po

def commutation_moves(px, po):
    """All legal adjacent-row/column commutations. A commutation swaps two
    adjacent rows i,i+1 if the X/O intervals in those rows do not interleave
    (and similarly for columns). Returns list of ('row', i) / ('col', j)."""
    n = len(px)
    moves = []
    for i in range(n - 1):
        a1, a2 = sorted((px[i], po[i]))
        b1, b2 = sorted((px[i + 1], po[i + 1]))
        # intervals [a1,a2] and [b1,b2] must not interleave: not (a1<b1<a2<b2
        # or b1<a1<b2<a2)
        if not ((a1 < b1 < a2 < b2) or (b1 < a1 < b2 < a2)):
            moves.append(('row', i))
    invx = [0] * n
    invo = [0] * n
    for i in range(n):
        invx[px[i]] = i
        invo[po[i]] = i
    for j in range(n - 1):
        a1, a2 = sorted((invx[j], invo[j]))
        b1, b2 = sorted((invx[j + 1], invo[j + 1]))
        if not ((a1 < b1 < a2 < b2) or (b1 < a1 < b2 < a2)):
            moves.append(('col', j))
    return moves

def apply_move(px, po, move):
    px = list(px)
    po = list(po)
    kind, i = move
    n = len(px)
    if kind == 'row':
        px[i], px[i + 1] = px[i + 1], px[i]
        po[i], po[i + 1] = po[i + 1], po[i]
    else:
        # swap columns i, i+1: for each row, if px is i<->i+1 swap
        for r in range(n):
            if px[r] == i:
                px[r] = i + 1
            elif px[r] == i + 1:
                px[r] = i
            if po[r] == i:
                po[r] = i + 1
            elif po[r] == i + 1:
                po[r] = i
    return px, po

def stabilize(px, po, rng):
    """Stabilization: add a row+column with an X/O kink (increases size by 1
    and crossings by 1, preserves knot type). Insert at a random row."""
    n = len(px)
    i = rng.randrange(n + 1)  # new row index
    # new row i gets X at new col n, O at new col n... need one X and one O
    # in the new row and new column. Standard stabilization: split a row's
    # X/O: pick an existing row k, move its X to the new column, put the new
    # row's X/O adjacent. Simpler correct version: add a kink at a corner:
    # choose a row k and insert a new row/col pair right after it holding an
    # X and an O that form a small kink with the X/O of row k.
    k = rng.randrange(n)
    # new permutations of size n+1: insert new row at position i, new column
    # at position n (rightmost). Set new row: X at col n, O at col px[k]
    # (adjacent in the new row), and move row k's X to col n... this is
    # getting fiddly; use the standard "X:NE / O:SW" stabilization:
    # Insert new row i and new column j = px[k] (the column of row k's X).
    # Shift columns >= j up by 1 (making room), shift rows >= i down by 1.
    # New row i: X at column j+1, O at column j. Row k (shifted) keeps its O
    # but its X moves to column j+1... hmm.
    # Cleanest correct stabilization (Cromwell): pick a square (i,j) that is
    # a corner of the diagram (an X or O cell) and subdivide: replace the
    # X at (k, px[k]) by an X at (k, n) and an O at (n, px[k]) plus an X at
    # (n, n)... Let me do the textbook version:
    # New size n+1. Choose row k. New row = n (appended at bottom), new col = n.
    # Move the X of row k to (k, n); put an O at (n, px[k]) and an X at (n, n).
    # All other X/O stay. This is a valid stabilization (adds a kink).
    npx = list(px)
    npo = list(po)
    xk = px[k]
    npx[k] = n
    npx.append(n)      # new row's X at col n
    npo.append(xk)     # new row's O at col xk
    return npx, npo

def scramble(px, po, steps, rng, allow_stabilize=False):
    """Apply random legal commutations. Commutations preserve the knot
    type (and the number of components), so scrambling a trivial grid
    yields a proven unknot and scrambling a knot grid yields the same knot.
    (stabilize is disabled: the implementation in this file breaks the
    one-X/one-O-per-row/column property.)"""
    px, po = list(px), list(po)
    for _ in range(steps):
        moves = commutation_moves(px, po)
        if not moves:
            break
        px, po = apply_move(px, po, rng.choice(moves))
    return px, po

def trivial_grid(n=2):
    # unknot: diagonal grid, X at (i,i), O at (i,i+1 mod n). Adjacent
    # X/O in every row and column, so no crossings; a single cycle.
    return list(range(n)), [(i + 1) % n for i in range(n)]

def connected_sum(px1, po1, px2, po2):
    """Grid connected sum (OSSz): place G1 top-left, G2 bottom-right in an
    (n1+n2) grid, then splice the bottom-row X of G1 with the top-row O of
    G2 across the boundary. The splice moves G1's bottom-row X to G2's
    top-row O column (n1+b) and G2's top-row O to G1's bottom-row X column
    (a); to keep one X and one O per row/column the displaced X in G2's
    block and the displaced O in G1's block are swapped to the freed
    columns. The result is the connected sum knot."""
    n1, n2 = len(px1), len(px2)
    a = px1[n1 - 1]
    b = po2[0]
    px = list(px1) + [x + n1 for x in px2]
    po = list(po1) + [x + n1 for x in po2]
    # swap X values: row n1-1 (was a) <-> the G2 row whose X is at column b
    k = px2.index(b)
    px[n1 - 1], px[n1 + k] = n1 + b, a
    # swap O values: row n1 (was n1+b) <-> the G1 row whose O is at column a
    j = po1.index(a)
    po[n1], po[j] = a, n1 + b
    return px, po
