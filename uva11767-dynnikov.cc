// ============================================================================
// UVA 11767 — World of Knots
// Pure Dynnikov Monotonic Grid Diagram Simplification
// ============================================================================
//
// Algorithm Overview & Mathematical Reference:
// --------------------------------------------
// This program solves unknot recognition purely via monotonic simplification
// of rectangular (grid) diagrams, based on the landmark theorem of:
//
//   I. A. Dynnikov, "Arc-presentations of links: Monotonic simplification",
//   Fundamenta Mathematicae 190 (2006), pp. 29-76.
//   (See also P. R. Cromwell, "Embedding knots and links in an open book I:
//   Basic properties", Topology and its Applications 64 (1995), pp. 37-58.)
//
// 1. Grid Diagram (Rectangular Diagram) Representation:
//    A knot K is represented as an N x N rectangular diagram on the torus
//    Z_N x Z_N consisting of N horizontal segments at distinct rows 0..N-1
//    and N vertical segments at distinct columns 0..N-1, with every row and
//    every column containing exactly two vertices (corners). By convention,
//    every vertical segment passes OVER every horizontal segment it crosses.
//    The grid size N is the complexity (arc number) of the diagram. The
//    trivial unknot has minimum complexity N = 2, while every nontrivial knot
//    has arc index >= 5 (trefoil = 5, figure-eight = 6, etc.).
//
// 2. Converting the Input ASCII Diagram to a Grid Diagram:
//    - We trace the single string from border endpoint to border endpoint and
//      close the two endpoints outside the bounding box along the outer frame.
//    - If there are more 'H' (horizontal-over-vertical) crossings than 'I'
//      (vertical-over-horizontal) crossings, we mirror the entire diagram
//      (swapping 'H' <-> 'I'), which preserves unknottedness and minimizes
//      the number of 'H' crossings.
//    - Every 'I' crossing already satisfies the vertical-over-horizontal rule.
//      Each remaining 'H' crossing is locally replaced (inside a 10x10 scaled
//      subgrid of the cell) by an ambient-isotopic orthogonal detour in which
//      the horizontal strand executes a short vertical segment crossing OVER a
//      short horizontal detour of the vertical strand, preserving exact crossing
//      chirality while making ALL crossings vertical-over-horizontal.
//    - Collinear midpoints are removed to obtain an alternating closed loop of
//      N horizontal and N vertical segments. Disjoint segments sharing the same
//      original row or column are separated by sorting (y, x_min) and (x, y_min)
//      into unique ranks 0..N-1, yielding an exact N x N grid diagram.
//
// 3. Monotonic Elementary Moves (Complexity N NEVER Increases):
//    On the toroidal grid Z_N x Z_N (which natively incorporates cyclic row
//    and column permutations), only two classes of moves are ever performed:
//      (a) Exchange moves (non-interleaving commutations, N -> N):
//          Two cyclically adjacent rows r and (r+1) mod N with column pairs
//          {a, b} and {c, d} (disjoint) may be swapped iff {a, b} and {c, d}
//          do not interleave on the circle Z_N (equivalently, their intervals
//          are disjoint or nested). Column commutations are symmetric.
//      (b) Destabilization (simplification, N -> N-1):
//          Whenever a row connects two cyclically adjacent columns (length 1),
//          or a column connects two cyclically adjacent rows (length 1), the
//          short edge is collapsed and its two adjacent lines are merged,
//          strictly reducing complexity from N to N - 1.
//
// 4. Dynnikov's Theorem & Greedy Monotonic Reduction Strategy:
//    Dynnikov (2006) proved that EVERY rectangular diagram of the unknot with
//    N > 2 admits a finite sequence of exchange moves (commutations + cyclic
//    permutations) leading to a destabilization (N -> N - 1), and therefore
//    reduces to the trivial N = 2 diagram WITHOUT EVER INCREASING N.
//
//    Our reducer applies strictly non-increasing moves in three stages:
//      - Stage 1 (Greedy monotonic descent): repeatedly performs immediate
//        destabilizations, direct multi-step non-interleaving slides into
//        destabilizations, and greedy commutations reducing total cyclic edge
//        length Phi.
//      - Stage 2 (Small-N exchange-graph check): if no valid exchange moves
//        exist (rigid state, e.g., the N = 5 trefoil) or a bounded BFS over
//        toroidally canonicalized exchange states (for N <= 9) exhausts the
//        entire constant-N component without a destabilization, then by
//        Dynnikov's theorem the knot is provably knotted.
//      - Stage 3 (Monotonic exchange walk): alternates greedy-biased and
//        unbiased random exchange slides / single commutations at fixed N,
//        immediately destabilizing and resetting stagnation whenever any edge
//        hits length 1, until either N == 2 ("straightened") or the plateau
//        budget expires ("knotted"). The plateau step budget is tiered by N
//        (see is_unknot_dynnikov); UVA_DYNNIKOV_STEP_BUDGET overrides it with
//        a flat value (benchmark use only -- e.g. 1000 for the giant cases).
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace std;

// ============================================================================
// Grid Diagram (Rectangular Diagram on Torus Z_N x Z_N)
// ============================================================================
struct GridDiagram {
    int N = 0;
    vector<pair<int, int>> row; // row[r] = {c0, c1} with c0 < c1
    vector<pair<int, int>> col; // col[c] = {r0, r1} with r0 < r1

    static inline pair<int, int> ordered(int a, int b) {
        return a < b ? make_pair(a, b) : make_pair(b, a);
    }

    static inline int cyc_len(int a, int b, int n) {
        int d = (a < b) ? (b - a) : (a - b);
        return (d <= n - d) ? d : (n - d);
    }

    static inline bool is_adj_len1(const pair<int, int>& p, int n) {
        return (p.second - p.first == 1) || (p.first == 0 && p.second == n - 1);
    }

    // Two disjoint pairs p = (a < b) and q = (c < d) can commute iff they do
    // not share an endpoint and do not interleave on the circle Z_N.
    static inline bool non_interleaving(const pair<int, int>& p,
                                        const pair<int, int>& q) {
        int a = p.first, b = p.second, c = q.first, d = q.second;
        if (a == c || a == d || b == c || b == d) return false;
        if ((a < c && c < b && b < d) || (c < a && a < d && d < b)) return false;
        return true;
    }

    static inline bool shares_endpoint(const pair<int, int>& p,
                                       const pair<int, int>& q) {
        return p.first == q.first || p.first == q.second ||
               p.second == q.first || p.second == q.second;
    }

    void rebuild_col_from_row() {
        col.assign(N, {-1, -1});
        for (int r = 0; r < N; ++r) {
            int c0 = row[r].first, c1 = row[r].second;
            if (col[c0].first == -1) col[c0].first = r;
            else col[c0].second = r;
            if (col[c1].first == -1) col[c1].first = r;
            else col[c1].second = r;
        }
    }

    bool can_commute_row(int r) const {
        int r2 = (r + 1 == N) ? 0 : (r + 1);
        return non_interleaving(row[r], row[r2]);
    }

    bool can_commute_col(int c) const {
        int c2 = (c + 1 == N) ? 0 : (c + 1);
        return non_interleaving(col[c], col[c2]);
    }

    // Delta in total cyclic edge length Phi if row r and r2 = (r+1)%N are swapped.
    // Also sets creates_destab = true if any affected column achieves length 1.
    int row_swap_delta_phi(int r, bool& creates_destab) const {
        int r2 = (r + 1 == N) ? 0 : (r + 1);
        int cs[4] = {row[r].first, row[r].second, row[r2].first, row[r2].second};
        int old_vals[4] = {r, r, r2, r2};
        int new_vals[4] = {r2, r2, r, r};
        int delta = 0;
        creates_destab = false;
        for (int i = 0; i < 4; ++i) {
            auto p = col[cs[i]];
            int other = (p.first == old_vals[i]) ? p.second : p.first;
            int ol = cyc_len(old_vals[i], other, N);
            int nl = cyc_len(new_vals[i], other, N);
            delta += (nl - ol);
            if (nl == 1) creates_destab = true;
        }
        return delta;
    }

    int col_swap_delta_phi(int c, bool& creates_destab) const {
        int c2 = (c + 1 == N) ? 0 : (c + 1);
        int rs[4] = {col[c].first, col[c].second, col[c2].first, col[c2].second};
        int old_vals[4] = {c, c, c2, c2};
        int new_vals[4] = {c2, c2, c, c};
        int delta = 0;
        creates_destab = false;
        for (int i = 0; i < 4; ++i) {
            auto p = row[rs[i]];
            int other = (p.first == old_vals[i]) ? p.second : p.first;
            int ol = cyc_len(old_vals[i], other, N);
            int nl = cyc_len(new_vals[i], other, N);
            delta += (nl - ol);
            if (nl == 1) creates_destab = true;
        }
        return delta;
    }

    static inline void replace_in_pair(pair<int, int>& p, int old_v, int new_v) {
        if (p.first == old_v) p.first = new_v;
        else p.second = new_v;
        if (p.first > p.second) swap(p.first, p.second);
    }

    // Perform row commutation between r and (r+1)%N in O(1).
    // Returns true if any of the 4 affected columns now has cyclic length 1.
    bool swap_row(int r) {
        int r2 = (r + 1 == N) ? 0 : (r + 1);
        int a = row[r].first, b = row[r].second;
        int c = row[r2].first, d = row[r2].second;
        swap(row[r], row[r2]);
        replace_in_pair(col[a], r, r2);
        replace_in_pair(col[b], r, r2);
        replace_in_pair(col[c], r2, r);
        replace_in_pair(col[d], r2, r);
        return is_adj_len1(col[a], N) || is_adj_len1(col[b], N) ||
               is_adj_len1(col[c], N) || is_adj_len1(col[d], N);
    }

    // Perform column commutation between c and (c+1)%N in O(1).
    // Returns true if any of the 4 affected rows now has cyclic length 1.
    bool swap_col(int c) {
        int c2 = (c + 1 == N) ? 0 : (c + 1);
        int a = col[c].first, b = col[c].second;
        int d = col[c2].first, e = col[c2].second;
        swap(col[c], col[c2]);
        replace_in_pair(row[a], c, c2);
        replace_in_pair(row[b], c, c2);
        replace_in_pair(row[d], c2, c);
        replace_in_pair(row[e], c2, c);
        return is_adj_len1(row[a], N) || is_adj_len1(row[b], N) ||
               is_adj_len1(row[d], N) || is_adj_len1(row[e], N);
    }

    // Destabilize a horizontal length-1 segment at row r (N -> N - 1).
    void destabilize_row(int r) {
        int keep_c = row[r].first;
        int drop_c = row[r].second;
        int other_r = (col[drop_c].first == r) ? col[drop_c].second : col[drop_c].first;
        replace_in_pair(row[other_r], drop_c, keep_c);

        vector<pair<int, int>> nrow;
        nrow.reserve(N - 1);
        for (int y = 0; y < N; ++y) {
            if (y == r) continue;
            int c0 = row[y].first, c1 = row[y].second;
            if (c0 > drop_c) --c0;
            if (c1 > drop_c) --c1;
            nrow.push_back(ordered(c0, c1));
        }
        row.swap(nrow);
        --N;
        rebuild_col_from_row();
    }

    // Destabilize a vertical length-1 segment at col c (N -> N - 1).
    void destabilize_col(int c) {
        int keep_r = col[c].first;
        int drop_r = col[c].second;
        int other_c = (row[drop_r].first == c) ? row[drop_r].second : row[drop_r].first;
        replace_in_pair(row[keep_r], c, other_c);

        vector<pair<int, int>> nrow;
        nrow.reserve(N - 1);
        for (int y = 0; y < N; ++y) {
            if (y == drop_r) continue;
            int c0 = row[y].first, c1 = row[y].second;
            if (c0 > c) --c0;
            if (c1 > c) --c1;
            nrow.push_back(ordered(c0, c1));
        }
        row.swap(nrow);
        --N;
        rebuild_col_from_row();
    }

    // Check and perform any immediate destabilization. Returns true if N decreased.
    bool destabilize_once() {
        if (N <= 2) return false;
        for (int r = 0; r < N; ++r) {
            if (is_adj_len1(row[r], N)) {
                destabilize_row(r);
                return true;
            }
        }
        for (int c = 0; c < N; ++c) {
            if (is_adj_len1(col[c], N)) {
                destabilize_col(c);
                return true;
            }
        }
        return false;
    }

    void destabilize_all() {
        int r_hint = 0, c_hint = 0;
        while (N > 2) {
            bool found = false;
            if (r_hint >= N) r_hint = 0;
            for (int k = 0; k < N; ++k) {
                int r = (r_hint + k < N) ? (r_hint + k) : (r_hint + k - N);
                if (is_adj_len1(row[r], N)) {
                    destabilize_row(r);
                    r_hint = (r > 0) ? (r - 1) : 0;
                    found = true;
                    break;
                }
            }
            if (found) continue;
            if (c_hint >= N) c_hint = 0;
            for (int k = 0; k < N; ++k) {
                int c = (c_hint + k < N) ? (c_hint + k) : (c_hint + k - N);
                if (is_adj_len1(col[c], N)) {
                    destabilize_col(c);
                    c_hint = (c > 0) ? (c - 1) : 0;
                    found = true;
                    break;
                }
            }
            if (!found) break;
        }
    }

    // Slide row r by `steps` consecutive valid commutations in direction dir (+1/-1).
    void slide_row(int r, int dir, int steps) {
        int cur = r;
        for (int s = 0; s < steps; ++s) {
            if (dir == +1) {
                swap_row(cur);
                cur = (cur + 1 == N) ? 0 : (cur + 1);
            } else {
                int prev = (cur == 0) ? (N - 1) : (cur - 1);
                swap_row(prev);
                cur = prev;
            }
        }
    }

    void slide_col(int c, int dir, int steps) {
        int cur = c;
        for (int s = 0; s < steps; ++s) {
            if (dir == +1) {
                swap_col(cur);
                cur = (cur + 1 == N) ? 0 : (cur + 1);
            } else {
                int prev = (cur == 0) ? (N - 1) : (cur - 1);
                swap_col(prev);
                cur = prev;
            }
        }
    }

    // Canonical key up to toroidal cyclic shifts (for N <= 10 exact exchange BFS).
    pair<uint64_t, uint64_t> canonical_key() const {
        pair<uint64_t, uint64_t> best = {~0ULL, ~0ULL};
        array<pair<int, int>, 12> tmp;
        for (int r0 = 0; r0 < N; ++r0) {
            int cs[2] = {row[r0].first, row[r0].second};
            int dy = (r0 == 0) ? 0 : (N - r0);
            for (int k = 0; k < 2; ++k) {
                int dx = (cs[k] == 0) ? 0 : (N - cs[k]);
                for (int r = 0; r < N; ++r) {
                    int nr = r + dy;
                    if (nr >= N) nr -= N;
                    int a = row[r].first + dx;
                    if (a >= N) a -= N;
                    int b = row[r].second + dx;
                    if (b >= N) b -= N;
                    tmp[nr] = ordered(a, b);
                }
                uint64_t lo = 0, hi = 0;
                for (int r = 0; r < N; ++r) {
                    int idx0 = 2 * r, idx1 = 2 * r + 1;
                    if (idx0 < 16) lo |= ((uint64_t)tmp[r].first) << (4 * idx0);
                    else hi |= ((uint64_t)tmp[r].first) << (4 * (idx0 - 16));
                    if (idx1 < 16) lo |= ((uint64_t)tmp[r].second) << (4 * idx1);
                    else hi |= ((uint64_t)tmp[r].second) << (4 * (idx1 - 16));
                }
                pair<uint64_t, uint64_t> key = {lo, hi};
                if (key < best) best = key;
            }
        }
        return best;
    }
};

// ============================================================================
// ASCII Grid Input -> Exact N x N Grid Diagram (all vertical OVER horizontal)
// ============================================================================
static inline bool can_horiz(char ch) {
    return ch == '-' || ch == '+' || ch == 'H' || ch == 'I';
}
static inline bool can_vert(char ch) {
    return ch == '|' || ch == '+' || ch == 'H' || ch == 'I';
}
static inline bool is_cross_char(char ch) {
    return ch == 'H' || ch == 'I';
}

// Directions: 0 = E, 1 = N, 2 = W, 3 = S
static const int DR[4] = {0, -1, 0, 1};
static const int DC[4] = {1, 0, -1, 0};

GridDiagram parse_ascii_to_grid_diagram(int R, int C, vector<string> g) {
    int cntH = 0, cntI = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (g[r][c] == 'H') ++cntH;
            else if (g[r][c] == 'I') ++cntI;
        }
    }
    if (cntH + cntI == 0) {
        GridDiagram trivial;
        trivial.N = 2;
        trivial.row = {{0, 1}, {0, 1}};
        trivial.col = {{0, 1}, {0, 1}};
        return trivial;
    }

    // Mirror diagram (H <-> I) if there are more 'H' than 'I' crossings.
    // Mirroring preserves unknottedness while minimizing local 'H' gadgets.
    if (cntH > cntI) {
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (g[r][c] == 'H') g[r][c] = 'I';
                else if (g[r][c] == 'I') g[r][c] = 'H';
            }
        }
    }

    struct Node {
        int r, c, layer;
    };
    vector<vector<array<int, 2>>> nid(R, vector<array<int, 2>>(C, {-1, -1}));
    vector<Node> nodes;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            char ch = g[r][c];
            if (ch == '.') continue;
            nid[r][c][0] = (int)nodes.size();
            nodes.push_back({r, c, 0});
            if (is_cross_char(ch)) {
                nid[r][c][1] = (int)nodes.size();
                nodes.push_back({r, c, 1});
            }
        }
    }

    int V = (int)nodes.size();
    vector<array<int, 2>> adj(V, {-1, -1});
    vector<int> deg(V, 0);
    auto add_edge = [&](int u, int v) {
        adj[u][deg[u]++] = v;
        adj[v][deg[v]++] = u;
    };

    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (c + 1 < C && can_horiz(g[r][c]) && can_horiz(g[r][c + 1])) {
                add_edge(nid[r][c][0], nid[r][c + 1][0]);
            }
            if (r + 1 < R && can_vert(g[r][c]) && can_vert(g[r + 1][c])) {
                int l1 = is_cross_char(g[r][c]) ? 1 : 0;
                int l2 = is_cross_char(g[r + 1][c]) ? 1 : 0;
                add_edge(nid[r][c][l1], nid[r + 1][c][l2]);
            }
        }
    }

    // Walk the single open string from one degree-1 border endpoint to the other.
    int start = -1;
    for (int i = 0; i < V; ++i) {
        if (deg[i] == 1) {
            start = i;
            break;
        }
    }
    bool closed_loop = false;
    if (start == -1) {
        start = 0;
        closed_loop = true;
    }

    vector<int> path;
    path.reserve(V);
    {
        int prev = -1, cur = start;
        while (cur != -1) {
            path.push_back(cur);
            int nxt = -1;
            if (deg[cur] == 1) {
                nxt = (adj[cur][0] == prev) ? -1 : adj[cur][0];
            } else if (deg[cur] == 2) {
                nxt = (adj[cur][0] == prev) ? adj[cur][1] : adj[cur][0];
            }
            prev = cur;
            cur = nxt;
            if (closed_loop && cur == start) break;
        }
    }

    auto dir_from_to = [&](int u, int v) -> int {
        int dr = nodes[v].r - nodes[u].r;
        int dc = nodes[v].c - nodes[u].c;
        if (dr == 0 && dc == 1) return 0;  // E
        if (dr == -1 && dc == 0) return 1; // N
        if (dr == 0 && dc == -1) return 2; // W
        return 3;                          // S
    };

    auto pick_exit_dir = [&](int u, int neighbor) -> int {
        int r = nodes[u].r, c = nodes[u].c;
        int in_d = dir_from_to(u, neighbor); // direction into the grid
        int opp = in_d ^ 2;
        if (is_cross_char(g[r][c])) return opp;
        int nr = r + DR[opp], nc = c + DC[opp];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) return opp;
        for (int d = 0; d < 4; ++d) {
            int tr = r + DR[d], tc = c + DC[d];
            if (tr < 0 || tr >= R || tc < 0 || tc >= C) return d;
        }
        return opp;
    };

    // Scale grid by 10: cell (r, c) spans y in [10r, 10r+10], x in [10c, 10c+10].
    // Outer closure frame lies on y in [y_min, y_max], x in [x_min, x_max].
    const int y_min = -5, y_max = 10 * R + 5;
    const int x_min = -5, x_max = 10 * C + 5;

    auto frame_point = [&](int r, int c, int exit_d) -> pair<int, int> {
        int cy = 10 * r + 5, cx = 10 * c + 5;
        if (exit_d == 0) return {cy, x_max}; // E
        if (exit_d == 1) return {y_min, cx}; // N
        if (exit_d == 2) return {cy, x_min}; // W
        return {y_max, cx};                  // S
    };

    vector<pair<int, int>> pts; // (y, x)
    pts.reserve(path.size() * 2 + 16);

    int L = (int)path.size();
    pair<int, int> P_start = {0, 0}, P_end = {0, 0};
    if (!closed_loop) {
        int d_start = pick_exit_dir(path[0], path[1]);
        P_start = frame_point(nodes[path[0]].r, nodes[path[0]].c, d_start);
        pts.push_back(P_start);
    }

    for (int i = 0; i < L; ++i) {
        int u = path[i];
        int r = nodes[u].r, c = nodes[u].c;
        int by = 10 * r, bx = 10 * c;
        if (g[r][c] == 'H') {
            // Local vertical-over-horizontal replacement of an 'H' crossing:
            //   W->E: (5,0)-(5,3)-(2,3)-(2,7)-(5,7)-(5,10)  [vertical at x=7 OVER]
            //   N->S: (0,5)-(1,5)-(1,8)-(4,8)-(4,5)-(10,5)  [horizontal at y=4 UNDER]
            // Single crossing at (by+4, bx+7) with exact preserved chirality!
            int in_d;
            if (i > 0) {
                in_d = dir_from_to(u, path[i - 1]);
            } else if (closed_loop) {
                in_d = dir_from_to(u, path[L - 1]);
            } else {
                in_d = dir_from_to(u, path[1]) ^ 2;
            }
            if (in_d == 2) { // W -> E
                pts.push_back({by + 5, bx + 0});
                pts.push_back({by + 5, bx + 3});
                pts.push_back({by + 2, bx + 3});
                pts.push_back({by + 2, bx + 7});
                pts.push_back({by + 5, bx + 7});
                pts.push_back({by + 5, bx + 10});
            } else if (in_d == 0) { // E -> W
                pts.push_back({by + 5, bx + 10});
                pts.push_back({by + 5, bx + 7});
                pts.push_back({by + 2, bx + 7});
                pts.push_back({by + 2, bx + 3});
                pts.push_back({by + 5, bx + 3});
                pts.push_back({by + 5, bx + 0});
            } else if (in_d == 1) { // N -> S
                pts.push_back({by + 0, bx + 5});
                pts.push_back({by + 1, bx + 5});
                pts.push_back({by + 1, bx + 8});
                pts.push_back({by + 4, bx + 8});
                pts.push_back({by + 4, bx + 5});
                pts.push_back({by + 10, bx + 5});
            } else { // S -> N
                pts.push_back({by + 10, bx + 5});
                pts.push_back({by + 4, bx + 5});
                pts.push_back({by + 4, bx + 8});
                pts.push_back({by + 1, bx + 8});
                pts.push_back({by + 1, bx + 5});
                pts.push_back({by + 0, bx + 5});
            }
        } else {
            pts.push_back({by + 5, bx + 5});
        }
    }

    if (!closed_loop) {
        int d_end = pick_exit_dir(path[L - 1], path[L - 2]);
        P_end = frame_point(nodes[path[L - 1]].r, nodes[path[L - 1]].c, d_end);
        pts.push_back(P_end);

        // Close P_end back to P_start along the outer bounding frame (shorter arc)
        int W = x_max - x_min;
        int H = y_max - y_min;
        int Perim = 2 * W + 2 * H;
        auto perim_pos = [&](pair<int, int> p) -> int {
            int y = p.first, x = p.second;
            if (y == y_min) return x - x_min;
            if (x == x_max) return W + (y - y_min);
            if (y == y_max) return W + H + (x_max - x);
            return 2 * W + H + (y_max - y);
        };
        int pe = perim_pos(P_end);
        int ps = perim_pos(P_start);
        int cw_dist = (ps - pe + Perim) % Perim;
        int ccw_dist = (pe - ps + Perim) % Perim;

        pair<int, int> corners[4] = {
            {y_min, x_min}, {y_min, x_max}, {y_max, x_max}, {y_max, x_min}};
        int cpos[4] = {0, W, W + H, 2 * W + H};

        if (cw_dist <= ccw_dist) {
            vector<pair<int, pair<int, int>>> mids;
            for (int k = 0; k < 4; ++k) {
                int d = (cpos[k] - pe + Perim) % Perim;
                if (d > 0 && d < cw_dist) mids.push_back({d, corners[k]});
            }
            sort(mids.begin(), mids.end());
            for (auto& m : mids) pts.push_back(m.second);
        } else {
            vector<pair<int, pair<int, int>>> mids;
            for (int k = 0; k < 4; ++k) {
                int d = (pe - cpos[k] + Perim) % Perim;
                if (d > 0 && d < ccw_dist) mids.push_back({d, corners[k]});
            }
            sort(mids.begin(), mids.end());
            for (auto& m : mids) pts.push_back(m.second);
        }
    }

    // Clean closed polygon: remove consecutive duplicates and collinear midpoints
    auto clean_poly = [&]() {
        bool changed = true;
        while (changed && pts.size() >= 2) {
            changed = false;
            vector<pair<int, int>> tmp;
            tmp.reserve(pts.size());
            for (auto& p : pts) {
                if (tmp.empty() || tmp.back() != p) tmp.push_back(p);
            }
            while (tmp.size() > 1 && tmp.front() == tmp.back()) {
                tmp.pop_back();
                changed = true;
            }
            if (tmp.size() != pts.size()) changed = true;
            pts.swap(tmp);

            int m = (int)pts.size();
            if (m < 3) break;
            vector<pair<int, int>> next_pts;
            next_pts.reserve(m);
            for (int i = 0; i < m; ++i) {
                auto a = pts[(i + m - 1) % m];
                auto b = pts[i];
                auto c = pts[(i + 1) % m];
                bool same_y = (a.first == b.first && b.first == c.first);
                bool same_x = (a.second == b.second && b.second == c.second);
                if (same_y || same_x) {
                    changed = true;
                } else {
                    next_pts.push_back(b);
                }
            }
            pts.swap(next_pts);
        }
    };
    clean_poly();

    int M = (int)pts.size();
    if (M < 4) {
        GridDiagram trivial;
        trivial.N = 2;
        trivial.row = {{0, 1}, {0, 1}};
        trivial.col = {{0, 1}, {0, 1}};
        return trivial;
    }

    // Ensure edge (pts[0], pts[1]) is horizontal (same y)
    if (pts[0].first != pts[1].first) {
        rotate(pts.begin(), pts.begin() + 1, pts.end());
    }

    int N = M / 2;
    struct SegKey {
        int coord;
        int min_other;
        int idx;
        bool operator<(const SegKey& o) const {
            if (coord != o.coord) return coord < o.coord;
            if (min_other != o.min_other) return min_other < o.min_other;
            return idx < o.idx;
        }
    };

    vector<SegKey> hsegs(N), vsegs(N);
    for (int i = 0; i < N; ++i) {
        auto p0 = pts[2 * i];
        auto p1 = pts[2 * i + 1];
        auto p2 = pts[(2 * i + 2) % M];
        hsegs[i] = {p0.first, min(p0.second, p1.second), i};
        vsegs[i] = {p1.second, min(p1.first, p2.first), i};
    }
    sort(hsegs.begin(), hsegs.end());
    sort(vsegs.begin(), vsegs.end());

    vector<int> y_rank(N), x_rank(N);
    for (int r = 0; r < N; ++r) y_rank[hsegs[r].idx] = r;
    for (int c = 0; c < N; ++c) x_rank[vsegs[c].idx] = c;

    GridDiagram G;
    G.N = N;
    G.row.resize(N);
    for (int i = 0; i < N; ++i) {
        int r = y_rank[i];
        int c0 = x_rank[(i + N - 1) % N];
        int c1 = x_rank[i];
        G.row[r] = GridDiagram::ordered(c0, c1);
    }
    G.rebuild_col_from_row();
    return G;
}

// ============================================================================
// Pure Dynnikov Monotonic Simplification (Exchange Moves + Destabilization Only)
// ============================================================================

// Scan for direct multi-step non-interleaving slides of any single row or
// column into a destabilization, using a round-robin cursor to avoid O(N^3)
// rescans on large grids. Returns true iff at least one destabilization occurred.
bool try_direct_slide_to_destab(GridDiagram& G) {
    if (G.N <= 2) return false;
    bool any_reduced = false;

    int r_cur = 0, c_cur = 0;
    int idle_passes = 0;
    while (G.N > 2 && idle_passes < 2) {
        int N = G.N;
        int max_scan = (N <= 250) ? N : 64;
        bool reduced_now = false;

        // Round-robin pass over rows
        if (r_cur >= N) r_cur = 0;
        for (int cnt = 0; cnt < N; ++cnt) {
            int r = (r_cur + cnt < N) ? (r_cur + cnt) : (r_cur + cnt - N);
            const auto pr = G.row[r];
            for (int dir : {+1, -1}) {
                int cur = r;
                for (int step = 1; step < max_scan; ++step) {
                    int nxt = (dir == +1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                          : ((cur == 0) ? (N - 1) : (cur - 1));
                    if (GridDiagram::shares_endpoint(pr, G.row[nxt])) {
                        G.slide_row(r, dir, step - 1);
                        G.destabilize_all();
                        r_cur = (r < G.N) ? r : 0;
                        any_reduced = true;
                        reduced_now = true;
                        break;
                    }
                    if (!GridDiagram::non_interleaving(pr, G.row[nxt])) break;
                    cur = nxt;
                }
                if (reduced_now) break;
            }
            if (reduced_now) break;
        }
        if (reduced_now) {
            idle_passes = 0;
            continue;
        }
        ++idle_passes;
        if (G.N <= 2) break;

        // Round-robin pass over columns
        N = G.N;
        max_scan = (N <= 250) ? N : 64;
        if (c_cur >= N) c_cur = 0;
        for (int cnt = 0; cnt < N; ++cnt) {
            int c = (c_cur + cnt < N) ? (c_cur + cnt) : (c_cur + cnt - N);
            const auto pc = G.col[c];
            for (int dir : {+1, -1}) {
                int cur = c;
                for (int step = 1; step < max_scan; ++step) {
                    int nxt = (dir == +1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                          : ((cur == 0) ? (N - 1) : (cur - 1));
                    if (GridDiagram::shares_endpoint(pc, G.col[nxt])) {
                        G.slide_col(c, dir, step - 1);
                        G.destabilize_all();
                        c_cur = (c < G.N) ? c : 0;
                        any_reduced = true;
                        reduced_now = true;
                        break;
                    }
                    if (!GridDiagram::non_interleaving(pc, G.col[nxt])) break;
                    cur = nxt;
                }
                if (reduced_now) break;
            }
            if (reduced_now) break;
        }
        if (reduced_now) {
            idle_passes = 0;
        } else {
            ++idle_passes;
        }
    }

    return any_reduced;
}

// Stage 1: Greedy monotonic descent (destabilization + direct slide-to-destab
// + strictly Phi-decreasing exchange sweeps). Never increases N.
void greedy_monotonic_descent(GridDiagram& G, int max_phi_sweeps = -1) {
    G.destabilize_all();
    if (G.N <= 2) return;

    int sweeps_since_destab = 0;
    while (G.N > 2) {
        if (try_direct_slide_to_destab(G)) {
            sweeps_since_destab = 0;
            continue;
        }
        int cap = (max_phi_sweeps >= 0)
                      ? max_phi_sweeps
                      : ((G.N <= 150) ? 48 : ((G.N <= 500) ? 12 : 4));
        if (sweeps_since_destab >= cap) break;

        bool moved = false;
        bool destab = false;

        // Greedy Phi-decreasing row exchange sweep
        for (int r = 0; r < G.N && G.N > 2; ++r) {
            if (!G.can_commute_row(r)) continue;
            bool makes_len1 = false;
            int dphi = G.row_swap_delta_phi(r, makes_len1);
            if (makes_len1 || dphi < 0) {
                bool hit = G.swap_row(r);
                moved = true;
                if (hit) {
                    G.destabilize_all();
                    destab = true;
                    if (r >= G.N) break;
                }
            }
        }
        if (G.N <= 2) return;

        // Greedy Phi-decreasing column exchange sweep
        for (int c = 0; c < G.N && G.N > 2; ++c) {
            if (!G.can_commute_col(c)) continue;
            bool makes_len1 = false;
            int dphi = G.col_swap_delta_phi(c, makes_len1);
            if (makes_len1 || dphi < 0) {
                bool hit = G.swap_col(c);
                moved = true;
                if (hit) {
                    G.destabilize_all();
                    destab = true;
                    if (c >= G.N) break;
                }
            }
        }
        if (destab) {
            sweeps_since_destab = 0;
            continue;
        }

        if (!moved) break;
        ++sweeps_since_destab;
    }
}

// Check if the grid diagram has ZERO valid exchange moves (rigid dead-end).
bool has_any_exchange_move(const GridDiagram& G) {
    for (int r = 0; r < G.N; ++r) {
        if (G.can_commute_row(r)) return true;
    }
    for (int c = 0; c < G.N; ++c) {
        if (G.can_commute_col(c)) return true;
    }
    return false;
}

// Stage 2: Bounded exact BFS over the constant-N toroidal exchange graph
// (for N <= 9).
// Returns:
//   +1 if a destabilization was found (G is updated to the smaller diagram),
//   -1 if the entire constant-N exchange component was exhausted (PROVABLY KNOTTED),
//    0 if the state limit was hit (inconclusive).
int small_n_exchange_bfs(GridDiagram& G, int max_states = 1500) {
    if (G.N <= 2) return +1;
    if (!has_any_exchange_move(G)) return -1;
    if (G.N > 9) return 0;

    set<pair<uint64_t, uint64_t>> visited;
    queue<GridDiagram> q;
    visited.insert(G.canonical_key());
    q.push(G);

    while (!q.empty()) {
        GridDiagram cur = move(q.front());
        q.pop();

        // Try all valid row commutations
        for (int r = 0; r < cur.N; ++r) {
            if (!cur.can_commute_row(r)) continue;
            GridDiagram nxt = cur;
            bool hit = nxt.swap_row(r);
            if (hit) {
                nxt.destabilize_all();
                G = move(nxt);
                return +1;
            }
            auto key = nxt.canonical_key();
            if (visited.insert(key).second) {
                if ((int)visited.size() >= max_states) return 0;
                q.push(move(nxt));
            }
        }

        // Try all valid column commutations
        for (int c = 0; c < cur.N; ++c) {
            if (!cur.can_commute_col(c)) continue;
            GridDiagram nxt = cur;
            bool hit = nxt.swap_col(c);
            if (hit) {
                nxt.destabilize_all();
                G = move(nxt);
                return +1;
            }
            auto key = nxt.canonical_key();
            if (visited.insert(key).second) {
                if ((int)visited.size() >= max_states) return 0;
                q.push(move(nxt));
            }
        }
    }

    // Exhausted the entire connected component at size N without destabilizing:
    // by Dynnikov (2006), the knot is guaranteed nontrivial!
    return -1;
}

// Perform one random valid exchange slide (1..max_d commutations) on a row or
// column; immediately destabilizes if a shared endpoint is encountered along
// the slide. Returns true if N strictly decreased.
bool random_exchange_slide(GridDiagram& G, mt19937& rng, bool greedy_bias) {
    int N = G.N;
    bool use_row = (rng() & 1) != 0;
    int idx = (int)(rng() % N);
    int dir = (rng() & 1) ? +1 : -1;

    int max_scan = (N <= 256) ? N : 256;
    if (use_row) {
        const auto pr = G.row[idx];
        int cur = idx;
        int max_d = 0;
        for (int step = 1; step < max_scan; ++step) {
            int nxt = (dir == +1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                  : ((cur == 0) ? (N - 1) : (cur - 1));
            if (GridDiagram::shares_endpoint(pr, G.row[nxt])) {
                G.slide_row(idx, dir, step - 1);
                G.destabilize_all();
                return true;
            }
            if (!GridDiagram::non_interleaving(pr, G.row[nxt])) break;
            max_d = step;
            cur = nxt;
        }
        if (max_d == 0) return false;
        int d = 1 + (int)(rng() % max_d);
        if (greedy_bias && d == 1) {
            int swap_idx = (dir == +1) ? idx : ((idx == 0) ? (N - 1) : (idx - 1));
            bool makes_len1 = false;
            int dphi = G.row_swap_delta_phi(swap_idx, makes_len1);
            if (!makes_len1 && dphi > 0 && (rng() % 4 != 0)) return false;
        }
        G.slide_row(idx, dir, d);
    } else {
        const auto pc = G.col[idx];
        int cur = idx;
        int max_d = 0;
        for (int step = 1; step < max_scan; ++step) {
            int nxt = (dir == +1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                  : ((cur == 0) ? (N - 1) : (cur - 1));
            if (GridDiagram::shares_endpoint(pc, G.col[nxt])) {
                G.slide_col(idx, dir, step - 1);
                G.destabilize_all();
                return true;
            }
            if (!GridDiagram::non_interleaving(pc, G.col[nxt])) break;
            max_d = step;
            cur = nxt;
        }
        if (max_d == 0) return false;
        int d = 1 + (int)(rng() % max_d);
        if (greedy_bias && d == 1) {
            int swap_idx = (dir == +1) ? idx : ((idx == 0) ? (N - 1) : (idx - 1));
            bool makes_len1 = false;
            int dphi = G.col_swap_delta_phi(swap_idx, makes_len1);
            if (!makes_len1 && dphi > 0 && (rng() % 4 != 0)) return false;
        }
        G.slide_col(idx, dir, d);
    }

    if (G.destabilize_once()) {
        G.destabilize_all();
        return true;
    }
    return false;
}

// Perform one random valid single adjacent commutation. Returns true if N decreased.
bool random_single_exchange(GridDiagram& G, mt19937& rng, bool greedy_bias) {
    int N = G.N;
    if (rng() & 1) {
        int r = (int)(rng() % N);
        if (!G.can_commute_row(r)) return false;
        if (greedy_bias) {
            bool makes_len1 = false;
            int dphi = G.row_swap_delta_phi(r, makes_len1);
            if (!makes_len1 && dphi > 0 && (rng() % 4 != 0)) return false;
        }
        if (G.swap_row(r)) {
            G.destabilize_all();
            return true;
        }
    } else {
        int c = (int)(rng() % N);
        if (!G.can_commute_col(c)) return false;
        if (greedy_bias) {
            bool makes_len1 = false;
            int dphi = G.col_swap_delta_phi(c, makes_len1);
            if (!makes_len1 && dphi > 0 && (rng() % 4 != 0)) return false;
        }
        if (G.swap_col(c)) {
            G.destabilize_all();
            return true;
        }
    }
    return false;
}

// Main Pure Dynnikov Monotonic Unknot Recognizer.
// Returns true iff the grid diagram monotonically reduces to N == 2 (straightened).
bool is_unknot_dynnikov(GridDiagram G) {
    mt19937 rng(0xD7A1107u ^ (uint32_t)G.N);
    long long stage3_work = 0;
    const long long MAX_STAGE3_WORK = 4000000LL;

    while (G.N > 2) {
        int prev_N = G.N;

        // Stage 1: Greedy monotonic descent
        greedy_monotonic_descent(G);
        if (G.N <= 2) return true;
        if (G.N < prev_N) continue;

        // Stage 2: Rigid-state check & small-N exact exchange-graph BFS
        int bfs_res = small_n_exchange_bfs(G, 1500);
        if (bfs_res == -1) return false; // Provably knotted by Dynnikov (2006)
        if (bfs_res == +1) continue;     // Destabilized!

        if (stage3_work >= MAX_STAGE3_WORK) return false;

        // Stage 3: Monotonic exchange walk at constant complexity N.
        // Scale plateau step budget smoothly with N to keep worst-case time
        // well within 10s across 80 test cases while giving ample mixing for
        // hard unknots (Culprit, Goeritz, Ochiai, Thistlethwaite, etc.).
        int step_budget;
        int probe_period;
        if (G.N <= 16) { step_budget = 120000; probe_period = 300; }
        else if (G.N <= 35) { step_budget = 80000; probe_period = 400; }
        else if (G.N <= 80) { step_budget = 40000; probe_period = 600; }
        else if (G.N <= 200) { step_budget = 20000; probe_period = 1000; }
        else if (G.N <= 600) { step_budget = 8000; probe_period = 2000; }
        else { step_budget = 2000; probe_period = 1000; }
        // Benchmark override: UVA_DYNNIKOV_STEP_BUDGET replaces the tiered
        // plateau step budget with a flat value (e.g. 1000 for the giant-knot
        // benchmark). Default behavior is unchanged when it is unset; the
        // probe period still comes from the tier above.
        if (const char* env_budget = getenv("UVA_DYNNIKOV_STEP_BUDGET")) {
            int b = atoi(env_budget);
            if (b > 0) step_budget = b;
        }
        bool reduced = false;

        for (int step = 1; step <= step_budget && stage3_work < MAX_STAGE3_WORK; ++step) {
            // Alternate greedy-biased and free-mixing epochs to both tighten
            // loose tangles and cross Phi-barriers on hard unknots.
            bool greedy_bias = ((step / 128) & 1) == 0;
            bool did_destab = false;

            if ((step & 3) == 0) {
                did_destab = random_exchange_slide(G, rng, greedy_bias);
                stage3_work += min(G.N, 64);
            } else {
                did_destab = random_single_exchange(G, rng, greedy_bias);
                stage3_work += 4;
            }

            if (did_destab) {
                reduced = true;
                break;
            }

            if (step % probe_period == 0) {
                int before = G.N;
                greedy_monotonic_descent(G, (G.N <= 200) ? 8 : 1);
                stage3_work += (long long)G.N * min(G.N, 64);
                if (G.N <= 2) return true;
                if (G.N < before) {
                    reduced = true;
                    break;
                }
            }
        }

        if (!reduced) {
            // No destabilization found within monotonic plateau budget -> knotted
            return false;
        }
    }

    return true;
}

// ============================================================================
// Main Entry Point (UVA 11767)
// ============================================================================
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int R, C;
    int tc = 0;
    while (cin >> R >> C) {
        if (R == 0 && C == 0) break;
        vector<string> grid(R);
        for (int i = 0; i < R; ++i) {
            cin >> grid[i];
        }
        GridDiagram G = parse_ascii_to_grid_diagram(R, C, move(grid));
        bool straightened = is_unknot_dynnikov(move(G));
        cout << "Case " << (++tc) << ": "
             << (straightened ? "straightened" : "knotted") << '\n';
    }
    return 0;
}
