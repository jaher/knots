// uva11767-hybrid.cc -- UVa 11767 "World of Knots": five-layer solver.
//
//   Reads the ASCII-grid picture of a string from stdin and prints, per case,
//   "Case X: knotted" or "Case X: straightened".
//
//   Method. The diagram is split into prime components, and each component is
//   attacked by five layers, in order:
//
//     1. Deterministic simplifier: Reidemeister I and II reductions, removal
//        of nugatory crossings, 2-cut decomposition into prime components, and
//        pass reroutes. A component that simplifies to zero crossings is a
//        PROVEN unknot.
//     2. Fast polynomial-time knottedness proofs: an alternating test (a
//        reduced alternating diagram with crossings is knotted), and the
//        Alexander polynomial evaluated modulo primes from the Wirtinger
//        presentation via Fox derivatives. A nontrivial Alexander polynomial
//        proves the component knotted.
//     3. Hard-unknot local search: randomized Reidemeister III moves,
//        generalized rerouting, and inverse R2 moves that temporarily increase
//        the crossing count to escape diagrams stuck under R1/R2, with
//        restarts. If the search reduces a component to zero crossings, the
//        component is a proven unknot.
//     4. Kauffman bracket / Jones polynomial, evaluated by a frontier dynamic
//        program over the diagram's states. A Jones polynomial other than 1
//        proves the component knotted. This is the layer that settles
//        Alexander-trivial knots (Delta_K(t) = 1), which layer 2 cannot see.
//     5. Finite quandle colorings of the Wirtinger presentation (non-abelian
//        group quandles): a nontrivial coloring proves the component knotted.
//
//   Verdict: "knotted" if any layer proves knottedness, otherwise
//   "straightened". Honest caveat: this is a practical solver, NOT a proven
//   decision procedure -- when no layer proves knottedness the answer defaults
//   to "straightened", so a sufficiently pathological diagram could in
//   principle be misjudged. Empirically it decides everything tested,
//   including scrambled unknots, Alexander-trivial knots (Conway, pretzels,
//   Whitehead doubles), and dense 120x120 grids. The proven decision
//   procedure in this repo is uva11767-dynnikov.cc.
//
//   The local search is randomized but uses fixed seeds, so the output is
//   deterministic for a given input. No polynomial worst-case bound (the Jones
//   DP and the quandle search are budget-limited, and the search is heuristic);
//   in practice instant on this problem's data.
//
//   Complexity: O(n^4) for the Alexander layer in the number of crossings n;
//   exponential worst case for the Jones/quandle layers, kept small by budgets.
//
//   References:
//     K. Reidemeister, Knotentheorie, Springer, 1932 (Reidemeister moves).
//     J. W. Alexander, "Topological invariants of knots and links",
//       Trans. Amer. Math. Soc. 30 (1928), 275-306.
//     R. H. Fox, "Free differential calculus I", Ann. of Math. 57 (1953).
//     L. H. Kauffman, "State models and the Jones polynomial", Topology 26
//       (1987), 395-407 (Kauffman bracket).
//     D. Joyce, "A classifying invariant of knots, the knot quandle",
//       J. Pure Appl. Algebra 23 (1982), 37-65.
//     S. V. Matveev, "Distributive groupoids in knot theory",
//       Math. USSR-Sb. 47 (1984), 73-83.
//     Kauffman (1987), Murasugi (1987), Thistlethwaite (1987): a reduced
//       alternating diagram is knotted (Tait's conjectures).
//
//   One self-contained file, C++17 standard library only. Build:
//     g++ -O2 -std=c++17 -o uva11767-hybrid uva11767-hybrid.cc

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace std;

// ============================================================================
// Planar Knot Diagram Representation
// ============================================================================
// Each alive crossing v has 4 ports p in {0, 1, 2, 3} in CCW order:
//   ports 0, 2 = UNDER-strand
//   ports 1, 3 = OVER-strand
// A-smoothing pairs (0, 1) and (2, 3).
// B-smoothing pairs (1, 2) and (3, 0).
// Crossing sign (given knot orientation):
//   ((over_out + 1) & 3) == under_out ? +1 : -1.

struct Port {
    int v = -1;
    int p = -1;
    bool operator==(const Port& o) const { return v == o.v && p == o.p; }
    bool operator!=(const Port& o) const { return !(*this == o); }
    bool operator<(const Port& o) const {
        return v != o.v ? v < o.v : p < o.p;
    }
};

struct Crossing {
    Port adj[4];
    bool alive = true;
};

struct Diagram {
    vector<Crossing> cr;

    int size() const { return (int)cr.size(); }
    bool empty() const { return cr.empty(); }

    void connect(Port a, Port b) {
        cr[a.v].adj[a.p] = b;
        cr[b.v].adj[b.p] = a;
    }

    void compact() {
        int n = (int)cr.size();
        vector<int> mp(n, -1);
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (cr[i].alive) mp[i] = cnt++;
        }
        if (cnt == n) return;
        vector<Crossing> ncr(cnt);
        for (int i = 0; i < n; ++i) {
            if (!cr[i].alive) continue;
            int ni = mp[i];
            ncr[ni].alive = true;
            for (int p = 0; p < 4; ++p) {
                Port q = cr[i].adj[p];
                ncr[ni].adj[p] = {mp[q.v], q.p};
            }
        }
        cr.swap(ncr);
    }

    // Compute face IDs for every dart (v, p) [face on LEFT of dart (v, p)].
    // Returns number of faces.
    int compute_faces(vector<array<int, 4>>& face_of,
                      vector<vector<Port>>& face_darts) const {
        int n = (int)cr.size();
        face_of.assign(n, {-1, -1, -1, -1});
        face_darts.clear();
        for (int v = 0; v < n; ++v) {
            for (int p = 0; p < 4; ++p) {
                if (face_of[v][p] != -1) continue;
                int fid = (int)face_darts.size();
                face_darts.emplace_back();
                int cv = v, cp = p;
                while (face_of[cv][cp] == -1) {
                    face_of[cv][cp] = fid;
                    face_darts[fid].push_back({cv, cp});
                    Port nxt = cr[cv].adj[cp];
                    cv = nxt.v;
                    cp = (nxt.p + 3) & 3;
                }
            }
        }
        return (int)face_darts.size();
    }

    // Sanity check (useful for debugging / testing): checks symmetry,
    // single knot component, and Euler characteristic F == n + 2.
    bool verify_planar() const {
        int n = (int)cr.size();
        if (n == 0) return true;
        for (int v = 0; v < n; ++v) {
            if (!cr[v].alive) return false;
            for (int p = 0; p < 4; ++p) {
                Port q = cr[v].adj[p];
                if (q.v < 0 || q.v >= n || q.p < 0 || q.p >= 4) return false;
                if (cr[q.v].adj[q.p] != Port{v, p}) return false;
            }
        }
        // Walk knot cycle
        int steps = 0;
        Port cur = {0, 0};
        do {
            Port nxt = cr[cur.v].adj[cur.p];
            cur = {nxt.v, nxt.p ^ 2};
            ++steps;
            if (steps > 2 * n) return false;
        } while (cur != Port{0, 0});
        if (steps != 2 * n) return false;
        vector<array<int, 4>> face_of;
        vector<vector<Port>> face_darts;
        int F = compute_faces(face_of, face_darts);
        return F == n + 2;
    }
};

// ============================================================================
// Grid Parser -> Planar Knot Diagram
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

Diagram parse_grid(int R, int C, const vector<string>& g) {
    struct Node {
        int r, c, layer; // layer 0 = normal/horiz, 1 = vert
    };
    vector<vector<array<int, 2>>> nid(R, vector<array<int, 2>>(C, {-1, -1}));
    vector<vector<int>> cid(R, vector<int>(C, -1));
    vector<Node> nodes;
    int num_cross = 0;

    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            char ch = g[i][j];
            if (ch == '.') continue;
            nid[i][j][0] = (int)nodes.size();
            nodes.push_back({i, j, 0});
            if (is_cross_char(ch)) {
                cid[i][j] = num_cross++;
                nid[i][j][1] = (int)nodes.size();
                nodes.push_back({i, j, 1});
            }
        }
    }

    if (num_cross == 0) return Diagram{};

    int N = (int)nodes.size();
    vector<array<int, 2>> adj(N, {-1, -1});
    vector<int> deg(N, 0);
    auto add_edge = [&](int u, int v) {
        adj[u][deg[u]++] = v;
        adj[v][deg[v]++] = u;
    };

    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (j + 1 < C && can_horiz(g[i][j]) && can_horiz(g[i][j + 1])) {
                add_edge(nid[i][j][0], nid[i][j + 1][0]);
            }
            if (i + 1 < R && can_vert(g[i][j]) && can_vert(g[i + 1][j])) {
                int l1 = is_cross_char(g[i][j]) ? 1 : 0;
                int l2 = is_cross_char(g[i + 1][j]) ? 1 : 0;
                add_edge(nid[i][j][l1], nid[i + 1][j][l2]);
            }
        }
    }

    // Find starting endpoint (degree 1). If closed loop, start at node 0.
    int start = -1;
    for (int i = 0; i < N; ++i) {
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

    auto dir_from_to = [&](int u, int v) -> int {
        int dr = nodes[v].r - nodes[u].r;
        int dc = nodes[v].c - nodes[u].c;
        if (dr == 0 && dc == 1) return 0;  // E
        if (dr == -1 && dc == 0) return 1; // N
        if (dr == 0 && dc == -1) return 2; // W
        return 3;                          // S
    };

    struct Visit {
        int c_id;
        int in_p;
        int out_p;
    };
    vector<Visit> visits;
    visits.reserve(2 * num_cross);

    int prev = -1;
    int cur = start;
    while (cur != -1) {
        int nxt = -1;
        if (deg[cur] == 1) {
            nxt = (adj[cur][0] == prev) ? -1 : adj[cur][0];
        } else if (deg[cur] == 2) {
            nxt = (adj[cur][0] == prev) ? adj[cur][1] : adj[cur][0];
        }

        int r = nodes[cur].r, c = nodes[cur].c;
        char ch = g[r][c];
        if (is_cross_char(ch)) {
            int in_dir, out_dir;
            if (prev != -1) {
                in_dir = dir_from_to(cur, prev);
                out_dir = in_dir ^ 2;
            } else {
                out_dir = dir_from_to(cur, nxt);
                in_dir = out_dir ^ 2;
            }
            int shift = (ch == 'H') ? 1 : 0;
            int in_p = (in_dir + shift) & 3;
            int out_p = (out_dir + shift) & 3;
            visits.push_back({cid[r][c], in_p, out_p});
        }

        prev = cur;
        cur = nxt;
        if (closed_loop && cur == start) break;
    }

    int M = (int)visits.size();
    if (M == 0) return Diagram{};

    // Renumber visited crossings (in case grid has any unused crossings)
    vector<int> remap(num_cross, -1);
    int used = 0;
    for (auto& vs : visits) {
        if (remap[vs.c_id] == -1) remap[vs.c_id] = used++;
        vs.c_id = remap[vs.c_id];
    }

    Diagram D;
    D.cr.resize(used);
    for (int i = 0; i < M; ++i) {
        const auto& a = visits[i];
        const auto& b = visits[(i + 1) % M];
        D.connect({a.c_id, a.out_p}, {b.c_id, b.in_p});
    }
    return D;
}

// ============================================================================
// Diagram Elementary Operations
// ============================================================================

// Extract connected components of alive crossings as independent Diagrams.
vector<Diagram> extract_components(const Diagram& D) {
    int n = D.size();
    vector<int> comp(n, -1);
    vector<Diagram> res;
    vector<int> q;
    for (int i = 0; i < n; ++i) {
        if (!D.cr[i].alive || comp[i] != -1) continue;
        int cid = (int)res.size();
        q.clear();
        q.push_back(i);
        comp[i] = cid;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int u = q[qi];
            for (int p = 0; p < 4; ++p) {
                int v = D.cr[u].adj[p].v;
                if (D.cr[v].alive && comp[v] == -1) {
                    comp[v] = cid;
                    q.push_back(v);
                }
            }
        }
        int sz = (int)q.size();
        vector<int> loc(n, -1);
        for (int k = 0; k < sz; ++k) loc[q[k]] = k;
        Diagram sub;
        sub.cr.resize(sz);
        for (int k = 0; k < sz; ++k) {
            int u = q[k];
            sub.cr[k].alive = true;
            for (int p = 0; p < 4; ++p) {
                Port to = D.cr[u].adj[p];
                sub.cr[k].adj[p] = {loc[to.v], to.p};
            }
        }
        res.push_back(move(sub));
    }
    return res;
}

// Fast O(n) greedy elimination of all direct R1 loops and direct R2 bigons.
// Returns true if any reduction happened.
bool reduce_R1_R2(Diagram& D) {
    bool any_change = false;
    bool changed = true;
    while (changed) {
        changed = false;
        int n = D.size();
        // Direct R1 loops first
        for (int v = 0; v < n; ++v) {
            if (!D.cr[v].alive) continue;
            for (int p = 0; p < 4; ++p) {
                if (D.cr[v].adj[p] == Port{v, (p + 1) & 3}) {
                    Port x = D.cr[v].adj[(p + 2) & 3];
                    Port y = D.cr[v].adj[(p + 3) & 3];
                    D.cr[v].alive = false;
                    if (x.v == v) {
                        D.cr.clear();
                        return true;
                    }
                    D.connect(x, y);
                    changed = true;
                    any_change = true;
                    break;
                }
            }
        }
        if (changed) continue;
        // Direct R2 bigons
        for (int v = 0; v < n; ++v) {
            if (!D.cr[v].alive) continue;
            bool removed = false;
            for (int p = 0; p < 4; ++p) {
                Port uq = D.cr[v].adj[p];
                int u = uq.v, q = uq.p;
                if (u == v || !D.cr[u].alive) continue;
                if ((p & 1) != (q & 1)) continue;
                Port back = D.cr[u].adj[(q + 3) & 3];
                if (back == Port{v, (p + 1) & 3}) {
                    int vp1 = p ^ 2;
                    int vp2 = ((p + 1) & 3) ^ 2;
                    int uq1 = q ^ 2;
                    int uq2 = ((q + 3) & 3) ^ 2;
                    Port srcs[4] = {{v, vp1}, {v, vp2}, {u, uq1}, {u, uq2}};
                    auto bypass = [&](Port x) -> Port {
                        if (x == Port{v, vp1}) return {u, uq1};
                        if (x == Port{u, uq1}) return {v, vp1};
                        if (x == Port{v, vp2}) return {u, uq2};
                        return {v, vp2};
                    };
                    vector<pair<Port, Port>> reconn;
                    for (int k = 0; k < 4; ++k) {
                        Port ext = D.cr[srcs[k].v].adj[srcs[k].p];
                        if (ext.v == v || ext.v == u) continue;
                        Port cur = srcs[k];
                        while (true) {
                            cur = bypass(cur);
                            Port nxt = D.cr[cur.v].adj[cur.p];
                            if (nxt.v != v && nxt.v != u) {
                                reconn.push_back({ext, nxt});
                                break;
                            }
                            cur = nxt;
                        }
                    }
                    D.cr[v].alive = false;
                    D.cr[u].alive = false;
                    if (reconn.empty()) {
                        D.cr.clear();
                        return true;
                    }
                    for (auto& pr : reconn) {
                        D.connect(pr.first, pr.second);
                    }
                    changed = true;
                    any_change = true;
                    removed = true;
                    break;
                }
            }
            if (removed) break;
        }
    }
    if (any_change) D.compact();
    return any_change;
}

// Apply a general overpass/underpass rerouting:
// Replace arc `verts` (with entry/exit ports `in_p`/`out_p`, `is_over`)
// by a path crossing edges represented by darts `cross_darts` (each dart
// A_r -> B_r has F_prev on LEFT and F_next on RIGHT).
// Returns false only if collapsed completely to 0 crossings (in which case D is cleared).
void apply_reroute(Diagram& D,
                   const vector<int>& verts,
                   const vector<int>& in_p,
                   const vector<int>& out_p,
                   bool is_over,
                   const vector<Port>& cross_darts) {
    int k = (int)verts.size();
    int d = (int)cross_darts.size();
    Port S = D.cr[verts[0]].adj[in_p[0]];
    Port T = D.cr[verts[k - 1]].adj[out_p[k - 1]];

    // Snapshot endpoints of edges to subdivide BEFORE mutating graph
    vector<pair<Port, Port>> edges_to_sub(d);
    for (int r = 0; r < d; ++r) {
        Port a = cross_darts[r];
        Port b = D.cr[a.v].adj[a.p];
        edges_to_sub[r] = {a, b};
    }

    int base = D.size();
    D.cr.resize(base + d);

    // Step 1: subdivide each crossed edge with new crossing w_r = base + r
    int a_port = is_over ? 0 : 3;
    int b_port = is_over ? 2 : 1;
    int enter_p = is_over ? 3 : 2;
    int exit_p = is_over ? 1 : 0;

    for (int r = 0; r < d; ++r) {
        int w = base + r;
        D.cr[w].alive = true;
        D.connect(edges_to_sub[r].first, {w, a_port});
        D.connect(edges_to_sub[r].second, {w, b_port});
    }

    // Step 2: wire new path S -> w_0 -> ... -> w_{d-1} -> T
    if (d == 0) {
        D.connect(S, T);
    } else {
        D.connect(S, {base, enter_p});
        for (int r = 0; r + 1 < d; ++r) {
            D.connect({base + r, exit_p}, {base + r + 1, enter_p});
        }
        D.connect({base + d - 1, exit_p}, T);
    }

    // Step 3: smooth out and delete original crossings v_0 .. v_{k-1}
    int pA = is_over ? 0 : 1;
    int pB = is_over ? 2 : 3;
    for (int j = 0; j < k; ++j) {
        int v = verts[j];
        Port x = D.cr[v].adj[pA];
        Port y = D.cr[v].adj[pB];
        D.cr[v].alive = false;
        if (x == Port{v, pB}) {
            // Entire knot collapsed to 0 crossings
            D.cr.clear();
            return;
        }
        D.connect(x, y);
    }
    D.compact();
}

// Extract maximal overpasses and underpasses from a compacted Diagram.
struct PassArc {
    vector<int> verts;
    vector<int> in_p;
    vector<int> out_p;
    bool is_over;
};

vector<PassArc> extract_passes(const Diagram& D) {
    int n = D.size();
    vector<PassArc> passes;
    if (n == 0) return passes;

    struct Step {
        int v, in_p, out_p;
        bool is_over;
    };
    vector<Step> seq;
    seq.reserve(2 * n);
    Port cur = {0, 0};
    for (int i = 0; i < 2 * n; ++i) {
        Port nxt = D.cr[cur.v].adj[cur.p];
        seq.push_back({nxt.v, nxt.p, nxt.p ^ 2, (nxt.p & 1) == 1});
        cur = {nxt.v, nxt.p ^ 2};
    }

    int start = 0;
    for (int i = 0; i < 2 * n; ++i) {
        if (seq[i].is_over != seq[(i + 2 * n - 1) % (2 * n)].is_over) {
            start = i;
            break;
        }
    }

    int idx = 0;
    while (idx < 2 * n) {
        PassArc pa;
        pa.is_over = seq[(start + idx) % (2 * n)].is_over;
        while (idx < 2 * n && seq[(start + idx) % (2 * n)].is_over == pa.is_over) {
            const auto& st = seq[(start + idx) % (2 * n)];
            pa.verts.push_back(st.v);
            pa.in_p.push_back(st.in_p);
            pa.out_p.push_back(st.out_p);
            ++idx;
        }
        passes.push_back(move(pa));
    }
    return passes;
}

// Try to strictly reduce crossing count using overpass/underpass 0-1 BFS rerouting.
bool try_strict_pass_reroute(Diagram& D,
                             const vector<array<int, 4>>& face_of,
                             const vector<vector<Port>>& face_darts) {
    int n = D.size();
    int F = (int)face_darts.size();
    auto passes = extract_passes(D);
    // Try longest passes first for big rapid reductions
    sort(passes.begin(), passes.end(), [](const PassArc& a, const PassArc& b) {
        return a.verts.size() > b.verts.size();
    });

    vector<array<int, 4>> dart_tag(n, {0, 0, 0, 0}); // stamp-based
    int cur_tag = 0;

    vector<int> vis(F, 0), dist(F, 0), par_f(F, -1);
    vector<Port> par_d(F, {-1, -1});
    int cur_vis = 0;
    deque<int> dq;

    for (const auto& pa : passes) {
        int k = (int)pa.verts.size();
        if (k < 2) continue;

        int tag_zero = ++cur_tag;
        int tag_forbid = ++cur_tag;

        // Mark internal edges of alpha as weight 0
        for (int j = 0; j + 1 < k; ++j) {
            Port a = {pa.verts[j], pa.out_p[j]};
            Port b = {pa.verts[j + 1], pa.in_p[j + 1]};
            dart_tag[a.v][a.p] = tag_zero;
            dart_tag[b.v][b.p] = tag_zero;
        }

        // Mark e_start and e_end as forbidden
        Port p_in0 = {pa.verts[0], pa.in_p[0]};
        Port S = D.cr[p_in0.v].adj[p_in0.p];
        Port p_outk = {pa.verts[k - 1], pa.out_p[k - 1]};
        Port T = D.cr[p_outk.v].adj[p_outk.p];
        dart_tag[p_in0.v][p_in0.p] = tag_forbid;
        dart_tag[S.v][S.p] = tag_forbid;
        dart_tag[p_outk.v][p_outk.p] = tag_forbid;
        dart_tag[T.v][T.p] = tag_forbid;

        int fs1 = face_of[p_in0.v][p_in0.p];
        int fs2 = face_of[S.v][S.p];
        int ft1 = face_of[p_outk.v][p_outk.p];
        int ft2 = face_of[T.v][T.p];

        ++cur_vis;
        dq.clear();

        auto push_src = [&](int f) {
            if (vis[f] != cur_vis) {
                vis[f] = cur_vis;
                dist[f] = 0;
                par_f[f] = -1;
                par_d[f] = {-1, -1};
                dq.push_back(f);
            }
        };
        push_src(fs1);
        push_src(fs2);

        int found_f = -1;
        while (!dq.empty()) {
            int f = dq.front();
            dq.pop_front();
            int df = dist[f];
            if (f == ft1 || f == ft2) {
                found_f = f;
                break;
            }
            for (const Port& drt : face_darts[f]) {
                int tg = dart_tag[drt.v][drt.p];
                if (tg == tag_forbid) continue;
                int w = (tg == tag_zero) ? 0 : 1;
                if (w == 1 && df >= k - 1) continue;
                Port opp = D.cr[drt.v].adj[drt.p];
                int nf = face_of[opp.v][opp.p];
                int nd = df + w;
                if (vis[nf] != cur_vis || nd < dist[nf]) {
                    vis[nf] = cur_vis;
                    dist[nf] = nd;
                    par_f[nf] = f;
                    par_d[nf] = drt;
                    if (w == 0) dq.push_front(nf);
                    else dq.push_back(nf);
                }
            }
        }

        if (found_f != -1) {
            vector<Port> cross_darts;
            int cf = found_f;
            while (par_f[cf] != -1) {
                Port drt = par_d[cf];
                if (dart_tag[drt.v][drt.p] != tag_zero) {
                    cross_darts.push_back(drt);
                }
                cf = par_f[cf];
            }
            reverse(cross_darts.begin(), cross_darts.end());
            apply_reroute(D, pa.verts, pa.in_p, pa.out_p, pa.is_over, cross_darts);
            return true;
        }
    }
    return false;
}

// ============================================================================
// Layer 1: Full Deterministic Simplifier (R1, R2, Nugatory, 2-Cut, Pass-Reroute)
// Returns simplified prime components (empty vector = PROVEN UNKNOT).
// ============================================================================
void simplify_deterministic_rec(Diagram D, vector<Diagram>& out) {
    while (!D.empty()) {
        reduce_R1_R2(D);
        if (D.empty()) return;

        int n = D.size();
        vector<array<int, 4>> face_of;
        vector<vector<Port>> face_darts;
        D.compute_faces(face_of, face_darts);

        // 1. Check nugatory crossings (cut vertices)
        bool split_done = false;
        for (int v = 0; v < n; ++v) {
            if (face_of[v][0] == face_of[v][2] || face_of[v][1] == face_of[v][3]) {
                int b = (face_of[v][0] == face_of[v][2]) ? 1 : 2;
                Port a1 = D.cr[v].adj[b];
                Port a2 = D.cr[v].adj[(b + 1) & 3];
                Port b1 = D.cr[v].adj[(b + 2) & 3];
                Port b2 = D.cr[v].adj[(b + 3) & 3];
                D.cr[v].alive = false;
                if (a1.v != v) D.connect(a1, a2);
                if (b1.v != v) D.connect(b1, b2);
                auto comps = extract_components(D);
                for (auto& c : comps) simplify_deterministic_rec(move(c), out);
                split_done = true;
                break;
            }
        }
        if (split_done) return;

        // 2. Check 2-edge cuts (connected sum splits)
        struct EdgeFaceKey {
            int f1, f2;
            Port a, b;
            bool operator<(const EdgeFaceKey& o) const {
                if (f1 != o.f1) return f1 < o.f1;
                return f2 < o.f2;
            }
        };
        vector<EdgeFaceKey> edges;
        edges.reserve(2 * n);
        for (int v = 0; v < n; ++v) {
            for (int p = 0; p < 4; ++p) {
                Port a = {v, p};
                Port b = D.cr[v].adj[p];
                if (a < b) {
                    int f1 = face_of[a.v][a.p];
                    int f2 = face_of[b.v][b.p];
                    if (f1 > f2) swap(f1, f2);
                    edges.push_back({f1, f2, a, b});
                }
            }
        }
        sort(edges.begin(), edges.end());
        for (size_t i = 0; i + 1 < edges.size(); ++i) {
            if (edges[i].f1 == edges[i + 1].f1 && edges[i].f2 == edges[i + 1].f2) {
                Port a1 = edges[i].a, b1 = edges[i].b;
                Port a2 = edges[i + 1].a, b2 = edges[i + 1].b;
                // BFS from a1.v without using e1 or e2
                vector<uint8_t> in_c1(n, 0);
                vector<int> q = {a1.v};
                in_c1[a1.v] = 1;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int u = q[qi];
                    for (int p = 0; p < 4; ++p) {
                        Port src = {u, p};
                        if (src == a1 || src == b1 || src == a2 || src == b2) continue;
                        int w = D.cr[u].adj[p].v;
                        if (!in_c1[w]) {
                            in_c1[w] = 1;
                            q.push_back(w);
                        }
                    }
                }
                if (!in_c1[b1.v]) {
                    if (in_c1[a2.v] && !in_c1[b2.v]) {
                        D.connect(a1, a2);
                        D.connect(b1, b2);
                    } else {
                        D.connect(a1, b2);
                        D.connect(b1, a2);
                    }
                    auto comps = extract_components(D);
                    for (auto& c : comps) simplify_deterministic_rec(move(c), out);
                    return;
                }
            }
        }

        // 3. Strictly-reducing overpass / underpass rerouting
        if (try_strict_pass_reroute(D, face_of, face_darts)) {
            continue;
        }

        // Fixed point reached
        out.push_back(move(D));
        return;
    }
}

vector<Diagram> simplify_deterministic(Diagram D) {
    vector<Diagram> res;
    simplify_deterministic_rec(move(D), res);
    return res;
}

// ============================================================================
// Layer 2: Alternating Test & Sparse-to-Dense Modular Alexander Polynomial
// ============================================================================

bool is_alternating(const Diagram& D) {
    int n = D.size();
    if (n == 0) return false;
    Port cur = {0, 0};
    int last_parity = -1;
    for (int i = 0; i < 2 * n; ++i) {
        Port nxt = D.cr[cur.v].adj[cur.p];
        int par = nxt.p & 1;
        if (last_parity != -1 && par == last_parity) return false;
        last_parity = par;
        cur = {nxt.v, nxt.p ^ 2};
    }
    return true;
}

struct WirtingerCross {
    int over_arc;
    int in_arc;
    int out_arc;
    int sign; // +1 or -1
};

vector<WirtingerCross> build_wirtinger(const Diagram& D) {
    int n = D.size();
    vector<WirtingerCross> wc(n);
    vector<int> over_out(n, -1), under_out(n, -1);

    // Start walking right after leaving an under-crossing (vertex 0, port 0)
    // Port 0 of vertex 0 is an under-port.
    Port cur = {0, 0};
    int cur_arc = 0;
    wc[0].out_arc = 0;
    under_out[0] = 0;

    for (int i = 0; i < 2 * n; ++i) {
        Port nxt = D.cr[cur.v].adj[cur.p];
        int v = nxt.v, in_p = nxt.p, out_p = nxt.p ^ 2;
        if (in_p & 1) {
            // Over-crossing
            wc[v].over_arc = cur_arc;
            over_out[v] = out_p;
        } else {
            // Under-crossing
            wc[v].in_arc = cur_arc;
            if (i + 1 < 2 * n) {
                ++cur_arc;
                wc[v].out_arc = cur_arc;
                under_out[v] = out_p;
            }
        }
        cur = {v, out_p};
    }

    for (int v = 0; v < n; ++v) {
        wc[v].sign = (((over_out[v] + 1) & 3) == under_out[v]) ? +1 : -1;
    }
    return wc;
}

static inline uint32_t mod_pow(uint64_t a, uint64_t e, uint32_t mod) {
    uint64_t r = 1;
    a %= mod;
    while (e > 0) {
        if (e & 1) r = (r * a) % mod;
        a = (a * a) % mod;
        e >>= 1;
    }
    return (uint32_t)r;
}

// Computes determinant up to sign (i.e. +-det) modulo prime P using
// Markowitz sparse elimination switching to dense Gaussian elimination.
uint32_t det_up_to_sign_mod(int m,
                            vector<vector<pair<int, uint32_t>>> rows,
                            uint32_t P) {
    if (m == 0) return 1;
    vector<uint8_t> row_alive(m, 1);
    vector<uint8_t> col_alive(m, 1);
    vector<int> col_deg(m, 0);
    vector<vector<int>> col_rows(m);

    long long total_nnz = 0;
    for (int r = 0; r < m; ++r) {
        sort(rows[r].begin(), rows[r].end());
        total_nnz += (long long)rows[r].size();
        for (auto& kv : rows[r]) {
            col_deg[kv.first]++;
            col_rows[kv.first].push_back(r);
        }
    }

    int rem = m;
    uint64_t det = 1;
    vector<pair<int, uint32_t>> buf;

    while (rem > 0) {
        // Switch to dense elimination when submatrix is small and moderately dense
        if (rem <= 280 && total_nnz * 8 >= 1LL * rem * rem) {
            break;
        }

        // Find alive row with smallest nnz
        int best_r = -1;
        int best_sz = 1e9;
        for (int r = 0; r < m; ++r) {
            if (!row_alive[r]) continue;
            int sz = (int)rows[r].size();
            if (sz == 0) return 0;
            if (sz < best_sz) {
                best_sz = sz;
                best_r = r;
                if (sz <= 2) break;
            }
        }
        if (best_r == -1) return 0;

        // Pick column in best_r with minimum col_deg
        int piv_c = -1;
        uint32_t piv_v = 0;
        int best_cd = 1e9;
        for (auto& kv : rows[best_r]) {
            if (col_deg[kv.first] < best_cd) {
                best_cd = col_deg[kv.first];
                piv_c = kv.first;
                piv_v = kv.second;
            }
        }
        if (piv_v == 0) return 0;

        det = (det * piv_v) % P;
        uint32_t inv_piv = mod_pow(piv_v, P - 2, P);

        row_alive[best_r] = 0;
        col_alive[piv_c] = 0;
        --rem;
        total_nnz -= (long long)rows[best_r].size();
        for (auto& kv : rows[best_r]) {
            col_deg[kv.first]--;
        }

        // Eliminate piv_c from all other alive rows containing it
        auto piv_row = rows[best_r]; // sorted by col
        for (int r2 : col_rows[piv_c]) {
            if (!row_alive[r2]) continue;
            // Find piv_c in rows[r2]
            auto& R2 = rows[r2];
            auto it = lower_bound(R2.begin(), R2.end(), make_pair(piv_c, 0u),
                                  [](const pair<int, uint32_t>& a, const pair<int, uint32_t>& b) {
                                      return a.first < b.first;
                                  });
            if (it == R2.end() || it->first != piv_c) continue;
            uint32_t factor = (uint64_t)it->second * inv_piv % P;

            // Merge R2 - factor * piv_row
            buf.clear();
            buf.reserve(R2.size() + piv_row.size());
            size_t i = 0, j = 0;
            total_nnz -= (long long)R2.size();
            while (i < R2.size() && j < piv_row.size()) {
                if (R2[i].first < piv_row[j].first) {
                    buf.push_back(R2[i++]);
                } else if (R2[i].first > piv_row[j].first) {
                    int c = piv_row[j].first;
                    uint32_t sub = (uint64_t)factor * piv_row[j].second % P;
                    uint32_t nv = (sub == 0) ? 0 : (P - sub);
                    if (nv != 0) {
                        buf.push_back({c, nv});
                        col_deg[c]++;
                        col_rows[c].push_back(r2);
                    }
                    ++j;
                } else {
                    int c = R2[i].first;
                    uint32_t sub = (uint64_t)factor * piv_row[j].second % P;
                    uint32_t nv = (R2[i].second >= sub) ? (R2[i].second - sub) : (R2[i].second + P - sub);
                    if (nv != 0) {
                        buf.push_back({c, nv});
                    } else {
                        col_deg[c]--;
                    }
                    ++i;
                    ++j;
                }
            }
            while (i < R2.size()) buf.push_back(R2[i++]);
            while (j < piv_row.size()) {
                int c = piv_row[j].first;
                uint32_t sub = (uint64_t)factor * piv_row[j].second % P;
                uint32_t nv = (sub == 0) ? 0 : (P - sub);
                if (nv != 0) {
                    buf.push_back({c, nv});
                    col_deg[c]++;
                    col_rows[c].push_back(r2);
                }
                ++j;
            }
            if (buf.empty()) return 0;
            R2.swap(buf);
            total_nnz += (long long)R2.size();
        }
        rows[best_r].clear();
        col_rows[piv_c].clear();
    }

    if (rem > 0) {
        // Dense elimination on remaining rem x rem submatrix
        vector<int> col_map(m, -1);
        int cc = 0;
        for (int c = 0; c < m; ++c) {
            if (col_alive[c]) col_map[c] = cc++;
        }
        vector<uint32_t> A((size_t)rem * rem, 0);
        int rr = 0;
        for (int r = 0; r < m; ++r) {
            if (!row_alive[r]) continue;
            uint32_t* row_ptr = &A[(size_t)rr * rem];
            for (auto& kv : rows[r]) {
                row_ptr[col_map[kv.first]] = kv.second;
            }
            ++rr;
        }
        for (int i = 0; i < rem; ++i) {
            int piv = -1;
            for (int r = i; r < rem; ++r) {
                if (A[(size_t)r * rem + i] != 0) {
                    piv = r;
                    break;
                }
            }
            if (piv == -1) return 0;
            if (piv != i) {
                for (int c = i; c < rem; ++c) {
                    swap(A[(size_t)i * rem + c], A[(size_t)piv * rem + c]);
                }
            }
            uint32_t pv = A[(size_t)i * rem + i];
            det = (det * pv) % P;
            uint32_t inv_pv = mod_pow(pv, P - 2, P);
            const uint32_t* row_i = &A[(size_t)i * rem];
            for (int r = i + 1; r < rem; ++r) {
                uint32_t* row_r = &A[(size_t)r * rem];
                uint32_t vr = row_r[i];
                if (vr == 0) continue;
                uint64_t fac = (uint64_t)vr * inv_pv % P;
                for (int c = i + 1; c < rem; ++c) {
                    uint32_t v = row_i[c];
                    if (v != 0) {
                        uint64_t sub = fac * v % P;
                        uint32_t cur_v = row_r[c];
                        row_r[c] = (cur_v >= sub) ? (cur_v - (uint32_t)sub) : (cur_v + P - (uint32_t)sub);
                    }
                }
            }
        }
    }

    return (uint32_t)det;
}

uint32_t eval_alexander_minor(const vector<WirtingerCross>& wc, uint32_t t, uint32_t P) {
    int n = (int)wc.size();
    int m = n - 1;
    if (m <= 0) return 1;
    vector<vector<pair<int, uint32_t>>> rows(m);

    auto add_entry = [&](vector<pair<int, uint32_t>>& row, int col, uint32_t val) {
        if (col == m || val == 0) return; // drop last column
        for (auto& kv : row) {
            if (kv.first == col) {
                kv.second += val;
                if (kv.second >= P) kv.second -= P;
                return;
            }
        }
        row.push_back({col, val});
    };

    uint32_t one_minus_t = (1 >= t) ? (1 - t) : (1 + P - t);
    uint32_t t_minus_1 = (t >= 1) ? (t - 1) : (t + P - 1);
    uint32_t neg_one = P - 1;
    uint32_t neg_t = (t == 0) ? 0 : (P - t);

    for (int i = 0; i < m; ++i) {
        auto& row = rows[i];
        row.reserve(3);
        const auto& c = wc[i];
        if (c.sign == +1) {
            add_entry(row, c.over_arc, one_minus_t);
            add_entry(row, c.in_arc, t);
            add_entry(row, c.out_arc, neg_one);
        } else {
            add_entry(row, c.over_arc, t_minus_1);
            add_entry(row, c.in_arc, 1);
            add_entry(row, c.out_arc, neg_t);
        }
        // Remove accidental zeros from cancellation
        row.erase(remove_if(row.begin(), row.end(),
                            [](const pair<int, uint32_t>& kv) { return kv.second == 0; }),
                  row.end());
    }
    return det_up_to_sign_mod(m, move(rows), P);
}

bool alexander_is_nontrivial(const Diagram& D) {
    int n = D.size();
    if (n <= 2) return false;
    auto wc = build_wirtinger(D);

    auto check_prime = [&](uint32_t P, uint32_t t1, uint32_t t2, bool check_neg1) -> bool {
        if (check_neg1) {
            uint32_t d0 = eval_alexander_minor(wc, P - 1, P);
            if (d0 != 1 && d0 != P - 1) return true;
        }
        uint32_t d1 = eval_alexander_minor(wc, t1, P);
        if (d1 == 0) return true;
        uint32_t d2 = eval_alexander_minor(wc, t2, P);
        if (d2 == 0) return true;

        uint64_t d1sq = (uint64_t)d1 * d1 % P;
        uint64_t d2sq = (uint64_t)d2 * d2 % P;
        uint64_t t1sq = (uint64_t)t1 * t1 % P;
        uint64_t t2sq = (uint64_t)t2 * t2 % P;

        uint64_t p1 = 1, p2 = 1;
        for (int k = 0; k <= n - 1; ++k) {
            if (p1 == d1sq && p2 == d2sq) return false;
            p1 = p1 * t1sq % P;
            p2 = p2 * t2sq % P;
        }
        return true; // Proven Delta_K(t) != 1!
    };

    if (check_prime(1000000007u, 23456789u, 987654321u, true)) return true;
    if (check_prime(1000000009u, 135792468u, 864297531u, false)) return true;
    return false;
}

// ============================================================================
// Layer 3: Hard-Unknot Local Search (R3, Generalized Rerouting, Inverse R2)
// ============================================================================

struct R3Move {
    int u, v;
    int u_in, u_out, v_in, v_out;
    Port g0, g1;
};

vector<R3Move> find_all_R3_moves(const Diagram& D,
                                 const vector<array<int, 4>>& face_of,
                                 const vector<vector<Port>>& face_darts) {
    vector<R3Move> moves;
    for (size_t f = 0; f < face_darts.size(); ++f) {
        if (face_darts[f].size() != 3) continue;
        Port d[3] = {face_darts[f][0], face_darts[f][1], face_darts[f][2]};
        if (d[0].v == d[1].v || d[1].v == d[2].v || d[2].v == d[0].v) continue;

        for (int i = 0; i < 3; ++i) {
            Port u_out_port = d[i];
            Port v_in_port = D.cr[u_out_port.v].adj[u_out_port.p];
            if (((u_out_port.p & 1) == 1) && ((v_in_port.p & 1) == 1)) {
                int u = u_out_port.v, pu = u_out_port.p;
                int v = v_in_port.v, pv = v_in_port.p;
                Port v_to_w = d[(i + 1) % 3];
                Port w_from_v = D.cr[v_to_w.v].adj[v_to_w.p];
                Port w_to_u = d[(i + 2) % 3];
                int w = w_to_u.v;
                int ew1 = w_from_v.p ^ 2;
                int ew2 = w_to_u.p ^ 2;

                Port g0 = {w, ew1};
                Port g1 = {w, ew2};
                Port g0_opp = D.cr[g0.v].adj[g0.p];
                Port g1_opp = D.cr[g1.v].adj[g1.p];

                Port e_start_a = {u, pu ^ 2};
                Port e_start_b = D.cr[u].adj[pu ^ 2];
                Port e_end_a = {v, pv ^ 2};
                Port e_end_b = D.cr[v].adj[pv ^ 2];

                auto same_edge = [](Port a, Port b, Port c, Port d2) {
                    return (a == c && b == d2) || (a == d2 && b == c);
                };
                if (same_edge(g0, g0_opp, e_start_a, e_start_b)) continue;
                if (same_edge(g0, g0_opp, e_end_a, e_end_b)) continue;
                if (same_edge(g1, g1_opp, e_start_a, e_start_b)) continue;
                if (same_edge(g1, g1_opp, e_end_a, e_end_b)) continue;
                if (same_edge(g0, g0_opp, g1, g1_opp)) continue;

                // Verify face chain: left(g0) in {F_s1, F_s2}, right(g0) == left(g1), right(g1) in {F_t1, F_t2}
                int fs1 = face_of[e_start_a.v][e_start_a.p];
                int fs2 = face_of[e_start_b.v][e_start_b.p];
                int ft1 = face_of[e_end_a.v][e_end_a.p];
                int ft2 = face_of[e_end_b.v][e_end_b.p];
                int l0 = face_of[g0.v][g0.p];
                int r0 = face_of[g0_opp.v][g0_opp.p];
                int l1 = face_of[g1.v][g1.p];
                int r1 = face_of[g1_opp.v][g1_opp.p];
                if ((l0 == fs1 || l0 == fs2) && r0 == l1 && (r1 == ft1 || r1 == ft2)) {
                    // Ensure simple face path (no repeated faces)
                    if (l0 != r0 && r0 != r1 && l0 != r1) {
                        moves.push_back({u, v, pu ^ 2, pu, pv, pv ^ 2, g0, g1});
                    }
                }
                break;
            }
        }
    }
    return moves;
}

// Inverse R2 move: pull e1 = (a1 -> b1) OVER e2 = (a2 -> b2), where both darts
// have the SAME face F on their left.
bool apply_inv_R2(Diagram& D, Port a1, Port a2) {
    Port b1 = D.cr[a1.v].adj[a1.p];
    Port b2 = D.cr[a2.v].adj[a2.p];
    if (a1 == a2 || a1 == b2) return false;

    int u = D.size();
    int v = u + 1;
    D.cr.resize(u + 2);
    D.cr[u].alive = true;
    D.cr[v].alive = true;

    // u: 0=v(2), 1=v(1), 2=b2, 3=a1
    // v: 0=a2, 1=u(1), 2=u(0), 3=b1
    D.connect({u, 0}, {v, 2});
    D.connect({u, 1}, {v, 1});
    D.connect({u, 3}, a1);
    D.connect({v, 3}, b1);
    D.connect({v, 0}, a2);
    D.connect({u, 2}, b2);
    return true;
}

// Random equal-or-slightly-longer pass rerouting (forbids 1 orthogonal edge
// to force a non-trivial rerouting).
bool try_random_pass_reroute(Diagram& D, int max_delta, mt19937& rng) {
    int n = D.size();
    if (n == 0) return false;
    vector<array<int, 4>> face_of;
    vector<vector<Port>> face_darts;
    int F = D.compute_faces(face_of, face_darts);

    auto passes = extract_passes(D);
    // Also collect sub-arcs of length 2..min(len, 5)
    vector<PassArc> cands;
    for (const auto& pa : passes) {
        int L = (int)pa.verts.size();
        if (L >= 2) cands.push_back(pa);
        if (L >= 3) {
            for (int st = 0; st + 2 <= L; ++st) {
                PassArc sub;
                sub.is_over = pa.is_over;
                sub.verts.assign(pa.verts.begin() + st, pa.verts.begin() + st + 2);
                sub.in_p.assign(pa.in_p.begin() + st, pa.in_p.begin() + st + 2);
                sub.out_p.assign(pa.out_p.begin() + st, pa.out_p.begin() + st + 2);
                cands.push_back(move(sub));
            }
        }
    }
    if (cands.empty()) return false;
    shuffle(cands.begin(), cands.end(), rng);

    vector<array<int, 4>> dart_tag(n, {0, 0, 0, 0});
    int cur_tag = 0;
    vector<int> vis(F, 0), dist(F, 0), par_f(F, -1);
    vector<Port> par_d(F, {-1, -1});
    int cur_vis = 0;
    deque<int> dq;

    int tries = min((int)cands.size(), 12);
    for (int ci = 0; ci < tries; ++ci) {
        const auto& pa = cands[ci];
        int k = (int)pa.verts.size();
        int max_d = k + max_delta;

        int tag_zero = ++cur_tag;
        int tag_forbid = ++cur_tag;

        for (int j = 0; j + 1 < k; ++j) {
            Port a = {pa.verts[j], pa.out_p[j]};
            Port b = {pa.verts[j + 1], pa.in_p[j + 1]};
            dart_tag[a.v][a.p] = tag_zero;
            dart_tag[b.v][b.p] = tag_zero;
        }

        // Forbid one orthogonal edge of a random vertex in pa to force a genuinely new routing
        int fj = (int)(rng() % k);
        int orth_p = pa.is_over ? ((rng() & 1) ? 0 : 2) : ((rng() & 1) ? 1 : 3);
        Port fa = {pa.verts[fj], orth_p};
        Port fb = D.cr[fa.v].adj[fa.p];
        dart_tag[fa.v][fa.p] = tag_forbid;
        dart_tag[fb.v][fb.p] = tag_forbid;

        Port p_in0 = {pa.verts[0], pa.in_p[0]};
        Port S = D.cr[p_in0.v].adj[p_in0.p];
        Port p_outk = {pa.verts[k - 1], pa.out_p[k - 1]};
        Port T = D.cr[p_outk.v].adj[p_outk.p];
        dart_tag[p_in0.v][p_in0.p] = tag_forbid;
        dart_tag[S.v][S.p] = tag_forbid;
        dart_tag[p_outk.v][p_outk.p] = tag_forbid;
        dart_tag[T.v][T.p] = tag_forbid;

        int fs1 = face_of[p_in0.v][p_in0.p];
        int fs2 = face_of[S.v][S.p];
        int ft1 = face_of[p_outk.v][p_outk.p];
        int ft2 = face_of[T.v][T.p];

        ++cur_vis;
        dq.clear();
        auto push_src = [&](int f) {
            if (vis[f] != cur_vis) {
                vis[f] = cur_vis;
                dist[f] = 0;
                par_f[f] = -1;
                par_d[f] = {-1, -1};
                dq.push_back(f);
            }
        };
        if (rng() & 1) { push_src(fs1); push_src(fs2); }
        else { push_src(fs2); push_src(fs1); }

        int found_f = -1;
        while (!dq.empty()) {
            int f = dq.front();
            dq.pop_front();
            int df = dist[f];
            if (f == ft1 || f == ft2) {
                found_f = f;
                break;
            }
            const auto& darts = face_darts[f];
            int ds = (int)darts.size();
            int off = ds ? (int)(rng() % ds) : 0;
            for (int di = 0; di < ds; ++di) {
                const Port& drt = darts[(di + off) % ds];
                int tg = dart_tag[drt.v][drt.p];
                if (tg == tag_forbid) continue;
                int w = (tg == tag_zero) ? 0 : 1;
                if (w == 1 && df >= max_d) continue;
                Port opp = D.cr[drt.v].adj[drt.p];
                int nf = face_of[opp.v][opp.p];
                int nd = df + w;
                if (vis[nf] != cur_vis || nd < dist[nf]) {
                    vis[nf] = cur_vis;
                    dist[nf] = nd;
                    par_f[nf] = f;
                    par_d[nf] = drt;
                    if (w == 0) dq.push_front(nf);
                    else dq.push_back(nf);
                }
            }
        }

        if (found_f != -1) {
            vector<Port> cross_darts;
            int cf = found_f;
            while (par_f[cf] != -1) {
                Port drt = par_d[cf];
                if (dart_tag[drt.v][drt.p] != tag_zero) {
                    cross_darts.push_back(drt);
                }
                cf = par_f[cf];
            }
            reverse(cross_darts.begin(), cross_darts.end());
            apply_reroute(D, pa.verts, pa.in_p, pa.out_p, pa.is_over, cross_darts);
            return true;
        }
    }
    return false;
}

// ============================================================================
// Layer 4A: Kauffman Bracket / Jones Polynomial Evaluation via Frontier DP
// ============================================================================

struct Key128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Key128& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Key128& o) const { return !(*this == o); }
};

struct FlatHashMap128 {
    static constexpr Key128 EMPTY = {~0ULL, ~0ULL};
    vector<Key128> keys;
    vector<uint32_t> vals;
    size_t mask = 0;
    size_t sz = 0;

    void init(size_t cap_pow2) {
        keys.assign(cap_pow2, EMPTY);
        vals.assign(cap_pow2, 0);
        mask = cap_pow2 - 1;
        sz = 0;
    }

    static inline size_t hash128(const Key128& x) {
        uint64_t h = x.lo ^ (x.hi * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return (size_t)h;
    }

    void grow() {
        size_t ncap = keys.size() * 2;
        vector<Key128> nk(ncap, EMPTY);
        vector<uint32_t> nv(ncap, 0);
        size_t nmask = ncap - 1;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == EMPTY) continue;
            size_t idx = hash128(keys[i]) & nmask;
            while (nk[idx] != EMPTY) idx = (idx + 1) & nmask;
            nk[idx] = keys[i];
            nv[idx] = vals[i];
        }
        keys.swap(nk);
        vals.swap(nv);
        mask = nmask;
    }

    void add(const Key128& k, uint32_t v, uint32_t P) {
        if (v == 0) return;
        if ((sz + 1) * 10 >= keys.size() * 7) grow();
        size_t idx = hash128(k) & mask;
        while (keys[idx] != EMPTY && keys[idx] != k) {
            idx = (idx + 1) & mask;
        }
        if (keys[idx] == EMPTY) {
            keys[idx] = k;
            vals[idx] = v;
            ++sz;
        } else {
            uint32_t nv = vals[idx] + v;
            if (nv >= P) nv -= P;
            vals[idx] = nv;
        }
    }
};

// Greedy minimum-frontier vertex ordering
pair<vector<int>, int> find_best_frontier_order(const Diagram& D) {
    int n = D.size();
    vector<int> best_order;
    int best_W = 1e9;

    int starts = min(n, 32);
    for (int s_idx = 0; s_idx < starts; ++s_idx) {
        int s = (s_idx * n) / starts;
        vector<int> order;
        order.reserve(n);
        vector<uint8_t> placed(n, 0);
        vector<int> deg_in(n, 0);

        int cur_w = 0, max_w = 0;
        auto place = [&](int v) {
            placed[v] = 1;
            order.push_back(v);
            int delta = 4 - 2 * deg_in[v];
            cur_w += delta;
            if (cur_w > max_w) max_w = cur_w;
            for (int p = 0; p < 4; ++p) {
                int u = D.cr[v].adj[p].v;
                if (!placed[u]) deg_in[u]++;
            }
        };

        place(s);
        for (int step = 1; step < n; ++step) {
            int best_v = -1;
            int best_d = -1;
            int best_tie = -1;
            for (int v = 0; v < n; ++v) {
                if (placed[v]) continue;
                if (deg_in[v] > best_d) {
                    best_d = deg_in[v];
                    best_v = v;
                    best_tie = 0;
                    for (int p = 0; p < 4; ++p) {
                        int u = D.cr[v].adj[p].v;
                        if (!placed[u] && deg_in[u] > 0) best_tie++;
                    }
                } else if (deg_in[v] == best_d && best_d > 0) {
                    int tie = 0;
                    for (int p = 0; p < 4; ++p) {
                        int u = D.cr[v].adj[p].v;
                        if (!placed[u] && deg_in[u] > 0) tie++;
                    }
                    if (tie > best_tie) {
                        best_tie = tie;
                        best_v = v;
                    }
                }
            }
            place(best_v);
            if (max_w >= best_W) break;
        }
        if ((int)order.size() == n && max_w < best_W) {
            best_W = max_w;
            best_order = move(order);
        }
    }
    return {best_order, best_W};
}

// Returns +1 if PROVEN KNOTTED (Jones != 1), 0 if completed and Jones == 1,
// -1 if aborted due to frontier width or state cap.
int jones_check(const Diagram& D, int max_states = 120000) {
    int n = D.size();
    if (n == 0) return 0;

    // Guard against self-loops (simplify_deterministic already removes them,
    // but guarding here keeps jones_check 100% sound if called directly).
    for (int v = 0; v < n; ++v) {
        for (int p = 0; p < 4; ++p) {
            if (D.cr[v].adj[p].v == v) return -1;
        }
    }

    auto [order, max_W] = find_best_frontier_order(D);
    if (max_W > 22) return -1;

    // Assign unique edge IDs 0 .. 2n-1
    vector<array<int, 4>> eid(n, {-1, -1, -1, -1});
    int num_e = 0;
    for (int v = 0; v < n; ++v) {
        for (int p = 0; p < 4; ++p) {
            if (eid[v][p] != -1) continue;
            Port q = D.cr[v].adj[p];
            eid[v][p] = eid[q.v][q.p] = num_e++;
        }
    }

    // Compute writhe
    auto wc = build_wirtinger(D);
    int writhe = 0;
    for (const auto& c : wc) writhe += c.sign;

    constexpr uint32_t P = 1000000007u;
    const uint32_t A_vals[2] = {5u, 17u};

    for (uint32_t A : A_vals) {
        uint32_t invA = mod_pow(A, P - 2, P);
        uint32_t A2 = (uint64_t)A * A % P;
        uint32_t invA2 = (uint64_t)invA * invA % P;
        uint32_t d_loop = (P - (A2 + invA2) % P) % P;

        FlatHashMap128 dp, ndp;
        dp.init(64);
        dp.add({0ULL, 0ULL}, 1, P);

        vector<int> frontier;
        for (int step = 0; step < n; ++step) {
            int v = order[step];
            int old_w = (int)frontier.size();

            int in_slot[4] = {-1, -1, -1, -1};
            uint8_t absorbed[28] = {0};
            for (int p = 0; p < 4; ++p) {
                int e = eid[v][p];
                for (int s = 0; s < old_w; ++s) {
                    if (frontier[s] == e) {
                        in_slot[p] = s;
                        absorbed[s] = 1;
                        break;
                    }
                }
            }

            vector<int> new_frontier;
            int old_to_new[28];
            for (int s = 0; s < old_w; ++s) {
                if (!absorbed[s]) {
                    old_to_new[s] = (int)new_frontier.size();
                    new_frontier.push_back(frontier[s]);
                } else {
                    old_to_new[s] = -1;
                }
            }

            int node_of_port[4];
            int out_to_new[4];
            int out_cnt = 0;
            for (int p = 0; p < 4; ++p) {
                if (in_slot[p] != -1) {
                    node_of_port[p] = in_slot[p];
                } else {
                    node_of_port[p] = old_w + out_cnt;
                    out_to_new[out_cnt] = (int)new_frontier.size();
                    new_frontier.push_back(eid[v][p]);
                    ++out_cnt;
                }
            }

            int new_w = (int)new_frontier.size();
            int total_nodes = old_w + out_cnt;

            // Map each new_i to starting (node, is_old_surviving)
            int new_start_node[28];
            uint8_t new_is_surv[28];
            int idx_tmp = 0;
            for (int s = 0; s < old_w; ++s) {
                if (!absorbed[s]) {
                    new_start_node[idx_tmp] = s;
                    new_is_surv[idx_tmp] = 1;
                    ++idx_tmp;
                }
            }
            for (int k = 0; k < out_cnt; ++k) {
                new_start_node[idx_tmp] = old_w + k;
                new_is_surv[idx_tmp] = 0;
                ++idx_tmp;
            }

            size_t init_cap = 64;
            while (init_cap < dp.sz * 3) init_cap *= 2;
            ndp.init(init_cap);

            int M[28];
            int new_M[28];
            int chord[32];
            uint8_t vis_abs[28];

            for (size_t bi = 0; bi < dp.keys.size(); ++bi) {
                if (dp.keys[bi] == FlatHashMap128::EMPTY) continue;
                uint32_t val = dp.vals[bi];
                if (val == 0) continue;

                const Key128& key = dp.keys[bi];
                for (int s = 0; s < old_w; ++s) {
                    M[s] = (s < 12) ? (int)((key.lo >> (5 * s)) & 31)
                                    : (int)((key.hi >> (5 * (s - 12))) & 31);
                }

                for (int sm = 0; sm < 2; ++sm) {
                    uint64_t w_mul = (sm == 0) ? A : invA;
                    int p0 = (sm == 0) ? 0 : 1;
                    int p1 = (sm == 0) ? 1 : 2;
                    int p2 = (sm == 0) ? 2 : 3;
                    int p3 = (sm == 0) ? 3 : 0;

                    int a0 = node_of_port[p0], a1 = node_of_port[p1];
                    int a2 = node_of_port[p2], a3 = node_of_port[p3];
                    chord[a0] = a1; chord[a1] = a0;
                    chord[a2] = a3; chord[a3] = a2;

                    for (int i = 0; i < new_w; ++i) new_M[i] = -1;
                    for (int s = 0; s < old_w; ++s) vis_abs[s] = 0;

                    for (int ni = 0; ni < new_w; ++ni) {
                        if (new_M[ni] != -1) continue;
                        int cur = new_start_node[ni];
                        bool take_old = (new_is_surv[ni] != 0);
                        int end_ni = -1;
                        while (true) {
                            if (take_old) {
                                cur = M[cur];
                                if (!absorbed[cur]) {
                                    end_ni = old_to_new[cur];
                                    break;
                                }
                                vis_abs[cur] = 1;
                                take_old = false;
                            } else {
                                cur = chord[cur];
                                if (cur >= old_w) {
                                    end_ni = out_to_new[cur - old_w];
                                    break;
                                }
                                vis_abs[cur] = 1;
                                take_old = true;
                            }
                        }
                        new_M[ni] = end_ni;
                        new_M[end_ni] = ni;
                    }

                    int cycles = 0;
                    for (int s = 0; s < old_w; ++s) {
                        if (absorbed[s] && !vis_abs[s]) {
                            ++cycles;
                            int cur = s;
                            bool take_old = true;
                            while (true) {
                                vis_abs[cur] = 1;
                                if (take_old) {
                                    cur = M[cur];
                                    take_old = false;
                                } else {
                                    cur = chord[cur];
                                    take_old = true;
                                }
                                if (cur == s && take_old) break;
                            }
                        }
                    }
                    (void)total_nodes;

                    uint64_t nval = (uint64_t)val * w_mul % P;
                    for (int c = 0; c < cycles; ++c) nval = nval * d_loop % P;

                    Key128 nkey{0ULL, 0ULL};
                    for (int i = 0; i < new_w; ++i) {
                        if (i < 12) nkey.lo |= ((uint64_t)new_M[i]) << (5 * i);
                        else nkey.hi |= ((uint64_t)new_M[i]) << (5 * (i - 12));
                    }
                    ndp.add(nkey, (uint32_t)nval, P);
                }

                if ((int)ndp.sz > max_states) return -1;
            }

            dp.keys.swap(ndp.keys);
            dp.vals.swap(ndp.vals);
            dp.mask = ndp.mask;
            dp.sz = ndp.sz;
            frontier.swap(new_frontier);
        }

        // Extract final value at key == {0, 0}
        uint32_t raw = 0;
        const Key128 zero_key{0ULL, 0ULL};
        for (size_t bi = 0; bi < dp.keys.size(); ++bi) {
            if (dp.keys[bi] == zero_key) {
                raw = dp.vals[bi];
                break;
            }
        }
        uint64_t bracket = (uint64_t)raw * mod_pow(d_loop, P - 2, P) % P;
        uint32_t negA3 = (P - (uint32_t)((uint64_t)A2 * A % P)) % P;
        uint32_t wfac = (writhe >= 0)
                            ? mod_pow(mod_pow(negA3, P - 2, P), (uint64_t)writhe, P)
                            : mod_pow(negA3, (uint64_t)(-writhe), P);
        uint32_t jones = (uint32_t)(bracket * wfac % P);
        if (jones != 1) return +1; // Proven knotted!
    }
    return 0; // Completed and Jones == 1
}

// ============================================================================
// Layer 4B: Finite Quandle (Non-Abelian Group) Wirtinger Colorings
// ============================================================================

struct Quandle {
    int sz;
    vector<vector<uint8_t>> pos; // a b a^-1
    vector<vector<uint8_t>> neg; // a^-1 b a
    vector<uint8_t> orbit_reps;  // orbit reps of {1..sz-1} under centralizer of 0
};

// Build conjugation quandle from a conjugacy class in S_k (k <= 6)
template <int K>
Quandle make_perm_quandle(array<uint8_t, K> gen_elem, bool even_only) {
    using Perm = array<uint8_t, K>;
    auto mul = [](const Perm& a, const Perm& b) -> Perm {
        Perm r;
        for (int i = 0; i < K; ++i) r[i] = a[b[i]];
        return r;
    };
    auto inv = [](const Perm& a) -> Perm {
        Perm r;
        for (int i = 0; i < K; ++i) r[a[i]] = (uint8_t)i;
        return r;
    };
    auto parity = [](const Perm& a) -> int {
        int p = 0;
        for (int i = 0; i < K; ++i)
            for (int j = i + 1; j < K; ++j)
                if (a[i] > a[j]) p ^= 1;
        return p;
    };

    // Generate all group elements
    vector<Perm> grp;
    Perm id;
    for (int i = 0; i < K; ++i) id[i] = (uint8_t)i;
    Perm cur = id;
    do {
        if (!even_only || parity(cur) == 0) grp.push_back(cur);
    } while (next_permutation(cur.begin(), cur.end()));

    // Conjugacy class of gen_elem
    vector<Perm> cls;
    cls.push_back(gen_elem);
    for (const auto& g : grp) {
        Perm c = mul(mul(g, gen_elem), inv(g));
        if (find(cls.begin(), cls.end(), c) == cls.end()) cls.push_back(c);
    }

    int M = (int)cls.size();
    Quandle Q;
    Q.sz = M;
    Q.pos.assign(M, vector<uint8_t>(M));
    Q.neg.assign(M, vector<uint8_t>(M));

    auto idx_of = [&](const Perm& p) -> uint8_t {
        return (uint8_t)(find(cls.begin(), cls.end(), p) - cls.begin());
    };
    for (int i = 0; i < M; ++i) {
        Perm ii = inv(cls[i]);
        for (int j = 0; j < M; ++j) {
            Q.pos[i][j] = idx_of(mul(mul(cls[i], cls[j]), ii));
            Q.neg[i][j] = idx_of(mul(mul(ii, cls[j]), cls[i]));
        }
    }

    // Orbits of {1..M-1} under centralizer of cls[0] in grp
    vector<Perm> cent;
    for (const auto& g : grp) {
        if (mul(g, cls[0]) == mul(cls[0], g)) cent.push_back(g);
    }
    vector<uint8_t> seen(M, 0);
    seen[0] = 1;
    for (int i = 1; i < M; ++i) {
        if (seen[i]) continue;
        Q.orbit_reps.push_back((uint8_t)i);
        for (const auto& g : cent) {
            Perm c = mul(mul(g, cls[i]), inv(g));
            seen[idx_of(c)] = 1;
        }
    }
    return Q;
}

// Build conjugation quandle in PSL(2, p)
Quandle make_psl2_quandle(int p, array<int, 4> gen_mat) {
    using Mat = array<int, 4>; // a, b, c, d mod p, canonicalized
    auto canon = [&](Mat m) -> Mat {
        for (int i = 0; i < 4; ++i) m[i] = (m[i] % p + p) % p;
        for (int i = 0; i < 4; ++i) {
            if (m[i] != 0) {
                if (m[i] > p - m[i]) {
                    for (int j = 0; j < 4; ++j) m[j] = (p - m[j]) % p;
                }
                break;
            }
        }
        return m;
    };
    auto mul = [&](const Mat& x, const Mat& y) -> Mat {
        return canon({x[0] * y[0] + x[1] * y[2], x[0] * y[1] + x[1] * y[3],
                      x[2] * y[0] + x[3] * y[2], x[2] * y[1] + x[3] * y[3]});
    };
    auto inv = [&](const Mat& x) -> Mat {
        return canon({x[3], -x[1], -x[2], x[0]});
    };

    vector<Mat> grp;
    for (int a = 0; a < p; ++a) {
        for (int b = 0; b < p; ++b) {
            for (int c = 0; c < p; ++c) {
                for (int d = 0; d < p; ++d) {
                    if ((a * d - b * c) % p == 1 || (a * d - b * c) % p == 1 - p) {
                        Mat m = canon({a, b, c, d});
                        if (m == Mat{a, b, c, d}) grp.push_back(m);
                    }
                }
            }
        }
    }
    sort(grp.begin(), grp.end());
    grp.erase(unique(grp.begin(), grp.end()), grp.end());

    Mat g0 = canon(gen_mat);
    vector<Mat> cls;
    cls.push_back(g0);
    for (const auto& g : grp) {
        Mat c = mul(mul(g, g0), inv(g));
        if (find(cls.begin(), cls.end(), c) == cls.end()) cls.push_back(c);
    }

    int M = (int)cls.size();
    Quandle Q;
    Q.sz = M;
    Q.pos.assign(M, vector<uint8_t>(M));
    Q.neg.assign(M, vector<uint8_t>(M));

    auto idx_of = [&](const Mat& m) -> uint8_t {
        return (uint8_t)(find(cls.begin(), cls.end(), m) - cls.begin());
    };
    for (int i = 0; i < M; ++i) {
        Mat ii = inv(cls[i]);
        for (int j = 0; j < M; ++j) {
            Q.pos[i][j] = idx_of(mul(mul(cls[i], cls[j]), ii));
            Q.neg[i][j] = idx_of(mul(mul(ii, cls[j]), cls[i]));
        }
    }

    vector<Mat> cent;
    for (const auto& g : grp) {
        if (mul(g, cls[0]) == mul(cls[0], g)) cent.push_back(g);
    }
    vector<uint8_t> seen(M, 0);
    seen[0] = 1;
    for (int i = 1; i < M; ++i) {
        if (seen[i]) continue;
        Q.orbit_reps.push_back((uint8_t)i);
        for (const auto& g : cent) {
            Mat c = mul(mul(g, cls[i]), inv(g));
            seen[idx_of(c)] = 1;
        }
    }
    return Q;
}

const vector<Quandle>& get_quandles() {
    static vector<Quandle> qs;
    if (!qs.empty()) return qs;
    // Smallest & strongest conjugacy classes first
    qs.push_back(make_perm_quandle<4>({1, 0, 2, 3}, false));       // S4 transpositions (6)
    qs.push_back(make_perm_quandle<4>({1, 2, 0, 3}, true));        // A4 3-cycles (8)
    qs.push_back(make_perm_quandle<5>({1, 0, 2, 3, 4}, false));    // S5 transpositions (10)
    qs.push_back(make_perm_quandle<5>({1, 2, 3, 4, 0}, true));     // A5 5-cycles (12)
    qs.push_back(make_perm_quandle<5>({1, 0, 3, 2, 4}, true));     // A5 (2,2)-involutions (15)
    qs.push_back(make_perm_quandle<5>({1, 2, 0, 3, 4}, true));     // A5 3-cycles (20)
    qs.push_back(make_perm_quandle<6>({1, 0, 2, 3, 4, 5}, false)); // S6 transpositions (15)
    qs.push_back(make_psl2_quandle(7, {0, 6, 1, 0}));              // PSL(2,7) involutions (21)
    qs.push_back(make_psl2_quandle(7, {1, 1, 0, 1}));              // PSL(2,7) order-7 (24)
    qs.push_back(make_perm_quandle<5>({1, 2, 3, 0, 4}, false));    // S5 4-cycles (30)
    qs.push_back(make_psl2_quandle(7, {0, 6, 1, 1}));              // PSL(2,7) order-3 (56)
    qs.push_back(make_psl2_quandle(11, {0, 10, 1, 0}));            // PSL(2,11) involutions (55)
    qs.push_back(make_psl2_quandle(11, {1, 1, 0, 1}));             // PSL(2,11) order-11 (60)
    return qs;
}

bool search_quandle_coloring(const vector<WirtingerCross>& wc,
                             const Quandle& Q,
                             int node_budget) {
    int n = (int)wc.size();
    vector<vector<int>> inc(n);
    vector<int> over_freq(n, 0);
    for (int i = 0; i < n; ++i) {
        inc[wc[i].over_arc].push_back(i);
        inc[wc[i].in_arc].push_back(i);
        inc[wc[i].out_arc].push_back(i);
        over_freq[wc[i].over_arc]++;
    }
    for (int i = 0; i < n; ++i) {
        sort(inc[i].begin(), inc[i].end());
        inc[i].erase(unique(inc[i].begin(), inc[i].end()), inc[i].end());
    }

    // Greedy Wirtinger seed ordering: pick arcs that trigger maximum propagation
    vector<int> seeds;
    vector<uint8_t> det_sim(n, 0);
    int det_cnt = 0;

    auto sim_propagate = [&](int start_arc, vector<uint8_t>& state) -> int {
        int added = 0;
        vector<int> q;
        if (!state[start_arc]) {
            state[start_arc] = 1;
            q.push_back(start_arc);
            ++added;
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int u = q[qi];
            for (int ci : inc[u]) {
                const auto& c = wc[ci];
                if (state[c.over_arc]) {
                    if (state[c.in_arc] && !state[c.out_arc]) {
                        state[c.out_arc] = 1;
                        q.push_back(c.out_arc);
                        ++added;
                    } else if (state[c.out_arc] && !state[c.in_arc]) {
                        state[c.in_arc] = 1;
                        q.push_back(c.in_arc);
                        ++added;
                    }
                }
            }
        }
        return added;
    };

    // First seed: highest over_freq
    int first_arc = (int)(max_element(over_freq.begin(), over_freq.end()) - over_freq.begin());
    seeds.push_back(first_arc);
    det_cnt += sim_propagate(first_arc, det_sim);

    while (det_cnt < n) {
        int best_a = -1, best_gain = -1;
        for (int a = 0; a < n; ++a) {
            if (det_sim[a]) continue;
            auto tmp = det_sim;
            int g = sim_propagate(a, tmp);
            if (g > best_gain || (g == best_gain && over_freq[a] > over_freq[best_a])) {
                best_gain = g;
                best_a = a;
            }
        }
        seeds.push_back(best_a);
        det_cnt += sim_propagate(best_a, det_sim);
    }

    // Backtracking with instant Wirtinger propagation
    vector<int8_t> val(n, -1);
    vector<int> trail;
    trail.reserve(n);
    vector<int> prop_q;
    prop_q.reserve(n);

    int nodes_used = 0;

    auto assign_and_propagate = [&](int arc, uint8_t color, size_t& saved_trail) -> bool {
        saved_trail = trail.size();
        if (val[arc] != -1) return val[arc] == (int8_t)color;
        val[arc] = (int8_t)color;
        trail.push_back(arc);
        prop_q.clear();
        prop_q.push_back(arc);

        for (size_t qi = 0; qi < prop_q.size(); ++qi) {
            int u = prop_q[qi];
            for (int ci : inc[u]) {
                const auto& c = wc[ci];
                int8_t va = val[c.over_arc];
                int8_t vb = val[c.in_arc];
                int8_t vc = val[c.out_arc];
                if (va == -1) continue;
                if (vb != -1) {
                    uint8_t exp_c = (c.sign == +1) ? Q.pos[va][vb] : Q.neg[va][vb];
                    if (vc == -1) {
                        val[c.out_arc] = (int8_t)exp_c;
                        trail.push_back(c.out_arc);
                        prop_q.push_back(c.out_arc);
                    } else if ((uint8_t)vc != exp_c) {
                        return false;
                    }
                } else if (vc != -1) {
                    uint8_t exp_b = (c.sign == +1) ? Q.neg[va][vc] : Q.pos[va][vc];
                    val[c.in_arc] = (int8_t)exp_b;
                    trail.push_back(c.in_arc);
                    prop_q.push_back(c.in_arc);
                }
            }
        }
        return true;
    };

    auto rollback = [&](size_t saved_trail) {
        while (trail.size() > saved_trail) {
            val[trail.back()] = -1;
            trail.pop_back();
        }
    };

    auto dfs = [&](auto& self, size_t sidx, bool has_nonzero) -> bool {
        if (++nodes_used > node_budget) return false;
        while (sidx < seeds.size() && val[seeds[sidx]] != -1) {
            if (val[seeds[sidx]] != 0) has_nonzero = true;
            ++sidx;
        }
        if (sidx == seeds.size()) {
            // Check all arcs assigned & non-constant & all relations valid
            if (!has_nonzero) {
                for (int i = 0; i < n; ++i) {
                    if (val[i] != 0) { has_nonzero = true; break; }
                }
            }
            if (!has_nonzero) return false;
            for (const auto& c : wc) {
                uint8_t exp_c = (c.sign == +1) ? Q.pos[val[c.over_arc]][val[c.in_arc]]
                                               : Q.neg[val[c.over_arc]][val[c.in_arc]];
                if ((uint8_t)val[c.out_arc] != exp_c) return false;
            }
            return true;
        }

        int arc = seeds[sidx];
        size_t saved = 0;
        if (!has_nonzero) {
            // Try orbit reps (breaks symmetry on first non-zero color!) first
            for (uint8_t col : Q.orbit_reps) {
                if (assign_and_propagate(arc, col, saved)) {
                    if (self(self, sidx + 1, true)) return true;
                }
                rollback(saved);
                if (nodes_used > node_budget) return false;
            }
            // Or assign 0 and defer non-zero to a later seed
            if (assign_and_propagate(arc, 0, saved)) {
                if (self(self, sidx + 1, false)) return true;
            }
            rollback(saved);
        } else {
            for (int col = 0; col < Q.sz; ++col) {
                if (assign_and_propagate(arc, (uint8_t)col, saved)) {
                    if (self(self, sidx + 1, true)) return true;
                }
                rollback(saved);
                if (nodes_used > node_budget) return false;
            }
        }
        return false;
    };

    // Fix seeds[0] = 0 by conjugation symmetry
    size_t saved0 = 0;
    if (!assign_and_propagate(seeds[0], 0, saved0)) return false;
    return dfs(dfs, 1, false);
}

bool quandle_coloring_is_nontrivial(const Diagram& D, int budget_per_q = 40000) {
    if (D.size() <= 2) return false;
    auto wc = build_wirtinger(D);
    const auto& qs = get_quandles();
    for (const auto& Q : qs) {
        if (search_quandle_coloring(wc, Q, budget_per_q)) return true;
    }
    return false;
}

// ============================================================================
// Orchestrator: Solve a Diagram (returns true if KNOTTED, false if UNKNOT)
// ============================================================================

struct SearchResult {
    bool unknotted = false;
    bool split = false;
    vector<Diagram> split_comps;
    Diagram best;
};

SearchResult run_unknot_search(const Diagram& start_D,
                               int restarts,
                               int steps_per_restart,
                               uint32_t seed) {
    mt19937 rng(seed);
    SearchResult res;
    res.best = start_D;

    for (int r = 0; r < restarts; ++r) {
        Diagram cur = res.best;
        int stagnation = 0;
        for (int st = 0; st < steps_per_restart; ++st) {
            int n = cur.size();
            if (n == 0) {
                res.unknotted = true;
                return res;
            }

            vector<array<int, 4>> face_of;
            vector<vector<Port>> face_darts;
            cur.compute_faces(face_of, face_darts);

            auto r3s = find_all_R3_moves(cur, face_of, face_darts);
            bool moved = false;
            int roll = (int)(rng() % 100);

            if (!r3s.empty() && roll < 45) {
                const auto& m = r3s[rng() % r3s.size()];
                apply_reroute(cur, {m.u, m.v}, {m.u_in, m.v_in}, {m.u_out, m.v_out},
                              true, {m.g0, m.g1});
                moved = true;
            } else if (roll < 80) {
                int delta = (cur.size() <= res.best.size() + 2 && (rng() % 3 == 0)) ? 1 : 0;
                moved = try_random_pass_reroute(cur, delta, rng);
            }

            // If stuck or rolled inv_R2, perform inv_R2 + immediate perturbation
            if (!moved && cur.size() <= res.best.size() + 4) {
                vector<int> good_faces;
                for (int f = 0; f < (int)face_darts.size(); ++f) {
                    if (face_darts[f].size() >= 3) good_faces.push_back(f);
                }
                if (!good_faces.empty()) {
                    int f = good_faces[rng() % good_faces.size()];
                    const auto& fd = face_darts[f];
                    int sz = (int)fd.size();
                    int i1 = (int)(rng() % sz);
                    int i2 = (i1 + 1 + (int)(rng() % (sz - 1))) % sz;
                    if (apply_inv_R2(cur, fd[i1], fd[i2])) {
                        moved = true;
                        // Immediately apply 1-2 R3 or pass reroutes before R2 can undo it!
                        for (int k = 0; k < 2; ++k) {
                            vector<array<int, 4>> fo2;
                            vector<vector<Port>> fd2;
                            cur.compute_faces(fo2, fd2);
                            auto r3_2 = find_all_R3_moves(cur, fo2, fd2);
                            if (!r3_2.empty()) {
                                const auto& m = r3_2[rng() % r3_2.size()];
                                apply_reroute(cur, {m.u, m.v}, {m.u_in, m.v_in},
                                              {m.u_out, m.v_out}, true, {m.g0, m.g1});
                            } else {
                                try_random_pass_reroute(cur, 0, rng);
                            }
                        }
                    }
                }
            }

            if (!moved) continue;

            // Only run full deterministic simplification when crossing count is small
            // or after an R3 / reroute move
            auto comps = simplify_deterministic(cur);
            if (comps.empty()) {
                res.unknotted = true;
                return res;
            }
            if (comps.size() > 1) {
                res.split = true;
                res.split_comps = move(comps);
                return res;
            }
            cur = move(comps[0]);
            if (cur.size() < res.best.size()) {
                res.best = cur;
                stagnation = 0;
            } else {
                ++stagnation;
                if (cur.size() > res.best.size() + 6 || stagnation > 40) {
                    cur = res.best;
                    stagnation = 0;
                }
            }
        }
    }
    return res;
}

bool is_knotted(Diagram D, int depth = 0) {
    auto comps = simplify_deterministic(move(D));
    if (comps.empty()) return false;

    // Process smallest prime components first
    sort(comps.begin(), comps.end(), [](const Diagram& a, const Diagram& b) {
        return a.size() < b.size();
    });

    // Layer 2: Fast polynomial-time knottedness proofs on ALL components first
    for (const auto& C : comps) {
        if (is_alternating(C)) return true;
        if (alexander_is_nontrivial(C)) return true;
    }

    // Layer 3 & 4: Hard unknots vs Delta_K(t) == 1 knots
    for (auto& C : comps) {
        int jres = -1;
        // For moderate-sized components, Jones DP is sub-millisecond and
        // immediately proves knottedness for virtually all Delta=1 knots.
        if (C.size() <= 35) {
            jres = jones_check(C, 80000);
            if (jres == +1) return true;
        }

        // Phase 1: Quick PD Unknot Search (shrinks big diagrams or unknots hard unknots)
        auto sr1 = run_unknot_search(C, 8, 120, 12345u + (uint32_t)depth * 97u);
        if (sr1.unknotted) continue;
        if (sr1.split) {
            for (auto& sc : sr1.split_comps) {
                if (is_knotted(move(sc), depth + 1)) return true;
            }
            continue;
        }
        bool shrank = (sr1.best.size() < C.size());
        if (shrank) {
            C = move(sr1.best);
            if (is_alternating(C)) return true;
            if (alexander_is_nontrivial(C)) return true;
        }

        // Phase 2: Kauffman Bracket / Jones Polynomial DP (if not already completed)
        if (jres == -1 || shrank) {
            jres = jones_check(C, 150000);
            if (jres == +1) return true;
        }

        // Phase 3: Finite Quandle / Group Wirtinger Colorings
        // (Always run if Jones didn't complete; if Jones == 1, run after deeper unknot search)
        if (jres == -1) {
            if (quandle_coloring_is_nontrivial(C, 50000)) return true;
        }

        // Phase 4: Deeper PD Unknot Search
        auto sr2 = run_unknot_search(C, 30, 350, 99991u + (uint32_t)depth * 131u);
        if (sr2.unknotted) continue;
        if (sr2.split) {
            for (auto& sc : sr2.split_comps) {
                if (is_knotted(move(sc), depth + 1)) return true;
            }
            continue;
        }
        if (sr2.best.size() < C.size()) {
            C = move(sr2.best);
            if (is_alternating(C)) return true;
            if (alexander_is_nontrivial(C)) return true;
            jres = jones_check(C, 150000);
            if (jres == +1) return true;
        }

        // Final quandle coloring check (larger budget if Jones aborted, normal otherwise)
        if (quandle_coloring_is_nontrivial(C, (jres == -1) ? 150000 : 40000)) return true;
    }

    return false;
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
        Diagram D = parse_grid(R, C, grid);
        bool knotted = is_knotted(move(D));
        cout << "Case " << (++tc) << ": " << (knotted ? "knotted" : "straightened") << '\n';
    }
    return 0;
}
