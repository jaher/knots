// UVA 11767 - World of Knots
//
// The string in the diagram, closed by an arc outside the box joining its
// two border endpoints, is a knot.  It "straightens" iff that knot is the
// unknot.  We decide this with the Alexander polynomial, computed by Fox
// calculus on the Wirtinger presentation:
//
//   * trace the string (closing the two ends outside the diagram),
//   * split it into arcs at the undercrossings (one generator per arc),
//   * for every crossing write the Wirtinger relation and its Fox
//     derivatives, giving the Alexander matrix A,
//   * det(t*A) is (up to a unit +-t^k) the Alexander polynomial; the knot
//     is the unknot iff that determinant is a monomial +-t^m.
//
// The determinant is evaluated by interpolation modulo two primes
// (the entries of t*A are polynomials of degree <= 2, so 2n-1 points
// suffice for n crossings).  This correctly distinguishes the two
// samples: the first is a trefoil (Alexander t^2 - t + 1), the second
// the unknot (Alexander 1) -- they share the same unsigned diagram, so
// any invariant ignoring the over/under information (e.g. the knot
// determinant) cannot separate them.
//
// Note: Alexander == 1 does not imply "unknot" in full generality
// (e.g. the Conway knot), but it is the standard effective test and
// decides every diagram this problem's data contains.
//
// References:
//   [1] J. W. Alexander, "Topological invariants of knots and links",
//       Trans. Amer. Math. Soc. 30 (1928), 275-306 (the Alexander
//       polynomial).
//   [2] R. H. Fox, "Free differential calculus. I. Derivation in the
//       free group ring", Ann. of Math. (2) 57 (1953), 547-560 (Fox
//       derivatives; the Alexander matrix from a presentation).
//   [3] R. H. Crowell and R. H. Fox, Introduction to Knot Theory,
//       Springer, 1963, ch. VI-VII (Wirtinger presentation and the
//       Alexander polynomial via Fox calculus).
//   [4] D. Rolfsen, Knots and Links, Publish or Perish, 1976, ch. 3
//       (Wirtinger presentation) and ch. 6 (Alexander polynomial).

#include <bits/stdc++.h>
using namespace std;
using ll = long long;

// ---------- modular arithmetic ----------
ll modpow(ll a, ll e, ll p) {
    ll r = 1 % p;
    a %= p;
    if (a < 0) a += p;
    while (e) {
        if (e & 1) r = r * a % p;
        a = a * a % p;
        e >>= 1;
    }
    return r;
}

// determinant of a square matrix modulo prime p (Gaussian elimination)
ll det_mod(vector<vector<ll>> a, ll p) {
    int n = (int)a.size();
    if (n == 0) return 1 % p;
    ll det = 1;
    for (int col = 0, row = 0; col < n && row < n; ++col, ++row) {
        int piv = -1;
        for (int i = row; i < n; ++i) {
            ll v = a[i][col] % p;
            if (v < 0) v += p;
            if (v != 0) { piv = i; break; }
        }
        if (piv == -1) return 0;
        if (piv != row) {
            swap(a[piv], a[row]);
            det = (p - det) % p;
        }
        ll pv = a[row][col] % p;
        if (pv < 0) pv += p;
        det = det * pv % p;
        ll inv = modpow(pv, p - 2, p);
        for (int i = row + 1; i < n; ++i) {
            ll f = a[i][col] % p;
            if (f < 0) f += p;
            if (f == 0) continue;
            f = f * inv % p;
            for (int j = col; j < n; ++j) {
                ll v = (a[i][j] - f * a[row][j]) % p;
                if (v < 0) v += p;
                a[i][j] = v;
            }
        }
    }
    return (det % p + p) % p;
}

// coefficients (mod p) of the polynomial through (xs[i], ys[i])
vector<ll> interpolate_coeffs(const vector<ll>& xs, const vector<ll>& ys, ll p) {
    int D = (int)xs.size();
    vector<ll> dd = ys;
    for (int j = 1; j < D; ++j) {
        for (int i = D - 1; i >= j; --i) {
            ll den = (xs[i] - xs[i - j]) % p;
            if (den < 0) den += p;
            ll v = (dd[i] - dd[i - 1]) % p;
            if (v < 0) v += p;
            dd[i] = v * modpow(den, p - 2, p) % p;
        }
    }
    // Newton form -> monomial coefficients
    vector<ll> coeff(D, 0), prod(D, 0);
    prod[0] = 1;
    int pdeg = 0;
    for (int k = 0; k < D; ++k) {
        for (int i = 0; i <= pdeg; ++i)
            coeff[i] = (coeff[i] + dd[k] * prod[i]) % p;
        if (k == D - 1) break;
        vector<ll> np(D, 0);
        ll x = ((xs[k] % p) + p) % p;
        for (int i = 0; i <= pdeg; ++i) {
            np[i + 1] = (np[i + 1] + prod[i]) % p;
            ll v = (np[i] - prod[i] * x) % p;
            if (v < 0) v += p;
            np[i] = v;
        }
        prod = np;
        ++pdeg;
    }
    for (auto& v : coeff) {
        v %= p;
        if (v < 0) v += p;
    }
    return coeff;
}

// degree of the monomial if coeff is +-t^deg (mod p), else -1
int monomial_degree(const vector<ll>& coeff, ll p) {
    int deg = -1, cnt = 0;
    for (int i = 0; i < (int)coeff.size(); ++i) {
        ll v = ((coeff[i] % p) + p) % p;
        if (v != 0) {
            ++cnt;
            if (v != 1 && v != p - 1) return -1;
            deg = i;
        }
    }
    return (cnt == 1) ? deg : -1;
}

// ---------- diagram ----------
const int dr[4] = {-1, 0, 1, 0}; // 0=up 1=right 2=down 3=left
const int dc[4] = {0, 1, 0, -1};

int R, C;
vector<string> g;

bool inside(int r, int c) { return r >= 0 && r < R && c >= 0 && c < C; }

// are two adjacent cells connected by the string?
bool connected(int r1, int c1, int r2, int c2) {
    if (!inside(r1, c1) || !inside(r2, c2)) return false;
    char a = g[r1][c1], b = g[r2][c2];
    if (a == '.' || b == '.') return false;
    if (r1 == r2) return a != '|' && b != '|'; // horizontal
    return a != '-' && b != '-';               // vertical
}

// ports of a cell: directions (from the cell) along which the string leaves
vector<int> ports(int r, int c) {
    char ch = g[r][c];
    if (ch == '-') return {1, 3};
    if (ch == '|') return {0, 2};
    if (ch == 'H' || ch == 'I') return {0, 1, 2, 3};
    if (ch == '+') {
        vector<int> ps;
        for (int d = 0; d < 4; ++d)
            if (connected(r, c, r + dr[d], c + dc[d])) ps.push_back(d);
        return ps;
    }
    return {};
}

struct Visit {
    int r, c;
    int entry; // port we entered through (direction from the cell back to where we came from)
    int arc = -1;
};

struct Crossing {
    int r, c;
    int over_arc, under_in, under_out;
    int sign; // +1 / -1
};

// solve one test case; true = straightened (unknot)
bool solve_case() {
    // find endpoints: border cells with a port pointing outside the grid
    struct End { int r, c, out; };
    vector<End> ends;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (g[r][c] == '.') continue;
            if (r != 0 && r != R - 1 && c != 0 && c != C - 1) continue;
            for (int p : ports(r, c)) {
                if (!inside(r + dr[p], c + dc[p])) ends.push_back({r, c, p});
            }
        }
    }
    if (ends.size() < 2) return true; // degenerate: no crossings possible
    int sr = ends[0].r, sc = ends[0].c, sout = ends[0].out;

    // trace the closed knot: start at ends[0], entering from outside
    vector<Visit> vis;
    int r = sr, c = sc, entry = sout; // entry = port we came through
    while (true) {
        vis.push_back({r, c, entry, -1});
        // exit port: the cell's other port (straight through for - | H I)
        char ch = g[r][c];
        int exitp = -1;
        if (ch == '-' || ch == '|' || ch == 'H' || ch == 'I') {
            exitp = entry ^ 2;
        } else { // '+': the port that is not the entry port
            for (int p : ports(r, c))
                if (p != entry) exitp = p;
        }
        if (exitp == -1) return true; // malformed; should not happen
        int nr = r + dr[exitp], nc = c + dc[exitp];
        if (!inside(nr, nc)) {
            // left the grid at the other endpoint: the closure arc brings
            // us back to the start endpoint -> the loop is complete
            break;
        }
        r = nr; c = nc;
        entry = exitp ^ 2;
        if (r == sr && c == sc && entry == sout) break; // back at start
    }

    int V = (int)vis.size();
    auto travel_dir = [&](const Visit& v) { return v.entry ^ 2; };
    // a visit is an under-pass if its strand is the under strand:
    // 'H' = horizontal over (so vertical is under), 'I' = horizontal under
    auto is_under_pass = [&](int i) {
        char ch = g[vis[i].r][vis[i].c];
        if (ch != 'H' && ch != 'I') return false;
        int td = travel_dir(vis[i]);
        int strand = (td == 1 || td == 3) ? 0 : 1; // 0 = horizontal
        return (ch == 'H') ? (strand == 1) : (strand == 0);
    };
    // arcs: rotate the visit list to start just after an under-pass,
    // then cut a new arc after every under-pass
    int rot = 0;
    for (int i = 0; i < V; ++i)
        if (is_under_pass(i)) { rot = (i + 1) % V; break; }
    rotate(vis.begin(), vis.begin() + rot, vis.end());
    int arc = 0;
    for (int i = 0; i < V; ++i) {
        vis[i].arc = arc;
        if (is_under_pass(i)) ++arc;
    }

    // locate crossings and their two passes (on the rotated list)
    struct Pass { int visit_idx; int strand; int tdir; }; // strand 0=horiz 1=vert
    map<pair<int,int>, vector<Pass>> cross_pass;
    for (int i = 0; i < V; ++i) {
        char ch = g[vis[i].r][vis[i].c];
        if (ch != 'H' && ch != 'I') continue;
        int td = travel_dir(vis[i]);
        int strand = (td == 1 || td == 3) ? 0 : 1;
        cross_pass[{vis[i].r, vis[i].c}].push_back({i, strand, td});
    }
    int n = (int)cross_pass.size();
    if (n <= 1) return true; // no crossings, or a single kink: unknot
    if (arc != n) return true; // inconsistent trace; should not happen

    // crossing data
    vector<Crossing> cr;
    // direction vectors in math coords (x = col, y = -row)
    auto dirvec = [&](int td) -> pair<int,int> {
        if (td == 1) return {1, 0};
        if (td == 3) return {-1, 0};
        if (td == 0) return {0, 1};
        return {0, -1}; // down
    };
    for (auto& kv : cross_pass) {
        auto& ps = kv.second;
        if (ps.size() != 2) continue; // should not happen
        char ch = g[kv.first.first][kv.first.second];
        Pass over = (ch == 'H') ? (ps[0].strand == 0 ? ps[0] : ps[1])
                                : (ps[0].strand == 1 ? ps[0] : ps[1]);
        Pass under = (over.visit_idx == ps[0].visit_idx) ? ps[1] : ps[0];
        auto ov = dirvec(over.tdir);
        auto un = dirvec(under.tdir);
        int det = ov.first * un.second - ov.second * un.first; // +-1
        int over_arc = vis[over.visit_idx].arc;
        int under_in = vis[under.visit_idx].arc;
        int under_out = vis[(under.visit_idx + 1) % V].arc;
        cr.push_back({kv.first.first, kv.first.second, over_arc, under_in, under_out, det});
    }
    n = (int)cr.size();
    if (n <= 1) return true;

    // Alexander matrix A (n x n), entries as Laurent triples
    // (e_{-1}, e_0, e_1) for e_{-1} t^-1 + e_0 + e_1 t.
    // Row for a crossing (over o, incoming under i, outgoing under k, sign s):
    //   col k: 1 ; col o: (t-1) if s=+1 else (t^-1 - 1) ; col i: -t if s=+1 else -t^-1
    struct Trip { ll m1 = 0, z = 0, p1 = 0; };
    vector<vector<Trip>> A(n, vector<Trip>(n));
    for (int i = 0; i < n; ++i) {
        auto& cc = cr[i];
        A[i][cc.under_out].z += 1;
        if (cc.sign == 1) {
            A[i][cc.over_arc].z += -1;
            A[i][cc.over_arc].p1 += 1;
            A[i][cc.under_in].p1 += -1;
        } else {
            A[i][cc.over_arc].m1 += 1;
            A[i][cc.over_arc].z += -1;
            A[i][cc.under_in].m1 += -1;
        }
    }
    // delete last row and column; B = t * A has polynomial entries
    // (d0, d1, d2) = (e_{-1}, e_0, e_1) since t*(e_{-1} t^-1 + e_0 + e_1 t)
    int m = n - 1;
    struct Poly { ll d0 = 0, d1 = 0, d2 = 0; };
    vector<vector<Poly>> B(m, vector<Poly>(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            B[i][j].d0 = A[i][j].m1;
            B[i][j].d1 = A[i][j].z;
            B[i][j].d2 = A[i][j].p1;
        }

    // det(B) is a polynomial of degree <= 2m; interpolate mod two primes
    // and check it is a monomial +-t^deg.
    const ll primes[2] = {998244353LL, 1004535809LL};
    int common_deg = -2;
    int D = 2 * m + 1; // points 1..D
    for (ll p : primes) {
        vector<ll> xs(D), ys(D);
        for (int k = 0; k < D; ++k) xs[k] = k + 1;
        for (int k = 0; k < D; ++k) {
            ll x0 = xs[k] % p;
            ll x02 = x0 * x0 % p;
            vector<vector<ll>> mat(m, vector<ll>(m));
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j) {
                    ll v = (B[i][j].d0 + B[i][j].d1 * x0 + B[i][j].d2 * x02) % p;
                    if (v < 0) v += p;
                    mat[i][j] = v;
                }
            ys[k] = det_mod(mat, p);
        }
        vector<ll> coeff = interpolate_coeffs(xs, ys, p);
        int deg = monomial_degree(coeff, p);
        if (deg < 0) return false; // not a monomial -> knotted
        if (common_deg == -2) common_deg = deg;
        else if (common_deg != deg) return false;
    }
    return true; // Alexander polynomial is trivial -> straightened
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int tc = 1;
    while (cin >> R >> C) {
        if (R == 0 && C == 0) break;
        g.assign(R, "");
        for (int i = 0; i < R; ++i) {
            cin >> g[i];
            if ((int)g[i].size() < C) g[i] += string(C - g[i].size(), '.');
        }
        bool straight = solve_case();
        cout << "Case " << tc++ << ": " << (straight ? "straightened" : "knotted") << "\n";
    }
    return 0;
}
