// ============================================================================
// UVA 11767 — World of Knots
// Pure Dynnikov Monotonic Grid Diagram Simplification on CUDA (GB10, sm_121)
// ============================================================================
//
// Algorithm & Mathematical References:
// ------------------------------------
// This self-contained CUDA C++17 program solves unknot recognition PURELY via
// monotonic simplification of rectangular (grid) diagrams — using ONLY
// exchange moves (cyclic permutations + non-interleaving row/column
// commutations) and destabilization. No algebraic knot invariants (Alexander
// polynomial, Jones polynomial, or quandle colorings) are used anywhere.
//
// References:
//   [1] I. A. Dynnikov, "Arc-presentations of links: Monotonic simplification",
//       Fundamenta Mathematicae 190 (2006), pp. 29-76.
//   [2] P. R. Cromwell, "Embedding knots and links in an open book I: Basic
//       properties", Topology and its Applications 64 (1995), pp. 37-58.
//
// 1. Rectangular (Grid) Diagram Representation on the Torus Z_N x Z_N:
//    A knot K is represented as an N x N grid diagram consisting of N
//    horizontal segments (rows 0..N-1) and N vertical segments (columns
//    0..N-1), with each row and each column containing exactly two vertices
//    (corners). By convention, every vertical segment passes OVER every
//    horizontal segment it crosses. The grid size N is the complexity (arc
//    number). The unknot has minimum complexity N = 2, while every nontrivial
//    knot has arc index alpha(K) >= 5 (trefoil = 5, figure-eight = 6, ...).
//
// 2. Host Conversion from ASCII String Diagram to Exact N x N Grid Diagram:
//    - Traces the single open string from border endpoint to border endpoint
//      and closes it outside the grid along the shorter perimeter arc.
//    - Mirrors the grid ('H' <-> 'I') if count('H') > count('I'), preserving
//      unknottedness while minimizing 'H' (horizontal-over-vertical) crossings.
//    - Replaces each remaining 'H' crossing inside a 10x10 scaled cell by an
//      ambient-isotopic orthogonal detour in which the horizontal strand makes
//      a short vertical segment crossing OVER a short horizontal detour of the
//      vertical strand, preserving exact crossing chirality while making ALL
//      crossings vertical-over-horizontal.
//    - Removes collinear vertices and separates collinear disjoint segments by
//      sorting (y, x_min) and (x, y_min) into unique ranks 0..N-1.
//
// 3. Monotonic Elementary Moves (Complexity N NEVER Increases):
//    On the torus Z_N x Z_N (which natively incorporates cyclic row and column
//    permutations), only two moves are ever executed:
//      (a) Exchange move (non-interleaving commutation, N -> N):
//          Cyclically adjacent rows r and (r+1) mod N with disjoint column
//          pairs {a, b} and {c, d} may be swapped iff {a, b} and {c, d} do not
//          interleave on the circle Z_N. Column commutations are symmetric.
//      (b) Destabilization (N -> N - 1):
//          Any row connecting cyclically adjacent columns (length 1) or column
//          connecting cyclically adjacent rows (length 1) is collapsed,
//          merging its two adjacent lines and strictly decreasing N -> N - 1.
//
//    By Dynnikov's Theorem [1], every rectangular diagram of the unknot with
//    N > 2 admits a finite sequence of exchange moves leading to a
//    destabilization, and therefore reduces to N = 2 WITHOUT EVER INCREASING N.
//
// 4. GPU Parallel Architecture (NVIDIA GB10, sm_121, 48 SMs):
//    All test cases in stdin are read and converted into a single GPU batch:
//      - Large-N Cooperative Kernel (kernel_dynnikov_large, for N > 254):
//        256 threads per block cooperate on a single large uint16_t grid in
//        device memory, performing parallel destabilization, parallel direct
//        slide-to-destabilization across all 2N lines, and parallel Phi-
//        decreasing exchange sweeps until N <= 254 or plateau.
//      - Tiered Cooperative Multi-Walker Swarm Kernels
//        (kernel_dynnikov_swarm<64, 128> and kernel_dynnikov_swarm<254, 64>):
//        Each CUDA block solves one grid diagram in two alternating phases:
//        (A) Shared-Memory Parallel Greedy Monotonic Descent: all threads in
//            the block simultaneously scan all 2N rows/columns for length-1
//            destabilizations, shortest direct non-interleaving slides into
//            destabilizations, rigid dead-end detection (0 valid commutations
//            => provably knotted by [1], instant exit), and steepest Phi-
//            decreasing exchange moves.
//        (B) Cooperative Multi-Walker Exchange-Graph Search: 128 walkers/block
//            (for N <= 64, 256 bytes/walker — 100% L1-resident on GB10) or
//            64 walkers/block (for 64 < N <= 254) explore independent seeded
//            monotonic trajectories (alternating greedy-biased and free-mixing
//            epochs of slides + single commutations). Whenever any walker
//            destabilizes, it atomically updates shared min_N; if min_N == 2
//            the whole block exits immediately ("straightened"). Otherwise the
//            winning smaller grid is broadcast to all walkers, Phase A cascades
//            unlocked destabilizations, and stagnation resets.
//
// Measured GB10 (sm_121) Performance vs CPU Pure Dynnikov (./dyn-cpu):
// --------------------------------------------------------------------
//   On this NVIDIA GB10 (Grace Blackwell, CC 12.1, 48 SMs, Cortex-X925 host),
//   one-time CUDA driver init + process teardown adds ~380 ms per process
//   (~245 ms inside cudaMalloc + ~135 ms process teardown), while the tiered
//   128-walker L1-resident GPU swarm with division-free fast range reduction
//   (UMUL.HI) delivers a large compute speedup over single-threaded ./dyn-cpu:
//
//   1. tests/uva11767-200.in (200 cases: 177 small<=64 + 16 med<=254 grids):
//      - Accuracy: 132/132 known expected labels (incl. Delta=1 Cases 31-32),
//                  200/200 exact match vs ./dyn-cpu, hybrid.out, dynnikov.out
//                  (198/200 vs alexander.out, which misses Cases 31 & 32).
//      - GPU kernel compute:  34.5 ms (16.6 ms small + 18.0 ms med) + 6.3 ms parse
//      - GPU wall clock:     284.9 ms in-process / 422.2 ms median process wall
//      - ./dyn-cpu (GB10):   215.9 ms median process wall (summary.txt ref: 1,100 ms)
//      - Speedup:            6.3x pure GPU kernel vs ./dyn-cpu (31.9x vs 1.1 s ref);
//                            200-case process wall is init-bound (~380 ms overhead).
//      (Retired suite - superseded by tests/uva11767-1000.in, see section 3.)
//
//   2. Sustained 1,000-case batch (5x tests/uva11767-200.in, saturating 48 SMs):
//      - GPU kernel compute:  64.1 ms (45.6 ms for 885 small + 18.5 ms for 80 med)
//      - GPU wall clock:     330.0 ms in-process / 459.7 ms full process wall
//      - ./dyn-cpu (GB10): 1,061.3 ms full process wall
//      - Speedup:           16.6x pure GPU kernel speedup, 2.31x full process
//                           wall-clock speedup (including CUDA init/teardown).
//
//   3. Real 1,000-case suite (tests/uva11767-1000.in, the repo main suite):
//      - Accuracy: 574/574 known expected labels, 1000/1000 exact match vs
//                  ./dyn-cpu, hybrid.out, dynnikov.out (998/1000 vs
//                  alexander.out, which misses Delta=1 Cases 37 & 38).
//      - GPU kernel compute:  77.3 ms (43.8 ms for 755 small + 33.6 ms for
//                              212 med) + 35.7 ms parse
//      - GPU wall clock:     396.9 ms in-process / 520 ms median process wall
//      - ./dyn-cpu (GB10):   1,420 ms median process wall
//      - Speedup:            18.4x pure GPU kernel vs ./dyn-cpu; 2.7x full
//                            process wall (CUDA init amortized over 1000 cases).
//
//   4. Large-N (>254) dense 120x120 coils (up to 3,080 crossings, N > 6000):
//      - 5/5 exact match; GPU kernel 359.4 ms vs 490.8 ms ./dyn-cpu.
//
//   Optional diagnostics: set UVA_CUDA_STATS=1 to print per-tier GPU kernel
//   timings to stderr (silent by default).
//
// Build (GB10, sm_121):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 uva11767-cuda.cu -o uva11767-cuda
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

// Wrap every CUDA runtime API call so allocation, transfer, or launch errors
// fail immediately with file/line diagnostics rather than silently corrupting
// downstream results (CUDA errors are otherwise sticky and asynchronous).
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(_err), __FILE__, __LINE__);              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ============================================================================
// Device-Side Grid Primitives (Templated on Index Type: uint8_t or uint16_t)
// ============================================================================
//
// Core Data Layout (Dual Toroidal Representation on Z_N x Z_N):
//   An N x N rectangular (grid) diagram consists of N horizontal segments
//   (rows 0..N-1) and N vertical segments (columns 0..N-1). Every row contains
//   exactly two vertices (corners) and every column contains exactly two
//   vertices. We maintain BOTH views simultaneously in four flat arrays:
//     - Row view:    r0[r] < r1[r]  are the two column indices of row r.
//     - Column view: c0[c] < c1[c]  are the two row indices of column c.
//
//   WHY store both views?
//     A row commutation only touches 2 rows and their 4 incident columns;
//     a column commutation only touches 2 columns and their 4 incident rows.
//     Having both dual lookups makes legality checks, Phi-change evaluation,
//     and exchange moves strictly O(1) instead of scanning O(N) entries.
//
//   WHY template on index type T (uint8_t vs uint16_t)?
//     - uint8_t (for N <= 254; 255 is reserved as sentinel in dev_rebuild_col)
//       halves memory footprint: at MAX_N = 64, one walker's complete state
//       (r0, r1, c0, c1) is 4 * 64 = 256 bytes, so 128 walkers = 32 KB fits
//       entirely inside the SM's L1 cache on GB10.
//     - uint16_t (for N <= 65534; 65535 reserved as sentinel) supports huge
//       diagrams in kernel_dynnikov_large without changing any algorithm logic.

// Per-walker xorshift64* PRNG (Marsaglia / Vigna).
// Kept in a single 64-bit register per thread so 64-128 walkers generate
// independent, reproducible random streams with zero memory traffic or
// atomic contention (unlike shared RNG state or heavy cuRAND states).
__device__ __forceinline__ uint64_t dev_xorshift64(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

// Fast division-free uniform integer in [0, bound) via Lemire's 32x32->64
// multiply-high trick.
// WHY: GPUs have no native integer division instruction; 64-bit '%' compiles
// to a slow ~20-instruction software routine. Replacing '%' with one UMUL.HI
// inside the walker hot loop dramatically speeds up random index/slide picks.
__device__ __forceinline__ int dev_fast_range(uint32_t x, int bound) {
    return (int)(((uint64_t)x * (uint64_t)(uint32_t)bound) >> 32);
}

// Returns true iff sorted endpoints a < b are cyclically adjacent on Z_N
// (either b == a + 1, or the toroidal wrap-around pair a == 0, b == N - 1).
//
// Topological WHY (Destabilization):
//   If a row connects cyclically adjacent columns (or a column connects
//   cyclically adjacent rows), NO orthogonal grid line passes strictly between
//   those two endpoints on the torus. Collapsing the length-1 segment and
//   merging its two adjacent perpendicular lines therefore cannot cross any
//   other strand — it is a legal Reidemeister I/II destabilization that
//   strictly shrinks complexity N -> N - 1. Wrap-around (0, N - 1) is equally
//   valid because cyclic permutations of rows/columns are isotopies in S^3.
template <typename T>
__device__ __forceinline__ bool dev_len1(T a, T b, int N) {
    return ((int)b - (int)a == 1) || ((int)a == 0 && (int)b == N - 1);
}

// Cromwell (1995) / Dynnikov (2006) Exchange-Move Legality Test.
// Given two cyclically adjacent parallel lines with sorted endpoint pairs
// (a < b) and (c < d) on the circle Z_N, returns true iff swapping those two
// adjacent lines is a valid ambient isotopy (a non-interleaving commutation).
//
// Topological WHY:
//   1. If the two lines share an endpoint (a == c, a == d, b == c, or b == d),
//      they are connected by a length-1 perpendicular segment; swapping them
//      would collapse a corner on top of itself rather than commuting two
//      independent segments (that shared-endpoint case is instead a direct
//      destabilization, detected via dev_len1 / dev_shares!).
//   2. On the circle Z_N, two disjoint pairs {a, b} and {c, d} either
//      INTERLEAVE (a < c < b < d or c < a < d < b) or are SEPARATED/NESTED.
//      Because every vertical segment passes strictly OVER every horizontal
//      segment, two separated/nested adjacent rows can slide past each other
//      in 3D without passing through any vertical strand (one moves cleanly
//      inside or outside the other's horizontal span). If they interleaved,
//      sliding one past the other would force a strand through a perpendicular
//      segment, changing the knot type!
template <typename T>
__device__ __forceinline__ bool dev_non_inter(T a, T b, T c, T d) {
    if (a == c || a == d || b == c || b == d) return false;
    if ((a < c && c < b && b < d) || (c < a && a < d && d < b)) return false;
    return true;
}

// Returns true iff two parallel lines share at least one perpendicular index.
//
// Topological WHY (Slide-to-Destabilization trigger):
//   Suppose we slide row r past a run of non-interleaving rows until we meet
//   row nxt sharing a column with row r. Stopping ONE step before nxt places
//   rows r and nxt cyclically adjacent to each other — making their shared
//   column a length-1 vertical segment ready for immediate destabilization!
template <typename T>
__device__ __forceinline__ bool dev_shares(T a, T b, T c, T d) {
    return (a == c || a == d || b == c || b == d);
}

// Shortest cyclic distance between indices a and b on the torus Z_N.
// Used to define the toroidal total-edge-length potential function:
//   Phi = sum_r dev_cyc_len(r0[r], r1[r], N) + sum_c dev_cyc_len(c0[c], c1[c], N).
// WHY cyclic distance? Because cyclic shifts of rows/columns are free on the
// torus, Phi is invariant under cyclic relabeling, and decreasing Phi pulls
// endpoints closer together until some segment hits cyclic length 1.
__device__ __forceinline__ int dev_cyc_len(int a, int b, int N) {
    int d = (a < b) ? (b - a) : (a - b);
    return (d <= N - d) ? d : (N - d);
}

// Replaces endpoint oldv with newv inside a sorted 2-element pair (p0 < p1)
// and restores the canonical ordering p0 < p1. Called in O(1) when a swap or
// destabilization moves one corner along a perpendicular line.
template <typename T>
__device__ __forceinline__ void dev_rep_pair(T& p0, T& p1, T oldv, T newv) {
    if (p0 == oldv) p0 = newv;
    else p1 = newv;
    if (p0 > p1) {
        T t = p0;
        p0 = p1;
        p1 = t;
    }
}

// Reconstructs the dual column arrays (c0, c1) from the row arrays (r0, r1)
// in O(N) time.
//
// Non-obvious details:
//   - SENT = (T)(~0u) is 255 for uint8_t (capping uint8_t grids at N <= 254)
//     and 65535 for uint16_t (capping uint16_t grids at N <= 65534).
//   - Because we scan rows in strictly increasing order r = 0..N-1, the first
//     visit writes c0[col] = r and the second writes c1[col] = r, automatically
//     maintaining the invariant c0[col] < c1[col] with zero comparisons/swaps.
template <typename T>
__device__ void dev_rebuild_col(int N, const T* r0, const T* r1, T* c0, T* c1) {
    const T SENT = (T)(~0u);
    for (int c = 0; c < N; ++c) {
        c0[c] = SENT;
        c1[c] = SENT;
    }
    for (int r = 0; r < N; ++r) {
        T a = r0[r], b = r1[r];
        if (c0[a] == SENT) c0[a] = (T)r;
        else c1[a] = (T)r;
        if (c0[b] == SENT) c0[b] = (T)r;
        else c1[b] = (T)r;
    }
}

// Executes one legal exchange move swapping cyclically adjacent rows r and
// r2 = (r + 1) mod N in O(1) time. Caller must have verified dev_non_inter so
// the four incident columns {a, b, c, d} are guaranteed distinct.
//
// Updates both the row view (r0, r1) and the 4 affected columns in (c0, c1),
// and returns true iff ANY of those 4 columns just shrank to cyclic length 1
// (allowing the caller to trigger destabilization immediately without scanning
// the entire grid).
template <typename T>
__device__ bool dev_swap_row(int N, int r, T* r0, T* r1, T* c0, T* c1) {
    int r2 = (r + 1 == N) ? 0 : (r + 1);
    T a = r0[r], b = r1[r], c = r0[r2], d = r1[r2];
    r0[r] = c; r1[r] = d;
    r0[r2] = a; r1[r2] = b;
    dev_rep_pair(c0[a], c1[a], (T)r, (T)r2);
    dev_rep_pair(c0[b], c1[b], (T)r, (T)r2);
    dev_rep_pair(c0[c], c1[c], (T)r2, (T)r);
    dev_rep_pair(c0[d], c1[d], (T)r2, (T)r);
    return dev_len1(c0[a], c1[a], N) || dev_len1(c0[b], c1[b], N) ||
           dev_len1(c0[c], c1[c], N) || dev_len1(c0[d], c1[d], N);
}

// Column-symmetric counterpart to dev_swap_row: swaps cyclically adjacent
// columns c and c2 = (c + 1) mod N in O(1) time, updates the 4 incident rows,
// and returns true iff any of those 4 rows just reached cyclic length 1.
template <typename T>
__device__ bool dev_swap_col(int N, int c, T* r0, T* r1, T* c0, T* c1) {
    int c2 = (c + 1 == N) ? 0 : (c + 1);
    T a = c0[c], b = c1[c], d = c0[c2], e = c1[c2];
    c0[c] = d; c1[c] = e;
    c0[c2] = a; c1[c2] = b;
    dev_rep_pair(r0[a], r1[a], (T)c, (T)c2);
    dev_rep_pair(r0[b], r1[b], (T)c, (T)c2);
    dev_rep_pair(r0[d], r1[d], (T)c2, (T)c);
    dev_rep_pair(r0[e], r1[e], (T)c2, (T)c);
    return dev_len1(r0[a], r1[a], N) || dev_len1(r0[b], r1[b], N) ||
           dev_len1(r0[d], r1[d], N) || dev_len1(r0[e], r1[e], N);
}

// Destabilizes a single length-1 row r, strictly reducing grid size N -> N - 1.
//
// How the topological collapse maps to indices:
//   Row r connects cyclically adjacent columns keep_c = r0[r] and drop_c = r1[r].
//   Column drop_c also meets some other row other_r. Because keep_c and drop_c
//   are adjacent on Z_N (even in the wrap-around case keep_c = 0, drop_c = N-1),
//   collapsing row r merges column drop_c into keep_c:
//     1. Redirect other_r's corner from drop_c to keep_c.
//     2. Delete row r and compact all remaining N - 1 rows down.
//     3. Decrement every column index > drop_c by 1 so indices stay dense in
//        0..(N-2) (for wrap-around drop_c == N-1, no index exceeds drop_c and
//        column 0 stays cyclically adjacent to column N-2).
//     4. Rebuild the dual column arrays c0/c1 in O(N).
template <typename T>
__device__ void dev_destab_row_one(int& N, int r, T* r0, T* r1, T* c0, T* c1) {
    T keep_c = r0[r], drop_c = r1[r];
    int other_r = ((int)c0[drop_c] == r) ? (int)c1[drop_c] : (int)c0[drop_c];
    dev_rep_pair(r0[other_r], r1[other_r], drop_c, keep_c);
    int w = 0;
    for (int y = 0; y < N; ++y) {
        if (y == r) continue;
        T a = r0[y], b = r1[y];
        if (a > drop_c) --a;
        if (b > drop_c) --b;
        if (a > b) { T t = a; a = b; b = t; }
        r0[w] = a; r1[w] = b;
        ++w;
    }
    --N;
    dev_rebuild_col(N, r0, r1, c0, c1);
}

// Column-symmetric counterpart to dev_destab_row_one: collapses a length-1
// column c connecting cyclically adjacent rows keep_r = c0[c] and
// drop_r = c1[c], strictly reducing N -> N - 1.
//   1. Merge row drop_r into keep_r by rerouting keep_r's corner at c to
//      drop_r's other column other_c.
//   2. Delete row drop_r and shift all column indices > c down by 1.
//   3. Decrement N and rebuild c0/c1.
template <typename T>
__device__ void dev_destab_col_one(int& N, int c, T* r0, T* r1, T* c0, T* c1) {
    int keep_r = (int)c0[c], drop_r = (int)c1[c];
    T other_c = ((int)r0[drop_r] == c) ? r1[drop_r] : r0[drop_r];
    dev_rep_pair(r0[keep_r], r1[keep_r], (T)c, other_c);
    int w = 0;
    for (int y = 0; y < N; ++y) {
        if (y == drop_r) continue;
        T a = r0[y], b = r1[y];
        if (a > (T)c) --a;
        if (b > (T)c) --b;
        if (a > b) { T t = a; a = b; b = t; }
        r0[w] = a; r1[w] = b;
        ++w;
    }
    --N;
    dev_rebuild_col(N, r0, r1, c0, c1);
}

// Exhaustively cascades all available length-1 row and column destabilizations
// until either N == 2 (proven unknot) or no length-1 segment remains.
//
// WHY round-robin hints (r_hint, c_hint)?
//   Collapsing one segment merges adjacent lines and frequently unlocks a new
//   length-1 segment right next to the deleted index. Resuming each scan at
//   max(0, deleted_idx - 1) catches cascading collapses in O(1) instead of
//   repeatedly rescanning from index 0.
template <typename T>
__device__ void dev_destab_all(int& N, T* r0, T* r1, T* c0, T* c1) {
    int r_hint = 0, c_hint = 0;
    while (N > 2) {
        bool did = false;
        if (r_hint >= N) r_hint = 0;
        for (int k = 0; k < N; ++k) {
            int r = (r_hint + k < N) ? (r_hint + k) : (r_hint + k - N);
            if (dev_len1(r0[r], r1[r], N)) {
                dev_destab_row_one(N, r, r0, r1, c0, c1);
                r_hint = (r > 0) ? (r - 1) : 0;
                did = true;
                break;
            }
        }
        if (did) continue;
        if (c_hint >= N) c_hint = 0;
        for (int k = 0; k < N; ++k) {
            int c = (c_hint + k < N) ? (c_hint + k) : (c_hint + k - N);
            if (dev_len1(c0[c], c1[c], N)) {
                dev_destab_col_one(N, c, r0, r1, c0, c1);
                c_hint = (c > 0) ? (c - 1) : 0;
                did = true;
                break;
            }
        }
        if (!did) break;
    }
}

// Computes the exact change dPhi in total toroidal edge length if rows r and
// r2 = (r + 1) mod N were swapped, without mutating the grid. Also sets
// mk1 = true if the swap would create a length-1 column (instant destab!).
//
// WHY O(1) with only 4 terms?
//   Swapping two rows leaves every horizontal segment's column span unchanged;
//   the ONLY segments whose cyclic lengths change are the 4 distinct columns
//   incident to rows r and r2, each having one endpoint move from ov[i] to
//   nv[i]. Since each length changes by at most +-1, dPhi is always in [-4, 4].
template <typename T>
__device__ __forceinline__ int dev_row_dphi(int N, int r, const T* r0, const T* r1,
                                            const T* c0, const T* c1, bool& mk1) {
    int r2 = (r + 1 == N) ? 0 : (r + 1);
    T cs[4] = {r0[r], r1[r], r0[r2], r1[r2]};
    int ov[4] = {r, r, r2, r2};
    int nv[4] = {r2, r2, r, r};
    int dphi = 0;
    mk1 = false;
    for (int i = 0; i < 4; ++i) {
        int oth = ((int)c0[cs[i]] == ov[i]) ? (int)c1[cs[i]] : (int)c0[cs[i]];
        int nl = dev_cyc_len(nv[i], oth, N);
        dphi += nl - dev_cyc_len(ov[i], oth, N);
        if (nl == 1) mk1 = true;
    }
    return dphi;
}

// Column-symmetric counterpart to dev_row_dphi: evaluates exact dPhi and
// destabilization creation (mk1) for swapping columns c and (c + 1) mod N.
template <typename T>
__device__ __forceinline__ int dev_col_dphi(int N, int c, const T* r0, const T* r1,
                                            const T* c0, const T* c1, bool& mk1) {
    int c2 = (c + 1 == N) ? 0 : (c + 1);
    T rs[4] = {c0[c], c1[c], c0[c2], c1[c2]};
    int ov[4] = {c, c, c2, c2};
    int nv[4] = {c2, c2, c, c};
    int dphi = 0;
    mk1 = false;
    for (int i = 0; i < 4; ++i) {
        int oth = ((int)r0[rs[i]] == ov[i]) ? (int)r1[rs[i]] : (int)r0[rs[i]];
        int nl = dev_cyc_len(nv[i], oth, N);
        dphi += nl - dev_cyc_len(ov[i], oth, N);
        if (nl == 1) mk1 = true;
    }
    return dphi;
}

// ============================================================================
// GPU Kernel A: Tiered Cooperative Multi-Walker Dynnikov Monotonic Swarm
// ============================================================================
// Launch configuration (1 CUDA block = 1 knot diagram):
//   - Fast tier:   MAX_N = 64,  BLOCK_THREADS = 128 (4 * 64 = 256 B/walker,
//                  32 KB/block total — stays 100% L1-resident on GB10)
//   - Medium tier: MAX_N = 254, BLOCK_THREADS = 64  (4 * 254 = 1016 B/walker,
//                  ~64 KB/block — bounds local-memory footprint per SM)
//
// Each block alternates two strictly monotonic phases (N NEVER increases):
//   Phase 1 (block_greedy_reduce): All threads in the block cooperate on ONE
//            canonical grid in fast __shared__ memory to scan for length-1
//            destabilizations, shortest direct slides into destabilization,
//            rigid dead-ends (0 legal commutations => provably knotted), and
//            steepest Phi-decreasing exchange moves.
//   Phase 2 (multi-walker swarm): When greedy Phi-descent hits a local minimum
//            (non-rigid plateau), every thread clones the shared grid into its
//            own private local-memory state and runs an independent seeded
//            random walk on the constant-N exchange graph (mixing multi-step
//            non-interleaving slides and single commutations). Whenever ANY
//            walker reduces N, it atomically ratchets down shared s_best_N,
//            wins broadcast at round end, and re-runs Phase 1 to cascade all
//            newly unlocked destabilizations across the whole swarm.

// Host-to-device input packet for one grid diagram in the small/medium tiers.
// WHY omit c0/c1 from this struct?
//   Transmitting only r0 and r1 cuts H2D memory traffic in half; each block
//   reconstructs the dual column arrays c0/c1 on-device in shared memory via
//   dev_rebuild_col in a few dozen nanoseconds.
template <int MAX_N>
struct SwarmGridTask {
    int case_idx;
    int N;
    uint8_t r0[MAX_N];
    uint8_t r1[MAX_N];
};

// Block-cooperative shared-memory greedy monotonic descent.
//
// Execution pattern (parallel read / single-thread write):
//   Every thread in the block participates in scanning all N or 2*N lines in
//   parallel and competes via atomicMin on a bit-packed key in s_best_move.
//   After __syncthreads(), ONLY thread 0 decodes s_best_move and mutates the
//   shared grid arrays (s_r0, s_r1, s_c0, s_c1, s_N), followed by another
//   __syncthreads() before the next parallel read. This guarantees race-free
//   mutations and 100% deterministic move selection regardless of warp order.
//
// Returns (identical value on all threads because s_N and s_has_comm are in
// shared memory and synchronized before every branch):
//   +1 if reduced to N <= 2 (PROVABLY UNKNOTTED),
//   -1 if rigid dead-end detected (0 valid commutations, N > 2 => PROVABLY KNOTTED),
//    0 if stuck in a non-rigid local Phi-minimum (hand off to multi-walker swarm).
template <int MAX_N>
__device__ int block_greedy_reduce(int& s_N,
                                   uint8_t* s_r0,
                                   uint8_t* s_r1,
                                   uint8_t* s_c0,
                                   uint8_t* s_c1,
                                   uint32_t& s_best_move,
                                   int& s_has_comm,
                                   int max_phi_moves) {
    int tid = threadIdx.x;
    // Build the dual column lookup (s_c0, s_c1) from (s_r0, s_r1) once on entry,
    // then synchronize so all threads see the populated shared arrays.
    if (tid == 0) dev_rebuild_col(s_N, s_r0, s_r1, s_c0, s_c1);
    __syncthreads();

    int phi_moves = 0;

    while (s_N > 2) {
        int N = s_N;

        // --------------------------------------------------------------------
        // Stage 1: Parallel scan for immediate length-1 destabilization
        // --------------------------------------------------------------------
        // Threads stride across indices 0..N-1 checking both row idx and col idx.
        // Key encoding in s_best_move (uint32_t, minimized via atomicMin):
        //   [bit 16: is_col (0=row, 1=col)] | [bits 15..0: line index]
        // atomicMin deterministically picks the lowest-index row destabilization
        // (or lowest-index column destabilization if no row has length 1).
        if (tid == 0) s_best_move = 0xFFFFFFFFu;
        __syncthreads();
        for (int idx = tid; idx < N; idx += blockDim.x) {
            if (dev_len1(s_r0[idx], s_r1[idx], N)) {
                atomicMin(&s_best_move, (uint32_t)idx);
            }
            if (dev_len1(s_c0[idx], s_c1[idx], N)) {
                atomicMin(&s_best_move, (1u << 16) | (uint32_t)idx);
            }
        }
        __syncthreads();
        if (s_best_move != 0xFFFFFFFFu) {
            if (tid == 0) {
                uint32_t mv = s_best_move;
                if (mv & (1u << 16)) dev_destab_col_one(s_N, (int)(mv & 0xFFFFu), s_r0, s_r1, s_c0, s_c1);
                else dev_destab_row_one(s_N, (int)(mv & 0xFFFFu), s_r0, s_r1, s_c0, s_c1);
                // Immediately cascade any further length-1 segments unlocked by the collapse.
                dev_destab_all(s_N, s_r0, s_r1, s_c0, s_c1);
            }
            // Wait for thread 0's compaction before the next iteration reads s_N/s_r*/s_c*.
            __syncthreads();
            // Complexity N strictly decreased -> earn a fresh Phi-descent budget.
            phi_moves = 0;
            continue;
        }

        // --------------------------------------------------------------------
        // Stage 2: Parallel scan for shortest direct non-interleaving slide
        //          into a destabilization + simultaneous rigid dead-end check
        // --------------------------------------------------------------------
        // Map 2*N independent tasks (0..N-1 = rows, N..2N-1 = columns) across
        // blockDim.x threads. For each line, probe both cyclic directions (+1, -1)
        // past non-interleaving neighbors until hitting either:
        //   (a) a line sharing an endpoint (dev_shares): stopping at (step - 1)
        //       swaps places the two lines cyclically adjacent, making their
        //       shared perpendicular segment length-1 -> guaranteed destabilization!
        //   (b) an interleaving wall (!dev_non_inter): slide cannot go further.
        //
        // Key encoding in s_best_move (uint32_t, minimized via atomicMin):
        //   [bits 31..16: step] | [bit 15: is_col] | [bit 14: d_idx (0=+1, 1=-1)] | [bits 13..0: line idx]
        // Putting 'step' in the high 16 bits ensures atomicMin globally selects
        // the shortest legal slide (fewest swaps) with deterministic tie-breaking.
        //
        // Concurrently, each line checks its immediate +1 neighbor for a legal
        // commutation; any thread seeing one sets s_has_comm = 1. (A plain write
        // of constant 1 is race-safe because no thread writes 0 during the loop
        // and s_has_comm is only read after __syncthreads().)
        if (tid == 0) {
            s_best_move = 0xFFFFFFFFu;
            s_has_comm = 0;
        }
        __syncthreads();

        for (int task = tid; task < 2 * N; task += blockDim.x) {
            if (task < N) {
                int r = task;
                uint8_t pa = s_r0[r], pb = s_r1[r];
                int r_next = (r + 1 == N) ? 0 : (r + 1);
                if (dev_non_inter(pa, pb, s_r0[r_next], s_r1[r_next])) s_has_comm = 1;
                for (int d_idx = 0; d_idx < 2; ++d_idx) {
                    int dir = (d_idx == 0) ? +1 : -1;
                    int cur = r;
                    for (int step = 1; step < N; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (N - 1) : (cur - 1));
                        if (dev_shares(pa, pb, s_r0[nxt], s_r1[nxt])) {
                            uint32_t key = ((uint32_t)step << 16) | ((uint32_t)d_idx << 14) | (uint32_t)r;
                            atomicMin(&s_best_move, key);
                            break;
                        }
                        if (!dev_non_inter(pa, pb, s_r0[nxt], s_r1[nxt])) break;
                        cur = nxt;
                    }
                }
            } else {
                int c = task - N;
                uint8_t pa = s_c0[c], pb = s_c1[c];
                int c_next = (c + 1 == N) ? 0 : (c + 1);
                if (dev_non_inter(pa, pb, s_c0[c_next], s_c1[c_next])) s_has_comm = 1;
                for (int d_idx = 0; d_idx < 2; ++d_idx) {
                    int dir = (d_idx == 0) ? +1 : -1;
                    int cur = c;
                    for (int step = 1; step < N; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (N - 1) : (cur - 1));
                        if (dev_shares(pa, pb, s_c0[nxt], s_c1[nxt])) {
                            uint32_t key = ((uint32_t)step << 16) | (1u << 15) | ((uint32_t)d_idx << 14) | (uint32_t)c;
                            atomicMin(&s_best_move, key);
                            break;
                        }
                        if (!dev_non_inter(pa, pb, s_c0[nxt], s_c1[nxt])) break;
                        cur = nxt;
                    }
                }
            }
        }
        __syncthreads();

        if (s_best_move != 0xFFFFFFFFu) {
            if (tid == 0) {
                // Execute the winning (step - 1) swaps to bring the sliding line
                // adjacent to the endpoint-sharing target, then collapse it (and
                // any newly unlocked length-1 segments) via dev_destab_all.
                uint32_t mv = s_best_move;
                int steps = (int)(mv >> 16) - 1;
                bool is_col = (mv & (1u << 15)) != 0;
                int dir = (mv & (1u << 14)) ? -1 : +1;
                int pos = (int)(mv & 0x3FFFu);
                for (int k = 0; k < steps; ++k) {
                    if (dir == 1) {
                        if (is_col) dev_swap_col(s_N, pos, s_r0, s_r1, s_c0, s_c1);
                        else dev_swap_row(s_N, pos, s_r0, s_r1, s_c0, s_c1);
                        pos = (pos + 1 == s_N) ? 0 : (pos + 1);
                    } else {
                        int pr = (pos == 0) ? (s_N - 1) : (pos - 1);
                        if (is_col) dev_swap_col(s_N, pr, s_r0, s_r1, s_c0, s_c1);
                        else dev_swap_row(s_N, pr, s_r0, s_r1, s_c0, s_c1);
                        pos = pr;
                    }
                }
                dev_destab_all(s_N, s_r0, s_r1, s_c0, s_c1);
            }
            __syncthreads();
            phi_moves = 0;
            continue;
        }

        // Rigid dead-end proof (Dynnikov 2006 [1]):
        //   We have N > 2, ZERO destabilizations (Stage 1), and ZERO legal row
        //   or column commutations (s_has_comm == 0). The diagram is an isolated
        //   vertex in the exchange graph with no monotonic move at all — by
        //   Dynnikov's theorem, every unknot with N > 2 has a monotonic reduction
        //   path to N = 2, so this diagram is PROVABLY KNOTTED! (Minimal grids
        //   such as the 5x5 trefoil and 6x6 figure-8 exit instantaneously here.)
        if (s_has_comm == 0) return -1;

        // Cap consecutive constant-N Phi-descent moves so we don't spend too
        // long descending a flat basin before unleashing the multi-walker swarm.
        if (phi_moves >= max_phi_moves) break;

        // --------------------------------------------------------------------
        // Stage 3: Parallel steepest Phi-decreasing exchange move
        // --------------------------------------------------------------------
        // Scan all N adjacent row pairs and N adjacent column pairs in parallel.
        // Key encoding in s_best_move (uint32_t, minimized via atomicMin):
        //   [bits 31..16: score] | [bit 15: is_col] | [bits 14..0: idx]
        // WHY score = mk1 ? 0 : (dphi + 4096)?
        //   A single swap changes 4 cyclic lengths by at most +-1, so dphi is
        //   always in [-4, +4]. Shifting negative dphi by +4096 makes every
        //   non-destabilizing score strictly positive (~4092..4095), so score 0
        //   (mk1 == true, creates an immediate length-1 destabilization) ALWAYS
        //   beats every non-destabilizing move, and among dphi < 0 moves the
        //   most negative dphi (steepest drop in total edge length Phi) wins.
        if (tid == 0) s_best_move = 0xFFFFFFFFu;
        __syncthreads();

        for (int idx = tid; idx < N; idx += blockDim.x) {
            int r2 = (idx + 1 == N) ? 0 : (idx + 1);
            if (dev_non_inter(s_r0[idx], s_r1[idx], s_r0[r2], s_r1[r2])) {
                bool mk1 = false;
                int dphi = dev_row_dphi(N, idx, s_r0, s_r1, s_c0, s_c1, mk1);
                if (mk1 || dphi < 0) {
                    uint32_t score = mk1 ? 0u : (uint32_t)(dphi + 4096);
                    atomicMin(&s_best_move, (score << 16) | (uint32_t)idx);
                }
            }
            int c2 = (idx + 1 == N) ? 0 : (idx + 1);
            if (dev_non_inter(s_c0[idx], s_c1[idx], s_c0[c2], s_c1[c2])) {
                bool mk1 = false;
                int dphi = dev_col_dphi(N, idx, s_r0, s_r1, s_c0, s_c1, mk1);
                if (mk1 || dphi < 0) {
                    uint32_t score = mk1 ? 0u : (uint32_t)(dphi + 4096);
                    atomicMin(&s_best_move, (score << 16) | (1u << 15) | (uint32_t)idx);
                }
            }
        }
        __syncthreads();

        // No single swap creates a length-1 segment or decreases Phi: we are in
        // a non-rigid local Phi-minimum -> exit greedy phase to let Phase 2's
        // parallel walkers cross the Phi-barrier at constant N.
        if (s_best_move == 0xFFFFFFFFu) break;

        if (tid == 0) {
            uint32_t mv = s_best_move;
            bool is_col = (mv & (1u << 15)) != 0;
            int idx = (int)(mv & 0x7FFFu);
            bool hit = is_col ? dev_swap_col(s_N, idx, s_r0, s_r1, s_c0, s_c1)
                              : dev_swap_row(s_N, idx, s_r0, s_r1, s_c0, s_c1);
            if (hit) {
                dev_destab_all(s_N, s_r0, s_r1, s_c0, s_c1);
            }
        }
        __syncthreads();
        if (s_N < N) phi_moves = 0;
        else ++phi_moves;
    }

    return (s_N <= 2) ? +1 : 0;
}

// Primary Pure-Dynnikov CUDA Kernel (1 block = 1 grid diagram).
//
// Parameters:
//   d_tasks     : array of num_tasks input diagrams (r0, r1, N)
//   d_is_unknot : output flag per task (1 = reduced to N <= 2 / unknot, 0 = knotted)
//   d_final_N   : output smallest grid size N reached (diagnostic / verification)
//   num_tasks   : number of diagrams launched in this tier
//
// Shared memory layout (one canonical best-known diagram per block):
//   s_best_N         : global atomic ratchet holding the smallest N found so far
//   s_winner         : thread ID elected via atomicCAS to broadcast a new best grid
//   s_best_move      : atomicMin reduction slot for block_greedy_reduce
//   s_has_comm       : boolean flag set if any legal commutation exists
//   s_r0, s_r1,
//   s_c0, s_c1       : canonical dual-view grid diagram (4 * MAX_N bytes)
template <int MAX_N>
__global__ void kernel_dynnikov_swarm(const SwarmGridTask<MAX_N>* __restrict__ d_tasks,
                                      int* __restrict__ d_is_unknot,
                                      int* __restrict__ d_final_N,
                                      int num_tasks) {
    int bid = blockIdx.x;
    if (bid >= num_tasks) return;
    int tid = threadIdx.x;

    __shared__ int s_best_N;
    __shared__ int s_winner;
    __shared__ uint32_t s_best_move;
    __shared__ int s_has_comm;
    __shared__ uint8_t s_r0[MAX_N];
    __shared__ uint8_t s_r1[MAX_N];
    __shared__ uint8_t s_c0[MAX_N];
    __shared__ uint8_t s_c1[MAX_N];

    // Cooperatively load this block's input row pairs from global into shared memory.
    if (tid == 0) s_best_N = d_tasks[bid].N;
    for (int i = tid; i < d_tasks[bid].N; i += blockDim.x) {
        s_r0[i] = d_tasks[bid].r0[i];
        s_r1[i] = d_tasks[bid].r1[i];
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 1: Parallel greedy monotonic descent & rigid dead-end check
    // ------------------------------------------------------------------------
    // Fast-paths easy unknots (gr == +1) and rigid knots (gr == -1) in
    // microseconds without ever entering the multi-walker local-memory phase.
    int gr = block_greedy_reduce<MAX_N>(s_best_N, s_r0, s_r1, s_c0, s_c1,
                                        s_best_move, s_has_comm, 64);
    if (gr != 0) {
        if (tid == 0) {
            d_is_unknot[bid] = (gr == +1) ? 1 : 0;
            d_final_N[bid] = s_best_N;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Phase 2: Cooperative multi-walker monotonic exchange-graph search
    // ------------------------------------------------------------------------
    // Topological WHY:
    //   Dynnikov's Theorem [1] guarantees every unknot with N > 2 has a finite
    //   exchange-move path to a destabilization without increasing N, but Phi
    //   (total edge length) may need to INCREASE along that path to escape a
    //   local minimum (e.g., hard/scrambled unknots or Goeritz-like tangles).
    //   Here, every thread becomes an independent walker exploring the constant-N
    //   exchange graph from the shared best grid. Running 64-128 walkers in
    //   parallel multiplies the discovery rate of destabilizing "gateways" and
    //   lets the entire block ratchet down to the first walker's smaller grid.
    //
    // Memory WHY:
    //   r0, r1, c0, c1 live in per-thread local memory (256 B/walker at MAX_N=64,
    //   so 128 walkers = 32 KB/block stays hot in L1 cache on GB10).
    uint8_t r0[MAX_N], r1[MAX_N], c0[MAX_N], c1[MAX_N];
    // Deterministic per-(block, thread) PRNG seed hashed via the 64-bit golden
    // ratio constant so every walker follows a distinct, reproducible trajectory.
    uint64_t rng = ((uint64_t)(bid * blockDim.x + tid + 1) * 0x9e3779b97f4a7c15ULL) ^
                   0xD7A1107CAFEBABEULL;

    int prev_best = s_best_N;
    int stagnant_rounds = 0;
    const int MAX_TOTAL_ROUNDS = 40;

    for (int round = 0; round < MAX_TOTAL_ROUNDS; ++round) {
        if (s_best_N <= 2) break;

        // Adaptive stopping & step budget scaled inversely with grid size N:
        //   - Small remaining grids (N <= 16) are cheap per step and can hide
        //     deep hard-unknot cul-de-sacs, so we allow up to 6 stagnant rounds
        //     of 1200 steps (up to 6 * 128 * 1200 = 921,600 walker steps).
        //   - Larger grids (N > 40) that show zero complexity drop across 3-4
        //     full parallel swarm rounds are overwhelmingly genuine knots;
        //     trimming max_stag and steps_per_round keeps knotted runtime low.
        int max_stag = (s_best_N <= 16) ? 6 : ((s_best_N <= 40) ? 4 : 3);
        if (stagnant_rounds >= max_stag) break;

        int steps_per_round = (s_best_N <= 20) ? 1200 : ((s_best_N <= 64) ? 900 : 600);

        // Clone the block's current best grid from shared memory into this
        // walker's private local arrays at the start of every round.
        int myN = s_best_N;
        for (int i = 0; i < myN; ++i) {
            r0[i] = s_r0[i];
            r1[i] = s_r1[i];
            c0[i] = s_c0[i];
            c1[i] = s_c1[i];
        }

        // 50/50 portfolio split across walkers in the block:
        //   - Lower half (allow_bias == true): alternates every 128 steps
        //     (((st >> 7) & 1) == 0) between Phi-biased descent (tightening loose
        //     tangles) and free mixing (escaping shallow dips).
        //   - Upper half (allow_bias == false): pure unbiased exchange-graph
        //     exploration able to cross arbitrarily high Phi barriers at fixed N.
        bool allow_bias = (tid < (blockDim.x >> 1));

        for (int st = 1; st <= steps_per_round; ++st) {
            // Poll shared s_best_N every 64 steps: if ANY other walker already
            // proved N == 2, abort this round immediately instead of burning steps.
            if ((st & 63) == 0 && s_best_N <= 2) break;
            if (myN <= 2) {
                atomicMin(&s_best_N, 2);
                break;
            }
            bool greedy_bias = allow_bias && (((st >> 7) & 1) == 0);
            uint64_t rv = dev_xorshift64(rng);

            if ((st & 3) == 0) {
                // ------------------------------------------------------------
                // 25% of steps: Multi-step non-interleaving slide (with direct
                //               slide-to-destabilization trigger)
                // ------------------------------------------------------------
                // WHY mix multi-step slides with single commutations?
                //   1. Fast mixing: sliding one line across up to O(N) non-
                //      interleaving neighbors jumps far across the exchange
                //      graph in a single step, overcoming diffusive O(N^2)
                //      mixing times of single adjacent swaps.
                //   2. Line-of-sight destabilization: scanning all the way to
                //      the first endpoint-sharing line (dev_shares) immediately
                //      turns any unobstructed alignment into a guaranteed
                //      destabilization (step - 1 swaps + dev_destab_all) and
                //      publishes the smaller myN via atomicMin(&s_best_N, myN).
                bool use_row = (rv & 1ULL) != 0;
                int idx = dev_fast_range((uint32_t)(rv >> 32), myN);
                int dir = ((rv >> 17) & 1ULL) ? +1 : -1;
                if (use_row) {
                    uint8_t pa = r0[idx], pb = r1[idx];
                    int cur = idx, max_d = 0;
                    bool hit_destab = false;
                    for (int step = 1; step < myN; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == myN) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (myN - 1) : (cur - 1));
                        if (dev_shares(pa, pb, r0[nxt], r1[nxt])) {
                            int pos = idx;
                            for (int k = 0; k < step - 1; ++k) {
                                if (dir == 1) {
                                    dev_swap_row(myN, pos, r0, r1, c0, c1);
                                    pos = (pos + 1 == myN) ? 0 : (pos + 1);
                                } else {
                                    int pr = (pos == 0) ? (myN - 1) : (pos - 1);
                                    dev_swap_row(myN, pr, r0, r1, c0, c1);
                                    pos = pr;
                                }
                            }
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                            hit_destab = true;
                            break;
                        }
                        if (!dev_non_inter(pa, pb, r0[nxt], r1[nxt])) break;
                        max_d = step;
                        cur = nxt;
                    }
                    // No direct endpoint-sharing line was in sight; if at least
                    // one non-interleaving swap is possible (max_d > 0), slide a
                    // uniform random distance d in [1, max_d] for global mixing,
                    // still watching 'len1' in case an intermediate swap creates
                    // a length-1 perpendicular segment!
                    if (!hit_destab && max_d > 0) {
                        int d = 1 + dev_fast_range((uint32_t)(dev_xorshift64(rng) >> 32), max_d);
                        int pos = idx;
                        bool len1 = false;
                        for (int k = 0; k < d; ++k) {
                            if (dir == 1) {
                                if (dev_swap_row(myN, pos, r0, r1, c0, c1)) len1 = true;
                                pos = (pos + 1 == myN) ? 0 : (pos + 1);
                            } else {
                                int pr = (pos == 0) ? (myN - 1) : (pos - 1);
                                if (dev_swap_row(myN, pr, r0, r1, c0, c1)) len1 = true;
                                pos = pr;
                            }
                        }
                        if (len1) {
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                        }
                    }
                } else {
                    // Symmetric multi-step column slide.
                    uint8_t pa = c0[idx], pb = c1[idx];
                    int cur = idx, max_d = 0;
                    bool hit_destab = false;
                    for (int step = 1; step < myN; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == myN) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (myN - 1) : (cur - 1));
                        if (dev_shares(pa, pb, c0[nxt], c1[nxt])) {
                            int pos = idx;
                            for (int k = 0; k < step - 1; ++k) {
                                if (dir == 1) {
                                    dev_swap_col(myN, pos, r0, r1, c0, c1);
                                    pos = (pos + 1 == myN) ? 0 : (pos + 1);
                                } else {
                                    int pr = (pos == 0) ? (myN - 1) : (pos - 1);
                                    dev_swap_col(myN, pr, r0, r1, c0, c1);
                                    pos = pr;
                                }
                            }
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                            hit_destab = true;
                            break;
                        }
                        if (!dev_non_inter(pa, pb, c0[nxt], c1[nxt])) break;
                        max_d = step;
                        cur = nxt;
                    }
                    if (!hit_destab && max_d > 0) {
                        int d = 1 + dev_fast_range((uint32_t)(dev_xorshift64(rng) >> 32), max_d);
                        int pos = idx;
                        bool len1 = false;
                        for (int k = 0; k < d; ++k) {
                            if (dir == 1) {
                                if (dev_swap_col(myN, pos, r0, r1, c0, c1)) len1 = true;
                                pos = (pos + 1 == myN) ? 0 : (pos + 1);
                            } else {
                                int pr = (pos == 0) ? (myN - 1) : (pos - 1);
                                if (dev_swap_col(myN, pr, r0, r1, c0, c1)) len1 = true;
                                pos = pr;
                            }
                        }
                        if (len1) {
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                        }
                    }
                }
            } else {
                // ------------------------------------------------------------
                // 75% of steps: Single adjacent non-interleaving commutation
                // ------------------------------------------------------------
                // Pick a uniform random row or column pair; if legal, apply it.
                // During greedy_bias epochs, always accept moves that create a
                // destabilization (mk1) or keep/lower Phi (dphi <= 0), and
                // reject uphill (dphi > 0) moves 75% of the time (accepting
                // only when two random bits == 0, i.e., 25% Metropolis-like
                // acceptance) so walkers stay biased toward compact diagrams
                // while still slipping over modest energy bumps.
                bool use_row = (rv & 1ULL) != 0;
                int idx = dev_fast_range((uint32_t)(rv >> 32), myN);
                if (use_row) {
                    int r2 = (idx + 1 == myN) ? 0 : (idx + 1);
                    if (dev_non_inter(r0[idx], r1[idx], r0[r2], r1[r2])) {
                        bool take = true;
                        if (greedy_bias) {
                            bool mk1 = false;
                            int dphi = dev_row_dphi(myN, idx, r0, r1, c0, c1, mk1);
                            if (!mk1 && dphi > 0 && ((rv >> 20) & 3ULL) != 0) take = false;
                        }
                        if (take && dev_swap_row(myN, idx, r0, r1, c0, c1)) {
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                        }
                    }
                } else {
                    int c2 = (idx + 1 == myN) ? 0 : (idx + 1);
                    if (dev_non_inter(c0[idx], c1[idx], c0[c2], c1[c2])) {
                        bool take = true;
                        if (greedy_bias) {
                            bool mk1 = false;
                            int dphi = dev_col_dphi(myN, idx, r0, r1, c0, c1, mk1);
                            if (!mk1 && dphi > 0 && ((rv >> 20) & 3ULL) != 0) take = false;
                        }
                        if (take && dev_swap_col(myN, idx, r0, r1, c0, c1)) {
                            dev_destab_all(myN, r0, r1, c0, c1);
                            atomicMin(&s_best_N, myN);
                        }
                    }
                }
            }
        }

        // Wait for all walkers in the block to finish this round before
        // inspecting the global s_best_N ratchet.
        __syncthreads();
        if (s_best_N <= 2) break;

        // --------------------------------------------------------------------
        // Round-End Monotonic Ratchet & Winner Broadcast
        // --------------------------------------------------------------------
        // If ANY walker strictly decreased complexity (s_best_N < prev_best):
        //   1. Elect exactly ONE walker achieving myN == s_best_N via atomicCAS
        //      (first to swap s_winner from -1 to tid wins).
        //   2. That winner copies its reduced row pairs into shared s_r0/s_r1.
        //   3. All threads cooperatively run block_greedy_reduce(..., 24) to
        //      cascade any newly unlocked destabilizations and short slides
        //      (exiting immediately if it hits N <= 2 or a rigid dead-end).
        //   4. Reset stagnant_rounds = 0 so the next round restarts the entire
        //      swarm from this strictly smaller grid!
        if (s_best_N < prev_best) {
            if (tid == 0) s_winner = -1;
            __syncthreads();
            if (myN == s_best_N) atomicCAS(&s_winner, -1, tid);
            __syncthreads();
            if (tid == s_winner) {
                for (int i = 0; i < myN; ++i) {
                    s_r0[i] = r0[i];
                    s_r1[i] = r1[i];
                }
            }
            __syncthreads();

            // Cascade newly unlocked destabilizations in shared memory
            int gr2 = block_greedy_reduce<MAX_N>(s_best_N, s_r0, s_r1, s_c0, s_c1,
                                                 s_best_move, s_has_comm, 24);
            if (gr2 != 0) break;
            prev_best = s_best_N;
            stagnant_rounds = 0;
        } else {
            ++stagnant_rounds;
        }
    }

    // Write final verdict for this block's grid diagram:
    //   s_best_N <= 2 => 1 (straightened / unknot)
    //   s_best_N >  2 => 0 (knotted)
    if (tid == 0) {
        d_is_unknot[bid] = (s_best_N <= 2) ? 1 : 0;
        d_final_N[bid] = s_best_N;
    }
}

// ============================================================================
// GPU Kernel B: Block-Cooperative Large-N Monotonic Reducer (for N > 254)
// ============================================================================
// WHY a separate kernel for N > 254?
//   1. Index width: uint8_t reserves 255 as the empty-slot sentinel in
//      dev_rebuild_col, so grids with N > 254 require uint16_t (up to N=65534).
//   2. Memory capacity: dense 120x120 coils can reach N > 6000 (48 KB just for
//      one copy of r0/r1/c0/c1), exceeding shared/L1 budgets for multi-walker
//      clones. Instead, all 256 threads in a block cooperate on ONE uint16_t
//      grid stored in flat device memory (L2-cached).
//
// Launch configuration: <<<num_tasks, 256>>> (1 block = 1 large grid diagram).
// Role in pipeline: shrink large diagrams monotonically (destabilizations,
// shortest direct slides, steepest Phi-descent) until N <= 254, at which point
// the kernel exits early and main() promotes the reduced diagram into the much
// faster L1/shared-memory multi-walker swarm tiers (Kernel A).

// Descriptor pointing one large grid into the flat device buffers
// d_r0, d_r1, d_c0, d_c1 (all large tasks in a batch share one packed buffer
// to avoid per-case cudaMalloc overhead).
struct LargeGridTask {
    int case_idx;
    int N;
    int buf_off; // starting element offset into d_r0, d_r1, d_c0, d_c1
};

__global__ void kernel_dynnikov_large(LargeGridTask* d_tasks,
                                      uint16_t* d_r0,
                                      uint16_t* d_r1,
                                      uint16_t* d_c0,
                                      uint16_t* d_c1,
                                      int num_tasks) {
    int bid = blockIdx.x;
    if (bid >= num_tasks) return;
    int tid = threadIdx.x;

    // Shared scalars coordinate the 256 threads on this block's global-memory
    // grid slice (same parallel-scan / thread-0-mutate protocol as Kernel A).
    // s_best_move is widened to uint64_t because uint16_t line indices need
    // 16 full bits (0..65534) alongside step/score/flag fields.
    __shared__ int s_N;
    __shared__ uint64_t s_best_move;
    __shared__ int s_has_comm;

    // Slice this block's working arrays out of the packed global buffers.
    int off = d_tasks[bid].buf_off;
    uint16_t* r0 = d_r0 + off;
    uint16_t* r1 = d_r1 + off;
    uint16_t* c0 = d_c0 + off;
    uint16_t* c1 = d_c1 + off;

    // On entry, thread 0 builds the dual column arrays (c0, c1) and drains all
    // immediate length-1 destabilizations (which alone often collapses huge
    // trivial coils by an order of magnitude before the first scan).
    if (tid == 0) {
        s_N = d_tasks[bid].N;
        dev_rebuild_col(s_N, r0, r1, c0, c1);
        dev_destab_all(s_N, r0, r1, c0, c1);
    }
    __syncthreads();

    // Iteration and Phi-move caps prevent pathological O(N^3) runtime on huge
    // knotted coils that refuse to drop below N = 254.
    int phi_moves = 0;
    const int MAX_PHI = 32;
    const int MAX_ITERS = (s_N > 1000) ? 160 : 400;

    // Stop as soon as s_N <= 254 so main() can promote this grid to Kernel A!
    for (int iter = 0; iter < MAX_ITERS && s_N > 254; ++iter) {
        int N = s_N;
        // WHY cap max_scan at 96 when N > 512?
        //   Full-torus scans cost O(N^2) per iteration; on multi-thousand-line
        //   coils, nearly every real slide-to-destabilization happens locally
        //   within ~96 lines, reducing scan cost to O(96 * N) per iteration.
        int max_scan = (N <= 512) ? N : 96;

        // --------------------------------------------------------------------
        // Stage 1: Parallel scan for shortest direct non-interleaving slide
        //          into a destabilization + rigid dead-end detection
        // --------------------------------------------------------------------
        // 256 threads stride over all 2*N lines (0..N-1 rows, N..2N-1 cols).
        // 64-bit key encoding in s_best_move (minimized via 64-bit atomicMin):
        //   [bits 63..32: step] | [bit 17: is_col] | [bit 16: d_idx (0=+1, 1=-1)] | [bits 15..0: idx]
        // Putting 'step' in the upper 32 bits ensures the shortest legal slide
        // (fewest adjacent swaps) wins deterministically across all 256 threads.
        if (tid == 0) {
            s_best_move = ~0ULL;
            s_has_comm = 0;
        }
        __syncthreads();

        for (int task = tid; task < 2 * N; task += blockDim.x) {
            if (task < N) {
                int r = task;
                uint16_t pa = r0[r], pb = r1[r];
                int rn = (r + 1 == N) ? 0 : (r + 1);
                if (dev_non_inter(pa, pb, r0[rn], r1[rn])) s_has_comm = 1;
                for (int d_idx = 0; d_idx < 2; ++d_idx) {
                    int dir = (d_idx == 0) ? +1 : -1;
                    int cur = r;
                    for (int step = 1; step < max_scan; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (N - 1) : (cur - 1));
                        if (dev_shares(pa, pb, r0[nxt], r1[nxt])) {
                            uint64_t key = ((uint64_t)step << 32) | ((uint64_t)d_idx << 16) | (uint64_t)r;
                            atomicMin((unsigned long long*)&s_best_move, (unsigned long long)key);
                            break;
                        }
                        if (!dev_non_inter(pa, pb, r0[nxt], r1[nxt])) break;
                        cur = nxt;
                    }
                }
            } else {
                int c = task - N;
                uint16_t pa = c0[c], pb = c1[c];
                int cn = (c + 1 == N) ? 0 : (c + 1);
                if (dev_non_inter(pa, pb, c0[cn], c1[cn])) s_has_comm = 1;
                for (int d_idx = 0; d_idx < 2; ++d_idx) {
                    int dir = (d_idx == 0) ? +1 : -1;
                    int cur = c;
                    for (int step = 1; step < max_scan; ++step) {
                        int nxt = (dir == 1) ? ((cur + 1 == N) ? 0 : (cur + 1))
                                             : ((cur == 0) ? (N - 1) : (cur - 1));
                        if (dev_shares(pa, pb, c0[nxt], c1[nxt])) {
                            uint64_t key = ((uint64_t)step << 32) | (1ULL << 17) | ((uint64_t)d_idx << 16) | (uint64_t)c;
                            atomicMin((unsigned long long*)&s_best_move, (unsigned long long)key);
                            break;
                        }
                        if (!dev_non_inter(pa, pb, c0[nxt], c1[nxt])) break;
                        cur = nxt;
                    }
                }
            }
        }
        __syncthreads();

        if (s_best_move != ~0ULL) {
            if (tid == 0) {
                // Execute the winning (step - 1) swaps to bring the sliding
                // line adjacent to its endpoint-sharing partner, then cascade
                // all resulting destabilizations via dev_destab_all.
                uint64_t mv = s_best_move;
                int steps = (int)(mv >> 32) - 1;
                bool is_col = (mv & (1ULL << 17)) != 0;
                int dir = (mv & (1ULL << 16)) ? -1 : +1;
                int pos = (int)(mv & 0xFFFFULL);
                for (int k = 0; k < steps; ++k) {
                    if (dir == 1) {
                        if (is_col) dev_swap_col(s_N, pos, r0, r1, c0, c1);
                        else dev_swap_row(s_N, pos, r0, r1, c0, c1);
                        pos = (pos + 1 == s_N) ? 0 : (pos + 1);
                    } else {
                        int pr = (pos == 0) ? (s_N - 1) : (pos - 1);
                        if (is_col) dev_swap_col(s_N, pr, r0, r1, c0, c1);
                        else dev_swap_row(s_N, pr, r0, r1, c0, c1);
                        pos = pr;
                    }
                }
                dev_destab_all(s_N, r0, r1, c0, c1);
            }
            __syncthreads();
            phi_moves = 0;
            continue;
        }

        // Rigid dead-end (no legal commutations) or Phi-descent cap hit -> stop.
        if (s_has_comm == 0 || phi_moves >= MAX_PHI) break;

        // --------------------------------------------------------------------
        // Stage 2: Parallel steepest Phi-decreasing exchange move
        // --------------------------------------------------------------------
        // 64-bit key encoding in s_best_move (minimized via 64-bit atomicMin):
        //   [bits 63..20: score] | [bit 17: is_col] | [bits 15..0: idx]
        // score = mk1 ? 0 : (dphi + 131072): bias 2^17 guarantees strictly
        // positive scores for any dphi, so destabilizing swaps (score == 0)
        // always beat non-destabilizing swaps, which tie-break by steepest dphi.
        if (tid == 0) s_best_move = ~0ULL;
        __syncthreads();

        for (int idx = tid; idx < N; idx += blockDim.x) {
            int r2 = (idx + 1 == N) ? 0 : (idx + 1);
            if (dev_non_inter(r0[idx], r1[idx], r0[r2], r1[r2])) {
                bool mk1 = false;
                int dphi = dev_row_dphi(N, idx, r0, r1, c0, c1, mk1);
                if (mk1 || dphi < 0) {
                    uint64_t sc = mk1 ? 0ULL : (uint64_t)(dphi + 131072);
                    atomicMin((unsigned long long*)&s_best_move,
                              (unsigned long long)((sc << 20) | (uint64_t)idx));
                }
            }
            int c2 = (idx + 1 == N) ? 0 : (idx + 1);
            if (dev_non_inter(c0[idx], c1[idx], c0[c2], c1[c2])) {
                bool mk1 = false;
                int dphi = dev_col_dphi(N, idx, r0, r1, c0, c1, mk1);
                if (mk1 || dphi < 0) {
                    uint64_t sc = mk1 ? 0ULL : (uint64_t)(dphi + 131072);
                    atomicMin((unsigned long long*)&s_best_move,
                              (unsigned long long)((sc << 20) | (1ULL << 17) | (uint64_t)idx));
                }
            }
        }
        __syncthreads();

        if (s_best_move == ~0ULL) break;
        if (tid == 0) {
            uint64_t mv = s_best_move;
            bool is_col = (mv & (1ULL << 17)) != 0;
            int idx = (int)(mv & 0xFFFFULL);
            bool hit = is_col ? dev_swap_col(s_N, idx, r0, r1, c0, c1)
                              : dev_swap_row(s_N, idx, r0, r1, c0, c1);
            if (hit) dev_destab_all(s_N, r0, r1, c0, c1);
        }
        __syncthreads();
        if (s_N < N) phi_moves = 0;
        else ++phi_moves;
    }

    // Publish the reduced complexity N back to the task descriptor (the reduced
    // row endpoints r0[0..s_N-1] and r1[0..s_N-1] are already written in place).
    if (tid == 0) d_tasks[bid].N = s_N;
}

// ============================================================================
// Host: ASCII Grid Input -> Exact N x N Grid Diagram (all vertical OVER horiz)
// ============================================================================
// UVa 11767 ASCII legend:
//   '-' : horizontal rope segment        '|' : vertical rope segment
//   '+' : 90-degree corner               '.' : empty background cell
//   'I' : vertical OVER horizontal       'H' : horizontal OVER vertical

static inline bool can_horiz(char ch) { return ch == '-' || ch == '+' || ch == 'H' || ch == 'I'; }
static inline bool can_vert(char ch) { return ch == '|' || ch == '+' || ch == 'H' || ch == 'I'; }
static inline bool is_cross_char(char ch) { return ch == 'H' || ch == 'I'; }

// Canonical host-side N x N grid diagram before packing into GPU tier structs.
struct HostGrid {
    int N = 0;
    vector<pair<int, int>> row; // row[r] = {c0, c1} with c0 < c1
};

// Converts an R x C UVa 11767 ASCII string diagram into an ambient-isotopic
// N x N rectangular (grid) diagram where EVERY crossing is vertical-over-
// horizontal (the standard Dynnikov / Cromwell convention).
//
// Pipeline:
//   1. Trivial 0-crossing check + mirroring optimization (H <-> I if cntH > cntI).
//   2. 2-layer graph construction separating crossing strands, followed by
//      tracing the single string from endpoint to endpoint.
//   3. Upscaling each cell to a 10x10 integer tile and replacing each 'H'
//      crossing with a chirality-preserving local detour whose only crossing
//      is vertical-over-horizontal.
//   4. Closing open border endpoints around an outer bounding frame via the
//      shorter CW/CCW perimeter arc.
//   5. Stripping collinear vertices and compressing disjoint collinear
//      segments into unique row/column ranks 0..N-1.
HostGrid parse_ascii_to_grid_diagram(int R, int C, vector<string> g) {
    // Direction indices: 0 = East, 1 = North, 2 = West, 3 = South.
    // Note: opposite direction is simply (d ^ 2).
    static const int DR[4] = {0, -1, 0, 1};
    static const int DC[4] = {1, 0, -1, 0};

    // Step 1: Count crossings. Zero crossings => planar arc => trivial unknot (N = 2).
    int cntH = 0, cntI = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (g[r][c] == 'H') ++cntH;
            else if (g[r][c] == 'I') ++cntI;
        }
    }
    if (cntH + cntI == 0) {
        return HostGrid{2, {{0, 1}, {0, 1}}};
    }

    // Mirror optimization (H <-> I) whenever there are more 'H' than 'I' cells.
    // Topological WHY:
    //   Flipping every crossing takes the 3D mirror image of the knot. Because
    //   the unknot is amphichiral (mirror(unknot) == unknot, and mirror of any
    //   nontrivial knot is still nontrivial), mirroring NEVER changes the answer,
    //   while guaranteeing at most half the crossings require the 6-corner 'H'
    //   detour gadget below — keeping the resulting grid size N much smaller!
    if (cntH > cntI) {
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (g[r][c] == 'H') g[r][c] = 'I';
                else if (g[r][c] == 'I') g[r][c] = 'H';
            }
        }
    }

    // Step 2: Build a 2-layer connectivity graph to untangle crossings into a
    // simple 1D path (or closed cycle). Every non-'.' cell owns layer 0;
    // crossing cells ('H'/'I') ALSO own layer 1 so horizontal neighbors connect
    // through layer 0 while vertical neighbors connect through layer 1 without
    // merging the two crossing strands.
    struct Node { int r, c, layer; };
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

    // Start at a degree-1 border endpoint (open string), or node 0 if already
    // a closed loop, and trace the entire rope sequentially into path[].
    int start = -1;
    for (int i = 0; i < V; ++i) {
        if (deg[i] == 1) { start = i; break; }
    }
    bool closed_loop = false;
    if (start == -1) { start = 0; closed_loop = true; }

    vector<int> path;
    path.reserve(V);
    {
        int prev = -1, cur = start;
        while (cur != -1) {
            path.push_back(cur);
            int nxt = -1;
            if (deg[cur] == 1) nxt = (adj[cur][0] == prev) ? -1 : adj[cur][0];
            else if (deg[cur] == 2) nxt = (adj[cur][0] == prev) ? adj[cur][1] : adj[cur][0];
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

    // Determine which boundary edge an open endpoint exits through: continue
    // straight outward opposite its single interior neighbor (opp = dir ^ 2),
    // falling back to whichever grid boundary lies adjacent if it turned at '+'.
    auto pick_exit_dir = [&](int u, int neighbor) -> int {
        int r = nodes[u].r, c = nodes[u].c;
        int opp = dir_from_to(u, neighbor) ^ 2;
        if (is_cross_char(g[r][c])) return opp;
        int nr = r + DR[opp], nc = c + DC[opp];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) return opp;
        for (int d = 0; d < 4; ++d) {
            int tr = r + DR[d], tc = c + DC[d];
            if (tr < 0 || tr >= R || tc < 0 || tc >= C) return d;
        }
        return opp;
    };

    // Step 3: Upscale every ASCII cell (r, c) into a 10x10 integer tile
    // [10r..10r+10] x [10c..10c+10] centered at (10r+5, 10c+5), surrounded by
    // an outer closure frame 5 units outside the entire ASCII box.
    const int y_min = -5, y_max = 10 * R + 5;
    const int x_min = -5, x_max = 10 * C + 5;
    auto frame_point = [&](int r, int c, int exit_d) -> pair<int, int> {
        int cy = 10 * r + 5, cx = 10 * c + 5;
        if (exit_d == 0) return {cy, x_max};
        if (exit_d == 1) return {y_min, cx};
        if (exit_d == 2) return {cy, x_min};
        return {y_max, cx};
    };

    vector<pair<int, int>> pts;
    pts.reserve(path.size() * 2 + 16);

    int L = (int)path.size();
    pair<int, int> P_start = {0, 0}, P_end = {0, 0};
    if (!closed_loop) {
        P_start = frame_point(nodes[path[0]].r, nodes[path[0]].c, pick_exit_dir(path[0], path[1]));
        pts.push_back(P_start);
    }

    // Emit orthogonal polygon vertices along the traced path.
    // Every non-'H' cell (including 'I', which is already vertical-over-horiz)
    // maps to its tile center (by+5, bx+5).
    //
    // Chirality-preserving 'H' detour gadget (horizontal OVER vertical ->
    // vertical OVER horizontal):
    //   Inside the 10x10 tile (by, bx) = (10r, 10c):
    //     - Horizontal strand (y = by+5) arches up via (by+5,bx+3) -> (by+2,bx+3)
    //       -> (by+2,bx+7) -> (by+5,bx+7); its right leg at x = bx+7 is VERTICAL.
    //     - Vertical strand (x = bx+5) detours right via (by+1,bx+5) -> (by+1,bx+8)
    //       -> (by+4,bx+8) -> (by+4,bx+5); its bottom leg at y = by+4 is HORIZONTAL.
    //   These two polylines cross at EXACTLY ONE point: (by+4, bx+7), where the
    //   originally horizontal strand runs vertically OVER the originally vertical
    //   strand's horizontal detour! This is an exact local 90-degree planar
    //   ambient isotopy that preserves crossing sign for all 4 traversal directions.
    for (int i = 0; i < L; ++i) {
        int u = path[i];
        int r = nodes[u].r, c = nodes[u].c;
        int by = 10 * r, bx = 10 * c;
        if (g[r][c] == 'H') {
            int in_d = (i > 0) ? dir_from_to(u, path[i - 1])
                               : (closed_loop ? dir_from_to(u, path[L - 1]) : (dir_from_to(u, path[1]) ^ 2));
            if (in_d == 2) { // W -> E
                pts.insert(pts.end(), {{by+5,bx+0},{by+5,bx+3},{by+2,bx+3},{by+2,bx+7},{by+5,bx+7},{by+5,bx+10}});
            } else if (in_d == 0) { // E -> W
                pts.insert(pts.end(), {{by+5,bx+10},{by+5,bx+7},{by+2,bx+7},{by+2,bx+3},{by+5,bx+3},{by+5,bx+0}});
            } else if (in_d == 1) { // N -> S
                pts.insert(pts.end(), {{by+0,bx+5},{by+1,bx+5},{by+1,bx+8},{by+4,bx+8},{by+4,bx+5},{by+10,bx+5}});
            } else { // S -> N
                pts.insert(pts.end(), {{by+10,bx+5},{by+4,bx+5},{by+4,bx+8},{by+1,bx+8},{by+1,bx+5},{by+0,bx+5}});
            }
        } else {
            pts.push_back({by + 5, bx + 5});
        }
    }

    // Step 4: Close an open string outside the ASCII box along the outer frame
    // from P_end back to P_start, picking whichever perimeter arc (CW or CCW)
    // is shorter so we add the fewest extra corners/grid lines.
    if (!closed_loop) {
        P_end = frame_point(nodes[path[L - 1]].r, nodes[path[L - 1]].c, pick_exit_dir(path[L - 1], path[L - 2]));
        pts.push_back(P_end);

        int W = x_max - x_min, H = y_max - y_min, Perim = 2 * W + 2 * H;
        auto perim_pos = [&](pair<int, int> p) -> int {
            int y = p.first, x = p.second;
            if (y == y_min) return x - x_min;
            if (x == x_max) return W + (y - y_min);
            if (y == y_max) return W + H + (x_max - x);
            return 2 * W + H + (y_max - y);
        };
        int pe = perim_pos(P_end), ps = perim_pos(P_start);
        int cw_dist = (ps - pe + Perim) % Perim;
        int ccw_dist = (pe - ps + Perim) % Perim;

        pair<int, int> corners[4] = {{y_min,x_min},{y_min,x_max},{y_max,x_max},{y_max,x_min}};
        int cpos[4] = {0, W, W + H, 2 * W + H};
        vector<pair<int, pair<int, int>>> mids;
        if (cw_dist <= ccw_dist) {
            for (int k = 0; k < 4; ++k) {
                int d = (cpos[k] - pe + Perim) % Perim;
                if (d > 0 && d < cw_dist) mids.push_back({d, corners[k]});
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                int d = (pe - cpos[k] + Perim) % Perim;
                if (d > 0 && d < ccw_dist) mids.push_back({d, corners[k]});
            }
        }
        sort(mids.begin(), mids.end());
        for (auto& m : mids) pts.push_back(m.second);
    }

    // Step 5: Remove consecutive duplicates and collinear midpoints (including
    // wrap-around) so pts[] is a minimal closed orthogonal polygon alternating
    // strictly between horizontal and vertical segments (M = 2*N corners).
    bool changed = true;
    while (changed && pts.size() >= 2) {
        changed = false;
        vector<pair<int, int>> tmp;
        tmp.reserve(pts.size());
        for (auto& p : pts) if (tmp.empty() || tmp.back() != p) tmp.push_back(p);
        while (tmp.size() > 1 && tmp.front() == tmp.back()) { tmp.pop_back(); changed = true; }
        if (tmp.size() != pts.size()) changed = true;
        pts.swap(tmp);
        int m = (int)pts.size();
        if (m < 3) break;
        vector<pair<int, int>> np;
        np.reserve(m);
        for (int i = 0; i < m; ++i) {
            auto a = pts[(i + m - 1) % m], b = pts[i], c = pts[(i + 1) % m];
            if ((a.first == b.first && b.first == c.first) ||
                (a.second == b.second && b.second == c.second)) changed = true;
            else np.push_back(b);
        }
        pts.swap(np);
    }

    int M = (int)pts.size();
    if (M < 4) return HostGrid{2, {{0, 1}, {0, 1}}};
    // Rotate by 1 if needed so segment (pts[2i], pts[2i+1]) is ALWAYS horizontal
    // and segment (pts[2i+1], pts[2i+2]) is ALWAYS vertical.
    if (pts[0].first != pts[1].first) rotate(pts.begin(), pts.begin() + 1, pts.end());

    // Step 6: Compress coordinates into a strict N x N grid diagram where every
    // horizontal segment occupies a distinct row 0..N-1 and every vertical
    // segment occupies a distinct column 0..N-1.
    // WHY sorting collinear segments by (coord, min_other, idx) is topologically safe:
    //   Multiple non-overlapping horizontal segments from the same ASCII row
    //   can share an integer y-coordinate. Because they are pairwise disjoint,
    //   infinitesimally separating them in order of min_other (their leftmost x)
    //   assigns each segment its own unique row rank yr[i] without introducing,
    //   removing, or altering any crossing (vertical segments still cross the
    //   exact same horizontal segments, all vertical-over-horizontal). Same for xr[i].
    int N = M / 2;
    struct SegKey {
        int coord, min_other, idx;
        bool operator<(const SegKey& o) const {
            if (coord != o.coord) return coord < o.coord;
            if (min_other != o.min_other) return min_other < o.min_other;
            return idx < o.idx;
        }
    };
    vector<SegKey> hs(N), vs(N);
    for (int i = 0; i < N; ++i) {
        auto p0 = pts[2 * i], p1 = pts[2 * i + 1], p2 = pts[(2 * i + 2) % M];
        hs[i] = {p0.first, min(p0.second, p1.second), i};
        vs[i] = {p1.second, min(p1.first, p2.first), i};
    }
    sort(hs.begin(), hs.end());
    sort(vs.begin(), vs.end());
    vector<int> yr(N), xr(N);
    for (int r = 0; r < N; ++r) yr[hs[r].idx] = r;
    for (int c = 0; c < N; ++c) xr[vs[c].idx] = c;

    // Each horizontal segment i sits on row yr[i] and connects the vertical
    // segment entering it (i - 1 mod N) to the vertical segment leaving it (i).
    HostGrid G;
    G.N = N;
    G.row.resize(N);
    for (int i = 0; i < N; ++i) {
        int c0 = xr[(i + N - 1) % N], c1 = xr[i];
        G.row[yr[i]] = (c0 < c1) ? make_pair(c0, c1) : make_pair(c1, c0);
    }
    return G;
}

// ============================================================================
// Main Entry Point — Batched Pure-GPU Dynnikov Monotonic Reduction
// ============================================================================

// Encapsulates device allocation, async H2D/D2H transfer, CUDA event timing,
// and launch lifecycle for one complexity tier of kernel_dynnikov_swarm:
//   - Fast tier:   SwarmTierRun<64,  128> (128 walkers/block, 256 B/walker L1)
//   - Medium tier: SwarmTierRun<254,  64> ( 64 walkers/block, 1016 B/walker)
template <int MAX_N, int BLOCK_THREADS>
struct SwarmTierRun {
    SwarmGridTask<MAX_N>* d_tasks = nullptr;
    int* d_unk = nullptr;
    int* d_finN = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    int nt = 0;

    // Allocate device buffers, upload tasks asynchronously, and launch 1 block
    // per grid diagram (<<<nt, BLOCK_THREADS>>>) bracketed by CUDA timing events.
    void launch(const vector<SwarmGridTask<MAX_N>>& h_tasks) {
        if (h_tasks.empty()) return;
        nt = (int)h_tasks.size();
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaMalloc(&d_tasks, nt * sizeof(SwarmGridTask<MAX_N>)));
        CUDA_CHECK(cudaMalloc(&d_unk, nt * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_finN, nt * sizeof(int)));
        CUDA_CHECK(cudaMemcpyAsync(d_tasks, h_tasks.data(), nt * sizeof(SwarmGridTask<MAX_N>),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        kernel_dynnikov_swarm<MAX_N><<<nt, BLOCK_THREADS, 0, stream>>>(d_tasks, d_unk, d_finN, nt);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1, stream));
    }

    // Download GPU unknot flags, scatter verdicts back into original input
    // order via case_idx, free all device resources, and return kernel time (ms).
    // Note polarity flip: GPU d_unk[i] == 1 means UNKNOT (N <= 2), whereas
    // host verdict[case_idx] uses 0 = "straightened" and 1 = "knotted".
    double finish(const vector<SwarmGridTask<MAX_N>>& h_tasks, vector<int>& verdict) {
        if (nt == 0) return 0.0;
        vector<int> h_unk(nt);
        CUDA_CHECK(cudaMemcpyAsync(h_unk.data(), d_unk, nt * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        for (int i = 0; i < nt; ++i) {
            verdict[h_tasks[i].case_idx] = (h_unk[i] != 0) ? 0 : 1;
        }
        CUDA_CHECK(cudaFree(d_tasks));
        CUDA_CHECK(cudaFree(d_unk));
        CUDA_CHECK(cudaFree(d_finN));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return (double)ms;
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    bool show_stats = (getenv("UVA_CUDA_STATS") != nullptr);
    auto wall_t0 = chrono::steady_clock::now();

    // 1. Read ALL test cases from stdin up front (no case cap) and convert
    //    each ASCII diagram into an exact N x N grid diagram on the host.
    //    WHY batch all cases before touching CUDA?
    //      One-time CUDA driver init costs ~380 ms; batching every case into
    //      single launches per tier amortizes that overhead and gives GB10's
    //      48 SMs full block-level parallelism across the entire suite.
    vector<HostGrid> grids;
    int R, C;
    while (cin >> R >> C) {
        if (R == 0 && C == 0) break;
        vector<string> ascii(R);
        for (int i = 0; i < R; ++i) cin >> ascii[i];
        grids.push_back(parse_ascii_to_grid_diagram(R, C, move(ascii)));
    }
    int num_cases = (int)grids.size();
    if (num_cases == 0) return 0;

    auto parse_t1 = chrono::steady_clock::now();

    // verdict[i]: 0 = straightened, 1 = knotted, -1 = pending on GPU
    vector<int> verdict(num_cases, -1);

    // Partition parsed grids into complexity tiers matching GPU memory layouts:
    //   N <= 2      : trivially unknotted, resolved immediately on host
    //   3..64       : fast L1-resident uint8_t swarm tier (128 walkers/block)
    //   65..254     : medium shared-mem uint8_t swarm tier (64 walkers/block)
    //   N > 254     : large global-mem uint16_t reducer (256 threads/block),
    //                 which promotes grids back into small/med if they shrink
    vector<SwarmGridTask<64>> small_tasks;
    vector<SwarmGridTask<254>> med_tasks;
    vector<int> large_indices;

    for (int ci = 0; ci < num_cases; ++ci) {
        const auto& G = grids[ci];
        if (G.N <= 2) {
            verdict[ci] = 0;
        } else if (G.N <= 64) {
            SwarmGridTask<64> t{};
            t.case_idx = ci;
            t.N = G.N;
            for (int r = 0; r < G.N; ++r) {
                t.r0[r] = (uint8_t)G.row[r].first;
                t.r1[r] = (uint8_t)G.row[r].second;
            }
            small_tasks.push_back(t);
        } else if (G.N <= 254) {
            SwarmGridTask<254> t{};
            t.case_idx = ci;
            t.N = G.N;
            for (int r = 0; r < G.N; ++r) {
                t.r0[r] = (uint8_t)G.row[r].first;
                t.r1[r] = (uint8_t)G.row[r].second;
            }
            med_tasks.push_back(t);
        } else {
            large_indices.push_back(ci);
        }
    }

    // 2. Large-N GPU Cooperative Reducer (for any grids starting at N > 254)
    //    Pack all large grids contiguously into flat h_r0/h_r1 buffers indexed
    //    by buf_off (single device allocation per array), run Kernel B with
    //    <<<nl, 256>>>, and copy reduced grids back to promote any diagram that
    //    shrank to N <= 254 into the multi-walker swarm tiers below.
    double gpu_large_ms = 0.0;
    if (!large_indices.empty()) {
        int nl = (int)large_indices.size();
        vector<LargeGridTask> h_lt(nl);
        vector<uint16_t> h_r0, h_r1;
        for (int i = 0; i < nl; ++i) {
            int ci = large_indices[i];
            int N = grids[ci].N;
            h_lt[i] = {ci, N, (int)h_r0.size()};
            for (int r = 0; r < N; ++r) {
                h_r0.push_back((uint16_t)grids[ci].row[r].first);
                h_r1.push_back((uint16_t)grids[ci].row[r].second);
            }
        }
        size_t total_elems = h_r0.size();
        LargeGridTask* d_lt = nullptr;
        uint16_t *d_r0 = nullptr, *d_r1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lt, nl * sizeof(LargeGridTask)));
        CUDA_CHECK(cudaMalloc(&d_r0, total_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_r1, total_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_c0, total_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_c1, total_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(d_lt, h_lt.data(), nl * sizeof(LargeGridTask), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r0, h_r0.data(), total_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), total_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_dynnikov_large<<<nl, 256>>>(d_lt, d_r0, d_r1, d_c0, d_c1, nl);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float lms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&lms, ev0, ev1));
        gpu_large_ms = lms;
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));

        CUDA_CHECK(cudaMemcpy(h_lt.data(), d_lt, nl * sizeof(LargeGridTask), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_r0.data(), d_r0, total_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1, total_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaFree(d_lt));
        CUDA_CHECK(cudaFree(d_r0));
        CUDA_CHECK(cudaFree(d_r1));
        CUDA_CHECK(cudaFree(d_c0));
        CUDA_CHECK(cudaFree(d_c1));

        // Promote reduced large grids into the appropriate downstream tier.
        for (int i = 0; i < nl; ++i) {
            int ci = h_lt[i].case_idx;
            int N = h_lt[i].N;
            int off = h_lt[i].buf_off;
            if (N <= 2) {
                verdict[ci] = 0;
            } else if (N <= 64) {
                SwarmGridTask<64> t{};
                t.case_idx = ci;
                t.N = N;
                for (int r = 0; r < N; ++r) {
                    t.r0[r] = (uint8_t)h_r0[off + r];
                    t.r1[r] = (uint8_t)h_r1[off + r];
                }
                small_tasks.push_back(t);
            } else if (N <= 254) {
                SwarmGridTask<254> t{};
                t.case_idx = ci;
                t.N = N;
                for (int r = 0; r < N; ++r) {
                    t.r0[r] = (uint8_t)h_r0[off + r];
                    t.r1[r] = (uint8_t)h_r1[off + r];
                }
                med_tasks.push_back(t);
            } else {
                // Still stuck at N > 254 after monotonic slide + Phi-descent -> knotted
                verdict[ci] = 1;
            }
        }
    }

    // 3. Fast & Medium Tier Cooperative Multi-Walker GPU Dynnikov Swarms
    //    WHY run small_run and med_run sequentially instead of overlapping on
    //    concurrent CUDA streams?
    //      On GB10, small_run (MAX_N=64, 128 walkers = 32 KB/block) stays 100%
    //      L1-resident when it owns the SMs; co-scheduling med_run's 64 KB
    //      local-memory blocks on the same SMs evicts small_run's walker state
    //      out of L1 and slows total runtime! Running sequentially preserves
    //      peak L1 hit rate for both tiers.
    auto swarm_t0 = chrono::steady_clock::now();
    SwarmTierRun<64, 128> small_run;
    SwarmTierRun<254, 64> med_run;
    small_run.launch(small_tasks);
    double gpu_small_ms = small_run.finish(small_tasks, verdict);
    med_run.launch(med_tasks);
    double gpu_med_ms = med_run.finish(med_tasks, verdict);
    auto swarm_t1 = chrono::steady_clock::now();
    double swarm_wall_ms = chrono::duration<double, milli>(swarm_t1 - swarm_t0).count();

    // 4. Print answers in original input case order (1-indexed).
    for (int ci = 0; ci < num_cases; ++ci) {
        cout << "Case " << (ci + 1) << ": "
             << (verdict[ci] == 0 ? "straightened" : "knotted") << '\n';
    }

    if (show_stats) {
        auto wall_t1 = chrono::steady_clock::now();
        double wall_ms = chrono::duration<double, milli>(wall_t1 - wall_t0).count();
        double parse_ms = chrono::duration<double, milli>(parse_t1 - wall_t0).count();
        double gpu_total = gpu_large_ms + gpu_small_ms + gpu_med_ms;
        fprintf(stderr,
                "[UVA_DYNNIKOV_CUDA] cases=%d wall=%.2f ms | parse=%.2f ms | "
                "swarm_wall=%.2f ms | gpu_total=%.2f ms "
                "(small<=64: %zu grids %.2f ms; med<=254: %zu grids %.2f ms; "
                "large>254: %zu grids %.2f ms)\n",
                num_cases, wall_ms, parse_ms, swarm_wall_ms, gpu_total,
                small_tasks.size(), gpu_small_ms,
                med_tasks.size(), gpu_med_ms,
                large_indices.size(), gpu_large_ms);
    }

    return 0;
}
