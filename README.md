# Knots — learning knot theory by deciding knots

This repo is about learning knot theory, hands-on: given a picture of a
string curled on a table, decide whether it knots up when its ends are
pulled out — i.e. whether the knot obtained by closing the two ends outside
the diagram is the unknot. The motivating puzzle is
[UVa Online Judge problem 11767](https://onlinejudge.org/index.php?option=com_onlinejudge&Itemid=8&page=show_problem&problem=2867),
but that problem is a small piece of the repo, not the point: the point is
the mathematics — the Alexander polynomial, the Jones polynomial, quandle
colorings, and Dynnikov's monotonic grid reductions — each implemented from
scratch as an independent single-file solution, a 1000-case test suite
spanning classic knots to dense large grids, and a 28-case classic-knots
file with one named diagram per knot (the 26 Rolfsen knots the big suite
misses, plus the Conway and Kinoshita–Terasaka mutants) to compare them
against each other.

See [PROBLEM.md](PROBLEM.md) for the full UVa problem statement.

## Web demo — learn by pulling string

**Live: [https://jaher.github.io/knots/](https://jaher.github.io/knots/)** (deployed from
[`web/`](web/) by GitHub Actions on every push to `main`).

The demo is a learning tool, not just a visualisation. Each diagram is a string curled
on a table with two free ends; press **Pull the ends** and a verlet rope simulation
with segment–segment self-collision draws the ends apart — genuinely simulated, not a
canned morph. An unknot slides apart into a straight string; a knot draws tight and
jams, because the strands cannot pass through each other. The seven bundled cases are
taken from the 1000-case suite and each names the knot and explains what the pull
demonstrates: the trefoil, the sample unknot that differs from it by one crossing, a
straight string, the figure-eight, the pretzel P(−3, 5, 7) (whose Alexander polynomial
is 1, so the Alexander solver alone calls it straightened), a scrambled unknot that
looks hopelessly tangled but straightens, and a scrambled known knot that stays knotted.
You can also paste your own ASCII grid and pull it.

Next to the 3D view, an **Invariants** panel shows the calculation the solvers use,
for the selected case — the Alexander polynomial step by step (crossings →
Wirtinger presentation → Fox-derivative Alexander matrix → determinant → Δ(t)),
the Jones polynomial (Kauffman-bracket state sum), the dihedral quandle colouring
counts (R₃ and R₅), and the Dynnikov grid complexity (N before and after reduction).
Every number is precomputed from the repo's own solvers and embedded in
[`web/cases.json`](web/cases.json), so the page shows exactly what the programs
compute; a live Alexander computation for pasted custom grids is not built in.
Each invariant carries a one-line explanation of what it tells you — including the
cases where an invariant is blind (Δ(t) = 1 and the small quandles both fail on the
pretzel, which is why the Jones polynomial and the pull matter).

Caveat: the rope is a simulation, not a proof. A knot that jams in the simulation is
evidence, not a theorem, and a very tangled unknot can take a while to work itself
out. The physics was verified in Node on all seven bundled cases (the simulated
pull agrees with the test-suite verdict on every one).

## Solutions

Four independent solutions, each self-contained in exactly one file. All four
read from stdin and write `Case X: straightened` or `Case X: knotted` per case.
The first three are single-file C++17, standard library only; the fourth is a
single-file CUDA implementation of Dynnikov's method.

- [`uva11767-alexander.cc`](uva11767-alexander.cc) — Alexander polynomial via
  Fox calculus on the Wirtinger presentation: trace the string, split it into
  arcs at the undercrossings, build the Alexander matrix from the crossing
  relations, and take its determinant by interpolation modulo two primes. The
  knot is the unknot iff the determinant is a monomial. Time O(n^4), space
  O(n^2) in the number of crossings n. Header carries the full method
  description and references (Alexander 1928, Fox 1953, Crowell & Fox 1963,
  Rolfsen 1976). Caveat: Alexander = 1 does not imply unknot in full
  generality (the Conway knot), but it decides every diagram in this
  problem's data.
- [`uva11767-hybrid.cc`](uva11767-hybrid.cc) — Five-layer solver: (1) a
  deterministic Reidemeister simplifier (R1, R2, nugatory crossings, 2-cut,
  pass reroutes) that reduces a diagram to its prime components; (2) fast
  polynomial-time knottedness proofs (alternating test + modular Alexander
  polynomial filter); (3) a hard-unknot local search (R3, generalized
  rerouting, inverse R2) that escapes diagrams stuck under R1/R2; (4) the
  Kauffman bracket / Jones polynomial via a frontier dynamic program; (5)
  finite quandle colorings of the Wirtinger presentation. A component is
  reported knotted iff some layer proves it; otherwise the answer defaults to
  straightened. Header carries the full method description and references
  (Reidemeister 1932, Alexander 1928, Fox 1953, Kauffman 1987, Joyce 1982,
  Matveev 1984). Caveat: a practical solver, not a proven decision procedure —
  unlike Dynnikov it can in principle default to straightened on a diagram no
  layer proves knotted. Empirically it decides everything tested, including
  Alexander-trivial knots (Conway, pretzels, Whitehead doubles) that the
  Alexander solution alone cannot see, and dense 120x120 grids.
- [`uva11767-dynnikov.cc`](uva11767-dynnikov.cc) — Pure Dynnikov monotonic
  grid simplification (Dynnikov 2006): convert the ASCII diagram to a
  rectangular (grid) diagram, then reduce it with exchange moves
  (commutations) and destabilizations that never increase the grid size N. A
  diagram that reduces to N = 2 is the unknot; a rigid state whose exchange
  graph is exhausted without a destabilization is provably knotted. Header
  carries the full method description and references (Dynnikov 2006, Cromwell
  1995). Caveat: the exchange-graph search is exhaustive for N <= 9, but for
  larger N the exchange walk is budget-limited, so a "knotted" verdict on
  budget expiry is a practical default rather than a proof.
- [`uva11767-cuda.cu`](uva11767-cuda.cu) — Pure Dynnikov monotonic grid
  simplification on the GPU (GB10, sm_121): the same algorithm as
  `uva11767-dynnikov.cc` — exchange moves + destabilization, no algebraic
  invariants anywhere — with the exchange-graph search parallelized across
  CUDA blocks (a tiered multi-walker swarm per grid, plus a cooperative
  kernel for N > 254). Requires an NVIDIA GPU and nvcc; it cannot run on the
  CPU-only UVa judge. Header carries the full method description and
  references (Dynnikov 2006, Cromwell 1995). Caveat: same as CPU Dynnikov —
  for large N the exchange walk is budget-limited, so a "knotted" verdict on
  budget expiry is a practical default rather than a proof. Honest benchmark
  (GB10, median of 3 runs): the GPU kernels are 18.4× faster than CPU
  Dynnikov on the 1000-case suite (77 ms vs 1,420 ms), but a ~0.3–0.4 s CUDA
  driver-init cost dominates small runs, so the end-to-end speedup is 2.7×
  on the 1000-case file (0.52 s vs 1.42 s) and the CUDA binary is slower than
  CPU Dynnikov on small inputs.

## Build and test

```sh
g++ -O2 -std=c++17 -o uva11767-alexander uva11767-alexander.cc
./uva11767-alexander < tests/uva11767-sample.in   # expect tests/uva11767-sample.out
./uva11767-alexander < tests/uva11767-extra.in    # expect tests/uva11767-extra.out
./uva11767-alexander < tests/uva11767-mirror.in   # expect tests/uva11767-mirror.out

g++ -O2 -std=c++17 -o uva11767-hybrid uva11767-hybrid.cc
./uva11767-hybrid < tests/uva11767-sample.in      # expect tests/uva11767-sample.out
./uva11767-hybrid < tests/uva11767-extra.in       # expect tests/uva11767-extra.out
./uva11767-hybrid < tests/uva11767-mirror.in      # expect tests/uva11767-mirror.out

g++ -O2 -std=c++17 -o uva11767-dynnikov uva11767-dynnikov.cc
./uva11767-dynnikov < tests/uva11767-sample.in    # expect tests/uva11767-sample.out
./uva11767-dynnikov < tests/uva11767-extra.in     # expect tests/uva11767-extra.out
./uva11767-dynnikov < tests/uva11767-mirror.in    # expect tests/uva11767-mirror.out

# CUDA (needs an NVIDIA GPU + nvcc; GB10 / sm_121 shown)
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 -o uva11767-cuda uva11767-cuda.cu
./uva11767-cuda < tests/uva11767-sample.in        # expect tests/uva11767-sample.out
```

### 1000-case suite

`tests/uva11767-1000.in` is a single 1000-case file spanning classic knots to
complex large knots: the 6 existing tests, torus knots T(2,q) and their
mirrors, twist knots, 104 pretzel knots (including the Alexander-trivial
P(−3,5,7) and P(−5,7,17)), 150 connected sums (2- to 4-fold, from 10 base
knots), scrambled unknots and scrambled known knots (proven by grid moves),
250 random grids, and 200 dense large grids up to 119×115 with 473 crossings.
`tests/uva11767-1000.expected` records the expected label per case (420 knotted,
154 straightened, 426 unknown — the unknowns have no construction proof and rely
on three-way agreement). `tests/uva11767-1000.summary.txt` records the run.
The suite is generated deterministically by `tests/generator/gen1000.py`
(Python, stdlib only); re-running it reproduces the `.in` file exactly
(sha256-verified). It supersedes the 200-case suite, whose files were removed
(they remain in git history). One fix over the 200-case generator: its 20
"scrambled known knot" cases were only 3 distinct diagrams — the literal base
grids admit no legal commutation moves — so the 1000-case generator scrambles
random-grid bases instead and enforces distinct diagrams.
The CUDA solution's output is `tests/uva11767-1000-cuda.out` — it matches the
hybrid and Dynnikov outputs on all 1000 cases (and agrees with the Alexander
output except on cases 37–38, where it answers `knotted`, correctly).

```sh
for p in alexander hybrid dynnikov; do
  g++ -O2 -std=c++17 -o uva11767-$p uva11767-$p.cc
  ./uva11767-$p < tests/uva11767-1000.in > tests/uva11767-1000-$p.out
done
# CUDA (GPU required):
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 -o uva11767-cuda uva11767-cuda.cu
./uva11767-cuda < tests/uva11767-1000.in > tests/uva11767-1000-cuda.out
diff tests/uva11767-1000-alexander.out tests/uva11767-1000-hybrid.out
diff tests/uva11767-1000-alexander.out tests/uva11767-1000-dynnikov.out
diff tests/uva11767-1000-hybrid.out tests/uva11767-1000-cuda.out
```

(For per-case timing with the 10 s limit enforced, use
`tests/generator/run1000.py <bindir>`, which runs each case separately.)

Result (see the summary file for detail): the four programs agree on 998/1000.
The two disagreements are cases 37–38, the Alexander-trivial pretzels — the
Alexander solver answers `straightened` there (its determinant test cannot see
a Δ = 1 knot; the known Conway blind spot), while the hybrid, Dynnikov, and
CUDA solvers all answer `knotted`. Against the 574 known labels: Alexander 572/574,
hybrid 574/574, Dynnikov 574/574, CUDA 574/574. The 426 unknown-label cases are unanimous
across all four. No case exceeds the 10 s limit (slowest single case 7.38 s,
a dense n=58 grid with 473 crossings, for the Alexander solver). Note the problem statement says "at most 80 cases", but
all three programs loop with no case cap, so the 1000-case file runs as-is.

### Giant benchmark: CPU Dynnikov vs CUDA Dynnikov at thousands of crossings

Two 8-case files, grid size n = 58, 80, 100, 120, 150, 200, 250, 300
(ASCII size (2n+1)x(2n-1), so the n=300 cases are 601x599 and exceed the
UVa 120x120 limit — benchmark-only): `tests/uva11767-giant-knotted.in`
(random dense grids, up to 9,901 crossings) and
`tests/uva11767-giant-unknot.in` (Phi-biased commutation scrambles of the
trivial grid, up to 6,168 crossings — proven unknots by construction, since
commutations preserve knot type). Generated deterministically by
`tests/generator/gen_giant.py` (fixed seed); the full sweep table and the
honest conclusion are in `tests/uva11767-giant.summary.txt`.

The result is the opposite of what was expected, and it is worth stating
plainly: **there is no gigantic speedup here.** CPU Dynnikov is flat at
~1.5–11.5 ms at every size, knotted or unknot, with a flat 1000-step plateau
budget (`UVA_DYNNIKOV_STEP_BUDGET=1000`, a benchmark-only override in
`uva11767-dynnikov.cc` — the default tiered budget is unchanged) — for a
knotted case it runs one plateau round and then defaults to "knotted", and
for an unknot it follows the greedy cascade down to N=2 in milliseconds.
The CUDA kernel is 0.7–19 ms per case — comparable, often slower (kernel
speedups 0.12x–5.1x, mostly below 1x, no systematic growth with n); the best
in the sweep is 5.1x on the n=300 knotted case (9,901 crossings; it was
7.6x under the tiered budget, and the drop is because the CPU got faster,
not because the kernel slowed — kernel times are essentially unchanged).
And end-to-end a single-case CUDA invocation is 25–200x *slower* than the
CPU, because the ~0.3 s driver-init cost dominates both. CPU and CUDA agree
on all 16 verdicts, and the hybrid solver (as an independent oracle) agrees
on all 16 too — cutting the budget from the tiered table to a flat 1000
flipped no verdict anywhere, and the whole-file outputs are byte-identical
to the committed ones. Note the asymmetry in what the verdicts mean: the
CPU's giant-case "straightened" verdicts are completed reductions (genuine
proofs), while its giant-case "knotted" verdicts are budget-expiry defaults
— the independent evidence those cases really are knotted is the hybrid
solver (Jones/Alexander layers, 3.4 s on the n=300 case) plus the random-grid
construction. A hard unknot was also attempted — a Phi-biased scramble
greedily simplified to a Phi local minimum with no length-1 edge (N=54, 162
crossings) — but the C++ solver's multi-step slides reduce it in 2–4 ms, so
no construction found so far makes CPU Dynnikov slow. If a gigantic speedup
is wanted, the input has to make the CPU actually search, and no such
construction is known in this repo yet. (For contrast, on the 1000-case
suite the GPU kernels *are* 18.4x faster than CPU Dynnikov in aggregate —
77 ms vs 1,420 ms — because there the CPU's total is dominated by many
mid-size cases where its walk runs longer.)

### Classic knots

The classic knots are the heart of this repo's knot-theory content — the
named knots a student meets first — so they get their own file, one case per
knot, each named in the expected file. `tests/uva11767-classic.in` has 28
cases: the 26 prime knots through 8 crossings that the 1000-case suite does
*not* already cover, plus the two famous Alexander-trivial mutants, the
Conway knot (11n_34) and the Kinoshita–Terasaka knot (11n_42).

The 1000-case suite already covers 9 of the 35 Rolfsen knots by
name/construction — 3_1, 5_1, 7_1 as torus knots T(2,3), T(2,5), T(2,7);
4_1, 5_2, 6_1, 7_2, 8_1 as twist knots P(1,1,−3), P(1,1,3), P(1,1,−5),
P(1,1,5), P(1,1,−7); 7_4 as the pretzel P(1,3,3) and 8_1 again as P(1,−3,5)
(the pretzel matches were checked by Alexander + Jones against the Rolfsen
table). The 26 cases here are the rest: 6_2, 6_3, 7_3, 7_5, 7_6, 7_7,
8_2–8_21. (The 1000-case suite's random and dense grids may contain further
Rolfsen knots by accident; only named/construction coverage counts here.)

Each diagram is the closure of a braid word from KnotInfo
(`tests/generator/knotinfo_rolfsen.json`), negated — this builder's +i is the
mirror of KnotInfo's +i, so negating gives the KnotInfo-handed knot — built by
`tests/generator/braid.py` and opened with `open_top`. Every case is verified
before inclusion by `tests/generator/gen_classic.py`: a valid single-string
diagram, the Alexander polynomial matching KnotInfo (up to ±t^k), and the
Jones polynomial (Kauffman-bracket state sum, `tests/generator/jones.py`)
matching KnotInfo exactly. Conway and KT have Δ = 1 and share the same Jones
polynomial — they are mutants — and are distinguished by their braid words and
their Dowker–Thistlethwaite codes, which differ (recorded in
`tests/uva11767-classic.summary.txt`). Some KnotInfo braid words are
non-minimal, so a diagram can have more crossings than the knot's minimum
(e.g. 8_3 is a 10-crossing diagram of an 8-crossing knot); the knot type is
what is verified, not minimality. `tests/generator/gen_classic.py` is
deterministic and reproduces the `.in` exactly (sha256-verified).

Result (see the summary file for detail): the four programs agree on 26/28.
The two disagreements are cases 27–28, Conway and KT — the Alexander solver
answers `straightened` there, its documented blind spot, since both are
Δ = 1; hybrid, Dynnikov, and CUDA all answer `knotted` (28/28 each), and the
CUDA verdicts are byte-identical to Dynnikov's. No timeouts, no crashes; the
CUDA run is slower end-to-end than CPU Dynnikov on these tiny cases
(~0.6 s of CUDA init per case), the same init-cost effect as on the
200-case file.

The Whitehead doubles of the trefoil and the figure-eight are *not* in this
file: no valid construction was found. The doubled-braid + clasp route was
tried — the 2-cable verifies (2 components) — but appending a twist/swap on
the last two strands gives twisted doubles with Δ ≠ 1, and the Whitehead
clasp is a non-braid tangle that needs the closure arcs, not an appended
braid word, so the braid builder cannot express it. A Whitehead double needs
a different construction (a PD/DT-code diagram, or a direct ASCII clasp
pattern).

## Complexity

Unknot recognition is in NP ∩ co-NP (co-NP side assuming GRH, Kuperberg 2014)
and not known to be in P; all known decision procedures are exponential in the
number of crossings in the worst case. The Alexander solution above is
polynomial in n (O(n^4) time) but answers a slightly weaker question — it
tests triviality of the Alexander polynomial, not unknottedness itself. The
hybrid solution combines polynomial-time filters with exponential worst-case
exact layers (Jones DP, quandle colorings) and a heuristic search, so it has
no polynomial worst-case bound either, and it is a practical solver rather
than a proven decision procedure. The Dynnikov procedure is a genuine decision
procedure: greedy, terminating, and correct, with cheap local moves, but its
total number of moves has no known polynomial bound in the worst case. In
practice all three are instant on this problem's data (the samples have 3 crossings;
grids are at most 120x120).
