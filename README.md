# UVA 11767 — World of Knots

[UVa Online Judge problem 11767](https://onlinejudge.org/index.php?option=com_onlinejudge&Itemid=8&page=show_problem&problem=2867):
given a picture of a string curled on a table, decide whether it will curl up
into a knot when its ends are pulled out — i.e. whether the knot obtained by
closing the two ends outside the diagram is the unknot.

See [PROBLEM.md](PROBLEM.md) for the full statement.

## Solutions

Two independent single-file C++17 solutions, standard library only, each
self-contained in exactly one `.cc` file. Both read from stdin and write
`Case X: straightened` or `Case X: knotted` per case.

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
- `uva11767-dynnikov.cc` — Dynnikov monotonic grid simplification
  (Dynnikov 2006): greedily simplify the grid diagram with exchange moves and
  destabilizations that never increase complexity. In progress.

## Build and test

```sh
g++ -O2 -std=c++17 -o uva11767-alexander uva11767-alexander.cc
./uva11767-alexander < tests/uva11767-sample.in   # expect tests/uva11767-sample.out
./uva11767-alexander < tests/uva11767-extra.in    # expect tests/uva11767-extra.out
./uva11767-alexander < tests/uva11767-mirror.in   # expect tests/uva11767-mirror.out
```

## Complexity

Unknot recognition is in NP ∩ co-NP (co-NP side assuming GRH, Kuperberg 2014)
and not known to be in P; all known decision procedures are exponential in the
number of crossings in the worst case. The Alexander solution above is
polynomial in n (O(n^4) time) but answers a slightly weaker question — it
tests triviality of the Alexander polynomial, not unknottedness itself. The
Dynnikov procedure is a genuine decision procedure: greedy, terminating, and
correct, with cheap local moves, but its total number of moves has no known
polynomial bound in the worst case. In practice both are instant on this
problem's data (the samples have 3 crossings; grids are at most 120x120).
