# UVA 11767 — World of Knots

## Problem statement

Given the picture of a string laid out curled on a table, determine if it will
curl up into a knot when the ends are pulled out (i.e. whether the knot
obtained by closing the two ends outside the diagram is the unknot).

The diagram is a grid of characters:

- `-` horizontal string segment, `|` vertical string segment
- `+` corner where the string turns at a right angle (connected to exactly one
  vertical and one horizontal neighbour)
- `H` crossing where the horizontal string passes OVER the vertical string
- `I` crossing where the horizontal string passes UNDER the vertical string
- `.` empty space

Two horizontally adjacent non-empty cells are connected by the string iff
neither is `|`. Two vertically adjacent non-empty cells are connected iff
neither is `-`. Every `+` is a proper corner. Only border cells other than
dots are endpoints of the string. The input unambiguously specifies one valid
string starting and ending at the border.

Input: at most 80 test cases. Each starts with a line `r c` (2 <= r, c <= 120),
followed by r lines of exactly c characters. Input ends with a line `0 0`.

Output: for each case, one line `Case X: straightened` or `Case X: knotted`.

## Samples

Sample input:

```
9 15
...............
...+------+....
...|......|....
...|...+--H----
...|...|..|....
---I---H--+....
...|...|.......
...+---+.......
...............
9 15
...............
...+------+....
...|......|....
...|...+--I----
...|...|..|....
---I---H--+....
...|...|.......
...+---+.......
...............
0 0
```

Sample output:

```
Case 1: knotted
Case 2: straightened
```

Note the two cases differ in exactly one crossing (row 4, `H` vs `I`), and the
answers differ — so the solution must use the over/under information
(crossing signs), not just the unsigned diagram. The first case is a trefoil;
the second is the unknot.

## Extra tests

- A plain straight string must say `straightened`.
- A diagram with a single kink/twist in an otherwise straight string must say
  `straightened` — a Reidemeister I kink does not knot.

Limits: 10 s, up to 80 cases, grids up to 120x120.
