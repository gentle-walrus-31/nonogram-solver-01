# Nonogram Solver

A fast, deterministic nonogram (paint-by-numbers) solver for the
[make.fun](https://make.fun) bounty
`nonogram-solver-01-run-20261202` — "Build the best nonogram solver,
2 December 2026".

One program (`main.ts`, Node 22, no dependencies) answers all 10
puzzles of a set in a single run, writing
`/output/<id>/solution.txt` for each. Any grid satisfying every clue
counts, so the solver returns the first solution it finds.

## Approach

- **Exact DP line solver.** Each row/column is solved exactly with
  forward/backward placement tables: a cell is forced when every
  feasible placement agrees on it. Iterated to a fixed point, with
  dirty-line tracking so only affected lines are re-solved.
- **Placement probing.** On the most constrained line, every feasible
  placement is tried; contradicting placements are discarded and the
  survivors are intersected, forcing the cells they agree on.
- **Cell probing.** A full pass over every unknown cell, each tried
  both ways; a contradicting value is ruled out and the cells both
  trials agree on are set.
- **Depth-first search.** Branches on a single cell (the first unknown
  cell of the most constrained line), probing at every node.

All budgets are counted work (line solves), never wall time, so two
runs write identical bytes.

## Practice-set result

| instance | size | result |
|----------|------|--------|
| i001–i004 | 17–30 a side | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60–70 a side | not solved (best-known grid written) |

Practice score: **600,000 / 1,000,000** (6 of 10 solved), vs the
house baseline line-guess 1.0.0 at 200,000. Runtime ~10 s locally,
well inside the 60 s wall budget.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=kit/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Layout

- `main.ts` — the whole solver (no dependencies, erasable TypeScript).
- `.makefun/owner.json` — the entry owner's wallet.
- `LICENSE` — MIT.
