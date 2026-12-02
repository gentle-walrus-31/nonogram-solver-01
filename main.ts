// Nonogram solver — make.fun bounty nonogram-solver-01-run-20261202.
// Own implementation, written from scratch for this entry.
//
// Approach (small puzzles, <=2500 cells): exact DP line solving to a
// fixed point (forward/backward placement tables, forced cells from the
// intersection of all feasible placements), placement probing (try every
// feasible placement of the most constrained line, discard the
// contradicting ones, intersect the survivors), cell probing (a full pass
// over every unknown cell, each tried both ways), then depth-first search
// branching on a single cell (the first unknown cell of the most
// constrained line), probing at every node.
//
// Approach (big puzzles, >2500 cells: the 60-70 grids): belief
// propagation + decimation, then a capped exact DFS finish. After exact
// propagation ~99.9% of cells are unknown and every line has >10,000
// feasible placements, so exact DFS cannot finish. BP estimates each
// cell's marginal by passing messages between row/column clue factors
// and cell variables; the factor->variable message divides out the
// cell's own cavity odds (without that, BP self-reinforces and its
// confident cells are ~23% wrong; with the fix, 0 wrong among confident
// cells on the solvable practice puzzles). Decimation sets the most
// confident cells (strength > 0.95, top 30 per round), propagates, and
// repeats with warm-started messages; a capped exact DFS finishes the
// small remainder. Any grid satisfying every clue counts, so the search
// returns the first solution it finds.
//
// Determinism: every budget is counted work (line solves), never wall
// time; iteration order is fixed; no clock, no randomness, no
// environment-dependent choices. Two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction';
type LineKind = 'row' | 'col';

interface CheapLine {
  kind: LineKind;
  index: number;
  unknowns: number;
  firstCell: number;
}

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  work: number;
  workLimit: number;
  nodes: number;
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  prefE: Int32Array;
  prefF: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  changed: Int32Array;
  changedN: number;
  cnt: Float64Array;

  constructor(width: number, height: number, rowClues: number[][], colClues: number[][]) {
    this.W = width;
    this.H = height;
    this.rows = rowClues;
    this.cols = colClues;
    this.grid = new Int8Array(width * height);
    this.work = 0; // counted line solves (deterministic budget unit)
    this.workLimit = Infinity;
    this.nodes = 0; // DFS nodes visited
    // Scratch, allocated once and reused.
    const maxL = Math.max(width, height);
    let maxK = 0;
    for (const c of [...rowClues, ...colClues]) if (c.length > maxK) maxK = c.length;
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.prefE = new Int32Array(maxL + 1);
    this.prefF = new Int32Array(maxL + 1);
    this.lineBuf = new Int8Array(maxL);
    this.outBuf = new Int8Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.changed = new Int32Array(maxL); // indices changed by the last line solve
    this.changedN = 0;
    this.cnt = new Float64Array((maxK + 1) * (maxL + 1)); // placement-count DP
  }

  // Solve one line exactly. `line` (len L) holds current states, `clue` the
  // block lengths. Writes the forced states into `out` (UNKNOWN where the
  // line does not decide). Returns false when no placement fits.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    this.work++;
    const L = line.length;
    const k = clue.length;
    const { prefE, prefF, fwd, bwd } = this;
    // The DP tables are reused across calls: clear them first, because the
    // recurrences below only write fwd[j][i] for i >= 1 and bwd[j][i] for
    // i < L, while the boundary cells fwd[j][0] and bwd[j][L] are read.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
    const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
    const W1 = L + 1;
    // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some placement leaves c empty.
    this.canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    // fillMark: difference array of the block intervals over all placements
    // consistent with the line; a cell is fillable iff it lies in some one.
    this.fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Solve row y of `grid`. Returns 'ok' | 'changed' | 'contradiction'.
  // Changed cell indices land in this.changed[0..changedN).
  solveRow(grid: Int8Array, y: number): 'ok' | 'changed' | 'contradiction' {
    const W = this.W;
    let unk = 0;
    for (let x = 0; x < W; x++) {
      this.lineBuf[x] = grid[y * W + x];
      if (this.lineBuf[x] === UNKNOWN) unk++;
    }
    if (unk === 0) { this.changedN = 0; return 'ok'; }
    const line = this.lineBuf.subarray(0, W);
    if (!this.solveLine(line, this.rows[y], this.outBuf)) return 'contradiction';
    this.changedN = 0;
    for (let x = 0; x < W; x++) {
      const v = this.outBuf[x];
      if (v !== UNKNOWN && v !== grid[y * W + x]) {
        grid[y * W + x] = v;
        this.changed[this.changedN++] = x;
      }
    }
    return this.changedN > 0 ? 'changed' : 'ok';
  }

  // Solve column x of `grid`. Same contract as solveRow.
  solveCol(grid: Int8Array, x: number): 'ok' | 'changed' | 'contradiction' {
    const { W, H } = this;
    let unk = 0;
    for (let y = 0; y < H; y++) {
      this.lineBuf[y] = grid[y * W + x];
      if (this.lineBuf[y] === UNKNOWN) unk++;
    }
    if (unk === 0) { this.changedN = 0; return 'ok'; }
    const line = this.lineBuf.subarray(0, H);
    if (!this.solveLine(line, this.cols[x], this.outBuf)) return 'contradiction';
    this.changedN = 0;
    for (let y = 0; y < H; y++) {
      const v = this.outBuf[y];
      if (v !== UNKNOWN && v !== grid[y * W + x]) {
        grid[y * W + x] = v;
        this.changed[this.changedN++] = y;
      }
    }
    return this.changedN > 0 ? 'changed' : 'ok';
  }

  // Propagate to a fixed point. dirtyR/dirtyC are Uint8Array flags (1 = solve
  // this line). Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): Status {
    const { W, H } = this;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        const r = this.solveRow(grid, y);
        if (r === 'contradiction') return 'contradiction';
        if (r === 'changed') {
          more = true;
          for (let i = 0; i < this.changedN; i++) dirtyC[this.changed[i]] = 1;
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        const r = this.solveCol(grid, x);
        if (r === 'contradiction') return 'contradiction';
        if (r === 'changed') {
          more = true;
          for (let i = 0; i < this.changedN; i++) dirtyR[this.changed[i]] = 1;
        }
      }
      if (this.work > this.workLimit) return 'stuck';
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array | number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), this.rows[y])) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), this.cols[x])) return false;
    }
    return true;
  }

  // Enumerate all placements of a line (block start positions) consistent
  // with its current states. Returns null when more than `cap` placements.
  enumerate(line: Int8Array, clue: number[], cap: number): number[][] | null {
    const L = line.length;
    const k = clue.length;
    const { prefE, prefF } = this;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
    const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
    const out: number[][] = [];
    const starts = new Int32Array(k);
    const dfs = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // No blocks left: the tail [pos, L) must hold no FILLED cell.
        // pos can be L + 1 when the last block ends exactly at L; the tail
        // is then empty, so the placement counts. (noFilled(pos, L) with
        // pos > L would read prefF out of bounds and wrongly reject it.)
        if (pos > L || noFilled(pos, L)) out.push(Array.from(starts));
        return;
      }
      // The cell right before this block (the separator after the previous
      // block) must be empty-able; a FILLED separator kills this branch.
      if (j > 0 && line[pos - 1] === FILLED) return;
      const len = clue[j];
      let minTail = 0;
      for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
      const last = L - len - minTail;
      for (let s = pos; s <= last; s++) {
        if (!noEmpty(s, s + len)) continue;
        // A FILLED cell in the gap [pos, s) must be covered by this block,
        // so no start past it can work.
        if (!noFilled(pos, s)) break;
        starts[j] = s;
        dfs(j + 1, s + len + 1);
        if (out.length >= cap) return;
      }
    };
    dfs(0, 0);
    return out.length >= cap ? null : out;
  }

  // Apply one placement to a row of `grid` (blocks FILLED, gaps EMPTY).
  // Returns the list of x indices that changed from UNKNOWN.
  applyRowPlacement(grid: Int8Array, y: number, clue: number[], starts: number[]): number[] {
    const W = this.W;
    const changed: number[] = [];
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        grid[y * W + x] = EMPTY;
        changed.push(x);
      }
    }
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j];
      for (let c = 0; c < clue[j]; c++) {
        const x = s + c;
        if (grid[y * W + x] === EMPTY) grid[y * W + x] = FILLED;
      }
    }
    return changed;
  }

  applyColPlacement(grid: Int8Array, x: number, clue: number[], starts: number[]): number[] {
    const { W, H } = this;
    const changed: number[] = [];
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        grid[y * W + x] = EMPTY;
        changed.push(y);
      }
    }
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j];
      for (let c = 0; c < clue[j]; c++) {
        const y = s + c;
        if (grid[y * W + x] === EMPTY) grid[y * W + x] = FILLED;
      }
    }
    return changed;
  }

  // Count the placements of a line consistent with its current states,
  // saturating at cap + 1 (only the exact count up to cap matters).
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const { prefE, prefF, cnt } = this;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
    const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
    const W1 = L + 1;
    const lim = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > lim ? lim : v;
      }
    }
    return cnt[k * W1 + L];
  }

  // Dirty flags for exactly the rows/columns holding `cells`.
  dirtyFor(cells: number[]): { dr: Uint8Array; dc: Uint8Array } {
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    for (const i of cells) {
      dr[(i / this.W) | 0] = 1;
      dc[i % this.W] = 1;
    }
    return { dr, dc };
  }

  // Propagate only from the cells in `cells` (their rows and columns).
  propagateFrom(grid: Int8Array, cells: number[]): Status {
    const { dr, dc } = this.dirtyFor(cells);
    return this.propagate(grid, dr, dc);
  }

  // One trial: copy `grid`, set `cell` to `value`, propagate from that
  // cell's row and column only. Returns {grid, status}.
  trialCell(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const { W, H } = this;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const st = this.propagate(g, dr, dc);
    return { grid: g, status: st };
  }

  // The line (row or column) with the fewest unknown cells — one cheap
  // O(W*H) scan, no placement counting. Returns
  // {kind, index, unknowns, firstCell} or null when the grid is full.
  // `firstCell` is the branch cell: the first unknown cell of that line.
  pickLineCheap(grid: Int8Array): CheapLine | null {
    const { W, H } = this;
    let best: CheapLine | null = null;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; best = { kind: 'row', index: y, unknowns: n, firstCell: first }; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; best = { kind: 'col', index: x, unknowns: n, firstCell: first }; }
    }
    return best;
  }

  // Cell-level probing: a full pass over every unknown cell (in grid
  // order), each tried both ways; a contradicting value is ruled out, and
  // the cells both trials agree on are set. Either trial reaching a full
  // verified solution returns it at once. Returns
  // 'solved' | 'contradiction' | 'moved' | 'stuck'.
  probeCellsAll(grid: Int8Array): Status | 'moved' {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = this.trialCell(grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = this.trialCell(grid, cell, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (this.work > this.workLimit) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        const changedCells: number[] = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changedCells.push(i);
          }
        }
        if (changedCells.length > 0) {
          const st = this.propagateFrom(grid, changedCells);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
      if (this.work > this.workLimit) return 'stuck';
    }
    return moved ? 'moved' : 'stuck';
  }

  // Probing: on the cheapest-picked line, placement probing when it has
  // few placements (counted for that line only), then cell probing.
  // Loops while a round moves a cell. Returns
  // 'solved' | 'stuck' | 'contradiction'. Mutates `grid`.
  probe(grid: Int8Array, budget: number): Status {
    const { W, H } = this;
    const limit = this.work + budget;
    const buf = new Int8Array(Math.max(W, H));
    for (;;) {
      const line = this.pickLineCheap(grid);
      if (line === null) return 'stuck';
      // Placement probing on this one line, if it has few placements.
      if (line.kind === 'row') {
        for (let x = 0; x < W; x++) buf[x] = grid[line.index * W + x];
      } else {
        for (let y = 0; y < H; y++) buf[y] = grid[y * W + line.index];
      }
      const clue = line.kind === 'row' ? this.rows[line.index] : this.cols[line.index];
      const n = this.countPlacements(buf.subarray(0, line.kind === 'row' ? W : H), clue, 64);
      if (n >= 2 && n <= 64) {
        const placements = this.enumerate(buf.subarray(0, line.kind === 'row' ? W : H), clue, 65);
        if (placements !== null) {
          const survivors: Int8Array[] = [];
          for (const starts of placements) {
            const g = grid.slice();
            const dr = new Uint8Array(H);
            const dc = new Uint8Array(W);
            if (line.kind === 'row') {
              const ch = this.applyRowPlacement(g, line.index, clue, starts);
              dr[line.index] = 1;
              for (const x of ch) dc[x] = 1;
            } else {
              const ch = this.applyColPlacement(g, line.index, clue, starts);
              dc[line.index] = 1;
              for (const y of ch) dr[y] = 1;
            }
            const st = this.propagate(g, dr, dc);
            if (st === 'solved') { grid.set(g); return 'solved'; }
            if (st === 'stuck') survivors.push(g);
            if (this.work > limit || this.work > this.workLimit) return 'stuck';
          }
          if (survivors.length === 0) return 'contradiction';
          if (survivors.length === 1) {
            // The single survivor is already propagated to a fixed point.
            grid.set(survivors[0]);
            if (this.work > limit) return 'stuck';
            continue;
          }
          // Intersect survivors: cells equal in all of them become forced.
          const changedCells: number[] = [];
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] !== UNKNOWN) continue;
            const v = survivors[0][i];
            if (v === UNKNOWN) continue;
            let all = true;
            for (let s = 1; s < survivors.length; s++) {
              if (survivors[s][i] !== v) { all = false; break; }
            }
            if (all) { grid[i] = v; changedCells.push(i); }
          }
          if (changedCells.length > 0) {
            const st = this.propagateFrom(grid, changedCells);
            if (st !== 'stuck') return st;
            if (this.work > limit) return 'stuck';
            continue;
          }
          // Placement probing moved nothing: fall through to cell probing.
        }
      }
      const r = this.probeCellsAll(grid);
      if (r === 'moved') {
        if (this.work > limit) return 'stuck';
        continue;
      }
      return r === 'stuck' ? 'stuck' : r;
    }
  }

  // Probe budget by DFS depth: generous at the root (where probing prunes
  // the whole tree), shrinking deeper. Work units, not wall time.
  probeBudgetAt(depth: number): number {
    return Math.max(20000, 300000 >> depth);
  }

  // Full solve: propagate, then DFS (which probes at every node).
  solve(): { status: Status | 'budget'; grid: Int8Array } {
    const { W, H } = this;
    const grid = this.grid;
    const st = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st !== 'stuck') return { status: st, grid };
    // The grid is at a fixed point: DFS starts with no dirty lines.
    const found = this.dfs(grid, new Uint8Array(H), new Uint8Array(W), 0);
    if (found) return { status: 'solved', grid: found };
    return { status: this.work > this.workLimit ? 'budget' : 'contradiction', grid };
  }

  // Depth-first search: settle the node by probing, then branch on a
  // single cell (the first unknown cell of the most constrained line).
  // Propagates only from the changed lines.
  dfs(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array, depth: number): Int8Array | null {
    const { W, H } = this;
    this.nodes = (this.nodes ?? 0) + 1;
    const st = this.propagate(grid, dirtyR, dirtyC);
    if (st === 'solved') return grid;
    if (st !== 'stuck' || this.work > this.workLimit) return null;
    const pr = this.probe(grid, this.probeBudgetAt(depth));
    if (pr === 'solved') return grid;
    if (pr !== 'stuck' || this.work > this.workLimit) return null;
    const line = this.pickLineCheap(grid);
    if (line === null) return null;
    const cell = line.firstCell;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      const r = this.dfs(g, dr, dc, depth + 1);
      if (r) return r;
      if (this.work > this.workLimit) return null;
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Belief propagation (BP) + decimation for the big puzzles (60-70 a side).
//
// Why: after exact propagation ~99.9% of cells are unknown and every line
// has >10,000 feasible placements, so exact DFS cannot finish. BP estimates
// each cell's marginal (probability it is filled) by passing messages
// between row/column clue factors and cell variables. The factor->variable
// message divides out the cell's own cavity odds — without that, BP
// self-reinforces and is overconfident and wrong (the one-shot beliefs
// then have ~23% of confident cells wrong; with the fix, 0 wrong among
// confident cells on the solvable practice puzzles). Decimation sets the
// most confident cells, propagates, and repeats; a capped exact DFS
// finishes the small remainder. Verified on practice: i007, i009, i010
// solve (i008 does not, and is answered with its best-known grid).
//
// Determinism: fixed sweep counts, counted work, seeded-free (no RNG);
// warm-starting reuses the previous round's messages.

const NEG = -1e100;

function lse(a: number, b: number): number {
  if (a <= NEG / 2) return b;
  if (b <= NEG / 2) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

interface BPScratch {
  prefE: Int32Array;
  prefF: Int32Array;
  fwd: Float64Array;
  bwd: Float64Array;
  logOdds: Float64Array;
  logOddsPref: Float64Array;
}

function makeBPScratch(maxL: number, maxK: number): BPScratch {
  return {
    prefE: new Int32Array(maxL + 1),
    prefF: new Int32Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 1)),
    logOdds: new Float64Array(maxL),
    logOddsPref: new Float64Array(maxL + 1),
  };
}

// Weighted line marginals (log domain). `cav` is the cavity (the other
// direction's message) per cell. Returns the factor->variable message per
// cell, or null when the line is infeasible. The message divides out the
// cell's own cavity odds (see the note above).
function bpLineMarginals(line: Int8Array, clue: number[], cav: Float64Array, sc: BPScratch): Float64Array | null {
  const L = line.length;
  const k = clue.length;
  const marg = new Float64Array(L);
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return null;
      marg[i] = 0;
    }
    return marg;
  }
  const W1 = L + 1;
  const W2 = L + 1;
  const { prefE, prefF, fwd, bwd, logOdds, logOddsPref } = sc;
  logOddsPref[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    const c = Math.min(1 - 1e-6, Math.max(1e-6, cav[i]));
    logOdds[i] = Math.log(c) - Math.log(1 - c);
    logOddsPref[i + 1] = logOddsPref[i] + logOdds[i];
  }
  const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  fwd.fill(NEG);
  bwd.fill(NEG);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 0 : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let best = NEG;
      if (fwd[base + i - 1] > NEG / 2 && line[i - 1] !== FILLED) best = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let pre = NEG;
        if (j === 1) pre = fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) pre = fwd[prev + s - 1];
        if (pre > NEG / 2) best = lse(best, pre + (logOddsPref[i] - logOddsPref[s]));
      }
      fwd[base + i] = best;
    }
  }
  const total = fwd[k * W1 + L];
  if (total <= NEG / 2) return null;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 0 : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nxt = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let best = NEG;
      if (i < L && line[i] !== FILLED) best = bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        let suf = NEG;
        if (j === k - 1) suf = bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) suf = bwd[nxt + e + 1];
        if (suf > NEG / 2) best = lse(best, (logOddsPref[e] - logOddsPref[i]) + suf);
      }
      bwd[base + i] = best;
    }
  }
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) { marg[i] = 1; continue; }
    if (line[i] === EMPTY) { marg[i] = 0; continue; }
    let num = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const sMin = Math.max(0, i - len + 1);
      const sMax = Math.min(i, L - len);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + len;
        if (!noEmpty(s, e)) continue;
        const pre = j === 0 ? (noFilled(0, s) ? 0 : NEG) : (s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : NEG);
        if (pre <= NEG / 2) continue;
        const suf = j === k - 1 ? bwd[k * W2 + e] : (e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : NEG);
        if (suf <= NEG / 2) continue;
        num = lse(num, pre + (logOddsPref[e] - logOddsPref[s]) + suf);
      }
    }
    if (num <= NEG / 2) { marg[i] = 0; continue; }
    const pf = Math.exp(num - total);
    const oddsI = Math.exp(logOdds[i]);
    const wf = pf / oddsI;
    marg[i] = wf / (wf + (1 - pf));
  }
  return marg;
}

interface BPState {
  belief: Float64Array;
  rMsg: Float64Array;
  cMsg: Float64Array;
}

// Full BP on the (partial) grid. Returns null on infeasibility. `init`
// warm-starts the messages from a previous BP run on a similar grid.
function bpBeliefs(
  W: number, H: number, rows: number[][], cols: number[][], grid: Int8Array,
  sweeps: number, damp: number, sc: BPScratch, init: BPState | null,
): BPState | null {
  const maxL = Math.max(W, H);
  const buf = new Int8Array(maxL);
  const cav = new Float64Array(maxL);
  const rMsg = new Float64Array(W * H);
  const cMsg = new Float64Array(W * H);
  if (init) {
    rMsg.set(init.rMsg);
    cMsg.set(init.cMsg);
  } else {
    for (let y = 0; y < H; y++) {
      const d = rows[y].reduce((a, b) => a + b, 0) / W;
      for (let x = 0; x < W; x++) rMsg[y * W + x] = d;
    }
    for (let x = 0; x < W; x++) {
      const d = cols[x].reduce((a, b) => a + b, 0) / H;
      for (let y = 0; y < H; y++) cMsg[y * W + x] = d;
    }
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (grid[i] === FILLED) { rMsg[i] = 1; cMsg[i] = 1; }
    if (grid[i] === EMPTY) { rMsg[i] = 0; cMsg[i] = 0; }
  }
  const clamp01 = (v: number): number => Math.min(1 - 1e-9, Math.max(1e-9, v));
  for (let s = 0; s < sweeps; s++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]; cav[x] = cMsg[y * W + x]; }
      const m = bpLineMarginals(buf.subarray(0, W), rows[y], cav, sc);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        rMsg[i] = damp * m[x] + (1 - damp) * rMsg[i];
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]; cav[y] = rMsg[y * W + x]; }
      const m = bpLineMarginals(buf.subarray(0, H), cols[x], cav, sc);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        cMsg[i] = damp * m[y] + (1 - damp) * cMsg[i];
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) { belief[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const r = clamp01(rMsg[i]), c = clamp01(cMsg[i]);
    const odds = (r / (1 - r)) * (c / (1 - c));
    belief[i] = odds / (1 + odds);
  }
  return { belief, rMsg, cMsg };
}

// BP decimation + capped exact DFS finish for one big puzzle. Returns the
// solved grid (or the best-known grid) and the total counted work.
function solveBig(
  W: number, H: number, rows: number[][], cols: number[][], workLimit: number,
): { grid: Int8Array; work: number; solved: boolean } {
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...rows, ...cols]) if (c.length > maxK) maxK = c.length;
  const sc = makeBPScratch(maxL, maxK);
  const solver = new Solver(W, H, rows, cols);
  solver.workLimit = 100000000;
  const grid = new Int8Array(W * H);
  let bpWork = 0;
  let msg: BPState | null = null;
  const TH = 0.95;
  const TOPN = 30;
  // Cap rounds well above the practice maximum (31) to bound worst-case
  // wall time on a harder final-set draw.
  for (let round = 0; round < 50; round++) {
    const st = solver.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st === 'solved') return { grid, work: solver.work + bpWork, solved: true };
    if (st !== 'stuck') return { grid, work: solver.work + bpWork, solved: false };
    const sweeps = round === 0 ? 40 : 8;
    const bp = bpBeliefs(W, H, rows, cols, grid, sweeps, 0.5, sc, msg);
    bpWork += sweeps * (W + H);
    if (!bp) return { grid, work: solver.work + bpWork, solved: false };
    msg = bp;
    const cands: [number, number, number][] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = bp.belief[i];
      const s = Math.max(b, 1 - b);
      if (s > TH) cands.push([i, b, s]);
    }
    if (cands.length === 0) break;
    cands.sort((a, b) => b[2] - a[2]);
    for (const [i, b] of cands.slice(0, TOPN)) grid[i] = b > 0.5 ? FILLED : EMPTY;
    if (solver.work + bpWork > workLimit) break;
  }
  // Capped exact DFS finish from the decimated grid.
  const fin = new Solver(W, H, rows, cols);
  fin.grid.set(grid);
  fin.workLimit = Math.min(100000, Math.max(0, workLimit - solver.work - bpWork));
  const res = fin.solve();
  const work = solver.work + bpWork + fin.work;
  if (res.status === 'solved') return { grid: res.grid, work, solved: true };
  return { grid, work, solved: false };
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in the input directory.
//
// Budgets are counted work (line solves), never wall time, so the run is
// deterministic and finishes far inside the 60 s wall budget. Puzzles are
// solved smallest-first (the set is already ordered that way). Small puzzles
// (<=2500 cells) use the exact solver. Big puzzles (>2500 cells: the 60-70
// grids) use BP decimation + a capped exact DFS finish (solveBig), because
// the exact search cannot finish them. Each puzzle gets a cap by size and
// the whole set at most GLOBAL_WORK. A puzzle that exhausts its budget is
// answered with its best-known grid (unknown cells written '.'), which is
// a valid answer worth 0 points.
const GLOBAL_WORK = 1200000;

function perPuzzleWork(width: number, height: number): number {
  const cells = width * height;
  if (cells <= 1000) return 30000;
  if (cells <= 2500) return 250000;
  return 300000;
}

function readPuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let globalWork = 0;
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const remaining = GLOBAL_WORK - globalWork;
  if (remaining <= 0) {
    // Budget spent: answer with the empty grid (valid, 0 points).
    const rows = Array.from({ length: p.height }, () => '.'.repeat(p.width));
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    continue;
  }
  const cap = Math.min(perPuzzleWork(p.width, p.height), remaining);
  let resultGrid: Int8Array;
  if (p.width * p.height > 2500) {
    const big = solveBig(p.width, p.height, p.rows, p.cols, cap);
    globalWork += big.work;
    resultGrid = big.grid;
  } else {
    const solver = new Solver(p.width, p.height, p.rows, p.cols);
    solver.workLimit = cap;
    const result = solver.solve();
    globalWork += solver.work;
    resultGrid = result.grid;
  }
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += resultGrid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
