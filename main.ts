// main.ts — nonogram solver, written from scratch for nonogram-solver-01-run-20261202.
// Reads /input/<id>/puzzle.txt (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR), writes
// /output/<id>/solution.txt. Deterministic: no clock, no randomness, no env reads
// beyond the two input/output dirs. Stdlib only.
//
// Method: exact DP line solver (forward/backward tables, forced cells) +
// propagation to a fixed point + DPLL cell branching on the most balanced
// unknown cell of the most constrained line. Budgets are counted in search
// nodes, never in wall time.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type ClueList = number[][];

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: ClueList;
  cols: ClueList;
}

function parseClue(line: string): number[] {
  const parts = line.trim().split(/\s+/).map(Number);
  if (parts.length === 1 && parts[0] === 0) return [];
  return parts.filter((n) => n > 0);
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const [w, h] = lines[0]!.split(/\s+/).map(Number);
  const rows: ClueList = [];
  for (let r = 0; r < h!; r++) rows.push(parseClue(lines[1 + r]!));
  const cols: ClueList = [];
  for (let c = 0; c < w!; c++) cols.push(parseClue(lines[1 + h! + c]!));
  return { id, w: w!, h: h!, rows, cols };
}

// ---- exact DP tables for one line ---------------------------------------
// F[i][j]: blocks 0..i-1 placeable in cells [0,j), every filled-known cell in
// [0,j) covered, no block over an empty-known cell. B[i][j]: blocks i..k-1
// placeable in [j,n) under the same conditions. Both are (k+1) x (n+1),
// row-major, stride n+1.

interface LineTables {
  F: Uint8Array;
  B: Uint8Array;
  preE: Int32Array;
  n: number;
  k: number;
}

function lineTables(cells: Uint8Array, blocks: number[]): LineTables {
  const n = cells.length;
  const k = blocks.length;
  const stride = n + 1;
  const F = new Uint8Array((k + 1) * stride);
  const B = new Uint8Array((k + 1) * stride);
  const preE = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  const clean = (s: number, e: number): boolean => preE[e]! - preE[s]! === 0;

  // F[i][j]: first i blocks fit in [0,j), every filled-known cell in [0,j)
  // covered. Place term: block i-1 ends at j, gap cell j-b-1 not filled.
  F[0] = 1;
  for (let i = 0; i <= k; i++) {
    for (let j = 0; j <= n; j++) {
      if (i === 0 && j === 0) continue;
      let v = 0;
      if (j > 0 && cells[j - 1] !== FILLED && F[i * stride + j - 1]) v = 1;
      if (!v && i > 0) {
        const b = blocks[i - 1]!;
        if (j >= b && clean(j - b, j) && (j - b === 0 || cells[j - b - 1] !== FILLED)) {
          const pre = j - b === 0 ? 0 : j - b - 1;
          if (F[(i - 1) * stride + pre]) v = 1;
        }
      }
      F[i * stride + j] = v;
    }
  }

  // B[i][j]: blocks i..k-1 fit in [j,n). Place term: block i starts at j,
  // gap cell j+b not filled.
  B[k * stride + n] = 1;
  for (let i = k; i >= 0; i--) {
    for (let j = n; j >= 0; j--) {
      if (i === k && j === n) continue;
      let v = 0;
      if (j < n && cells[j] !== FILLED && B[i * stride + j + 1]) v = 1;
      if (!v && i < k) {
        const b = blocks[i]!;
        if (j + b <= n && clean(j, j + b) && (j + b === n || cells[j + b] !== FILLED)) {
          const after = j + b === n ? n : j + b + 1;
          if (B[(i + 1) * stride + after]) v = 1;
        }
      }
      B[i * stride + j] = v;
    }
  }
  return { F, B, preE, n, k };
}

// Solves one line exactly. Writes forced values into `out` (0 = not forced).
// Returns false on contradiction (no placement fits the known cells).
function lineSolve(cells: Uint8Array, blocks: number[], out: Uint8Array): boolean {
  const t = lineTables(cells, blocks);
  const { F, B, n, k } = t;
  const stride = n + 1;
  if (!F[k * stride + n]) return false;
  const clean = (s: number, e: number): boolean => t.preE[e]! - t.preE[s]! === 0;

  for (let c = 0; c < n; c++) {
    let canE = 0;
    let canF = 0;
    if (cells[c] !== FILLED) {
      for (let i = 0; i <= k; i++) {
        if (F[i * stride + c] && B[i * stride + c + 1]) {
          canE = 1;
          break;
        }
      }
    }
    if (cells[c] !== EMPTY) {
      outer: for (let i = 0; i < k; i++) {
        const b = blocks[i]!;
        const sMin = Math.max(0, c - b + 1);
        const sMax = Math.min(c, n - b);
        for (let s = sMin; s <= sMax; s++) {
          // Block i starts at s: blocks 0..i-1 fit before the gap cell s-1.
          if (s === 0 ? i !== 0 : !(F[i * stride + s - 1] && cells[s - 1] !== FILLED)) continue;
          if (!clean(s, s + b)) continue;
          const e = s + b;
          if (e !== n && cells[e] === FILLED) continue;
          if (!B[(i + 1) * stride + (e === n ? n : e + 1)]) continue;
          canF = 1;
          break outer;
        }
      }
    }
    if (!canE && !canF) return false;
    out[c] = canF && !canE ? FILLED : canE && !canF ? EMPTY : UNKNOWN;
  }
  return true;
}

// Counts the feasible placements of a line, capped at cap+1 (so a return of
// cap+1 means "more than cap"). Same transitions as the F table, counting.
function countPlacements(cells: Uint8Array, blocks: number[], cap: number): number {
  const n = cells.length;
  const k = blocks.length;
  const stride = n + 1;
  const preE = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  const clean = (s: number, e: number): boolean => preE[e]! - preE[s]! === 0;
  const C = new Float64Array((k + 1) * stride);
  C[0] = 1;
  for (let i = 0; i <= k; i++) {
    for (let j = 0; j <= n; j++) {
      if (i === 0 && j === 0) continue;
      let v = 0;
      if (j > 0 && cells[j - 1] !== FILLED) v += C[i * stride + j - 1]!;
      if (i > 0) {
        const b = blocks[i - 1]!;
        if (j >= b && clean(j - b, j) && (j - b === 0 || cells[j - b - 1] !== FILLED)) {
          const pre = j - b === 0 ? 0 : j - b - 1;
          v += C[(i - 1) * stride + pre]!;
        }
      }
      C[i * stride + j] = Math.min(cap + 1, v);
    }
  }
  return Math.min(cap + 1, C[k * stride + n]!);
}

// ---- placement enumeration ----------------------------------------------
// Enumerates placements of one line in deterministic order (block starts in
// increasing lexicographic order), calling `visit` with the starts array.
// Stops early when `visit` returns false, or after `limit` placements.
// Returns the number of placements visited.
function enumPlacements(
  cells: Uint8Array,
  blocks: number[],
  t: LineTables,
  limit: number,
  visit: (starts: Int32Array) => boolean,
): number {
  const { F, B, n, k } = t;
  const stride = n + 1;
  const clean = (s: number, e: number): boolean => t.preE[e]! - t.preE[s]! === 0;
  // minLen[i]: cells needed for blocks i..k-1 including mandatory gaps.
  const minLen = new Int32Array(k + 1);
  for (let i = k - 1; i >= 0; i--) minLen[i] = minLen[i + 1]! + blocks[i]! + 1;
  const starts = new Int32Array(k);
  let visited = 0;
  let stopped = false;

  const rec = (i: number, pos: number): void => {
    if (stopped) return;
    if (i === k) {
      visited++;
      if (!visit(starts)) stopped = true;
      return;
    }
    const b = blocks[i]!;
    const last = n - minLen[i]! + 1;
    for (let s = pos; s <= last; s++) {
      if (visited >= limit) return;
      // Block i starts at s: blocks 0..i-1 fit before the gap cell s-1.
      if (s === 0 ? i !== 0 : !(F[i * stride + s - 1] && cells[s - 1] !== FILLED)) continue;
      if (!clean(s, s + b)) continue;
      const e = s + b;
      if (e !== n && cells[e] === FILLED) continue;
      const after = e === n ? n : e + 1;
      if (!B[(i + 1) * stride + after]) continue;
      starts[i] = s;
      rec(i + 1, after);
      if (stopped || visited >= limit) return;
    }
  };
  rec(0, 0);
  return visited;
}

// ---- propagation + search ------------------------------------------------

interface SolveState {
  grid: Uint8Array; // UNKNOWN / FILLED / EMPTY, row-major
  w: number;
  h: number;
  rows: ClueList;
  cols: ClueList;
  unknown: number;
}

interface Ctx {
  nodes: number; // search nodes spent so far (work-counted budget)
  abortAt: number; // node count at which this puzzle gives up
  probes: number; // probe propagations spent so far (work-counted budget)
  probeAt: number; // probe count at which this puzzle stops probing
}

// Propagates forced cells to a fixed point using a dirty-line queue, seeded
// with the given lines (root: all lines; child: only the changed cell's row
// and column). Returns false on contradiction.
function propagate(st: SolveState, seedRows: number[], seedCols: number[]): boolean {
  const { w, h } = st;
  const q: number[] = [];
  const inQ = new Uint8Array(h + w);
  for (const r of seedRows) {
    q.push(r);
    inQ[r] = 1;
  }
  for (const c of seedCols) {
    q.push(h + c);
    inQ[h + c] = 1;
  }
  const lineCells = new Uint8Array(Math.max(w, h));
  const forced = new Uint8Array(Math.max(w, h));
  let head = 0;
  while (head < q.length) {
    const id = q[head++]!;
    inQ[id] = 0;
    if (id < h) {
      const r = id;
      for (let c = 0; c < w; c++) lineCells[c] = st.grid[r * w + c]!;
      if (!lineSolve(lineCells.subarray(0, w), st.rows[r]!, forced)) return false;
      for (let c = 0; c < w; c++) {
        const f = forced[c]!;
        if (f !== UNKNOWN && st.grid[r * w + c] === UNKNOWN) {
          st.grid[r * w + c] = f;
          st.unknown--;
          const cid = h + c;
          if (!inQ[cid]) {
            q.push(cid);
            inQ[cid] = 1;
          }
        }
      }
    } else {
      const c = id - h;
      for (let r = 0; r < h; r++) lineCells[r] = st.grid[r * w + c]!;
      if (!lineSolve(lineCells.subarray(0, h), st.cols[c]!, forced)) return false;
      for (let r = 0; r < h; r++) {
        const f = forced[r]!;
        if (f !== UNKNOWN && st.grid[r * w + c] === UNKNOWN) {
          st.grid[r * w + c] = f;
          st.unknown--;
          if (!inQ[r]) {
            q.push(r);
            inQ[r] = 1;
          }
        }
      }
    }
  }
  return true;
}

const COUNT_CAP = 129; // placements counted per line, capped (129 = "more than 128")
const ENUM_LIMIT = 512; // placements enumerated for the branch-cell heuristic
const PROBE_BUDGET_PER_PUZZLE = 20000;

// The most constrained line: fewest unknown cells (> 0). Rows win ties, then
// lowest index: deterministic.
function pickLine(st: SolveState): { isRow: boolean; idx: number; unk: number } | null {
  const { w, h } = st;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestUnk = Infinity;
  for (let r = 0; r < h; r++) {
    let unk = 0;
    for (let c = 0; c < w; c++) if (st.grid[r * w + c] === UNKNOWN) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < w; c++) {
    let unk = 0;
    for (let r = 0; r < h; r++) if (st.grid[r * w + c] === UNKNOWN) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestIdx === -1) return null;
  return { isRow: bestIsRow, idx: bestIdx, unk: bestUnk };
}

// One full-grid probing sweep (failed-literal detection over EVERY unknown
// cell, row-major): try both values of each unknown cell with full
// propagation. If one value contradicts, the cell is forced to the other
// value in the real grid (and the cascade is propagated immediately).
// Returns the number of cells forced, 0 if none, -1 if the grid itself is
// contradictory. The probe budget is work-counted (probe propagations),
// never wall-clock. Probing one line only was measured to be nearly useless
// on these puzzles (1 forced cell); the forceable cells are spread over the
// whole grid, so the sweep covers all of it.
function probeSweep(st: SolveState, ctx: Ctx): number {
  const { w, h } = st;
  let forced = 0;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const p = r * w + c;
      if (st.grid[p] !== UNKNOWN) continue;
      for (const val of [FILLED, EMPTY]) {
        if (ctx.probes >= ctx.probeAt) return forced;
        const trial: SolveState = {
          grid: st.grid.slice(),
          w,
          h,
          rows: st.rows,
          cols: st.cols,
          unknown: st.unknown,
        };
        trial.grid[p] = val;
        trial.unknown--;
        ctx.probes++;
        if (!propagate(trial, [r], [c])) {
          const forcedVal = val === FILLED ? EMPTY : FILLED;
          st.grid[p] = forcedVal;
          st.unknown--;
          forced++;
          if (!propagate(st, [r], [c])) return -1;
          break;
        }
      }
    }
  }
  return forced;
}

// Recursive search: propagate, then branch on ONE cell (DPLL). The branch
// cell is the most balanced unknown cell of the most constrained line
// (fewest unknown cells), judged by the share of that line's placements in
// which it is filled. Majority value tried first. Deterministic throughout.
function search(st: SolveState, ctx: Ctx, seedRows: number[], seedCols: number[]): boolean {
  ctx.nodes++;
  if (ctx.nodes > ctx.abortAt) return false;
  if (!propagate(st, seedRows, seedCols)) return false;
  // Probe to a fixed point first: forced cells found here cost no branching.
  for (;;) {
    const f = probeSweep(st, ctx);
    if (f < 0) return false;
    if (f === 0) break;
    if (st.unknown === 0) return true;
  }
  if (st.unknown === 0) return true;

  const picked = pickLine(st);
  if (!picked) return false;
  const { w, h } = st;
  const bestIsRow = picked.isRow;
  const bestIdx = picked.idx;

  const blocks = bestIsRow ? st.rows[bestIdx]! : st.cols[bestIdx]!;
  const len = bestIsRow ? w : h;
  const lineCells = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    lineCells[i] = bestIsRow ? st.grid[bestIdx * w + i]! : st.grid[i * w + bestIdx]!;
  }
  const t = lineTables(lineCells, blocks);
  if (countPlacements(lineCells, blocks, COUNT_CAP) === 0) return false;
  const filledCount = new Int32Array(len);
  const total = enumPlacements(lineCells, blocks, t, ENUM_LIMIT, (starts) => {
    for (let i = 0; i < blocks.length; i++) {
      for (let c = starts[i]!; c < starts[i]! + blocks[i]!; c++) filledCount[c]!++;
    }
    return true;
  });
  if (total === 0) return false;
  let cell = -1;
  let cellScore = Infinity;
  for (let i = 0; i < len; i++) {
    if (lineCells[i] !== UNKNOWN) continue;
    const score = Math.abs(2 * filledCount[i]! - total);
    if (score < cellScore) {
      cellScore = score;
      cell = i;
    }
  }
  if (cell === -1) return false;
  const firstVal = filledCount[cell]! * 2 >= total ? FILLED : EMPTY;
  const secondVal = firstVal === FILLED ? EMPTY : FILLED;
  for (const val of [firstVal, secondVal]) {
    if (ctx.nodes > ctx.abortAt) return false;
    const child: SolveState = {
      grid: st.grid.slice(),
      w,
      h,
      rows: st.rows,
      cols: st.cols,
      unknown: st.unknown,
    };
    const r = bestIsRow ? bestIdx : cell;
    const c = bestIsRow ? cell : bestIdx;
    child.grid[r * w + c] = val;
    child.unknown--;
    if (search(child, ctx, [r], [c])) {
      st.grid.set(child.grid);
      st.unknown = child.unknown;
      return true;
    }
  }
  return false;
}

// ---- driver ----------------------------------------------------------------

const PER_PUZZLE_NODES = 4000;
const GLOBAL_NODES = 15000;
const GLOBAL_PROBES = 50000;

function solvePuzzle(p: Puzzle, ctx: Ctx): { grid: Uint8Array; solved: boolean; nodes: number; probes: number } {
  const st: SolveState = {
    grid: new Uint8Array(p.w * p.h),
    w: p.w,
    h: p.h,
    rows: p.rows,
    cols: p.cols,
    unknown: p.w * p.h,
  };
  const before = ctx.nodes;
  const probesBefore = ctx.probes;
  // Per-puzzle caps, but also global caps: the 60 s wall covers all 10
  // puzzles, and the big grids burn any budget without solving, so the
  // global caps bound the total wall. Small puzzles run first (sorted ids)
  // and get what they need; the big ones share what is left.
  ctx.abortAt = Math.min(ctx.nodes + PER_PUZZLE_NODES, GLOBAL_NODES);
  ctx.probeAt = Math.min(ctx.probes + PROBE_BUDGET_PER_PUZZLE, GLOBAL_PROBES);
  const allRows = Array.from({ length: p.h }, (_, r) => r);
  const allCols = Array.from({ length: p.w }, (_, c) => c);
  const ok = search(st, ctx, allRows, allCols);
  return { grid: st.grid, solved: ok && st.unknown === 0, nodes: ctx.nodes - before, probes: ctx.probes - probesBefore };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ctx: Ctx = { nodes: 0, abortAt: GLOBAL_NODES, probes: 0, probeAt: Number.MAX_SAFE_INTEGER };
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    let text: string;
    try {
      text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const p = parsePuzzle(id, text);
    const r = solvePuzzle(p, ctx);
    const rows: string[] = [];
    for (let row = 0; row < p.h; row++) {
      let line = '';
      for (let c = 0; c < p.w; c++) {
        line += r.grid[row * p.w + c] === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
    process.stderr.write(`${id} ${p.w}x${p.h} solved=${r.solved ? 1 : 0} nodes=${r.nodes} probes=${r.probes}\n`);
  }
  process.stderr.write(`total nodes=${ctx.nodes} probes=${ctx.probes}\n`);
}

main();
