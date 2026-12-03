// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach: exact line solving by counting DP (one forward/backward pass per
// line gives both the cells forced in every placement and the number of
// placements), propagation to a fixed point, line probing (try every
// placement of a low-placement line, propagate, keep the cells all
// surviving trials agree on), then depth-first search that
// branches over whole-line placements of the most constrained line (fewest
// placements), falling back to a single-cell branch on the most balanced
// cell of that line when the placement count is large. Deterministic:
// every budget is counted in work units (line analyses + placements
// enumerated), never in wall-clock time, so two runs write the same bytes.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt; MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories, as the kit's solvers do.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Counts are capped: only zero vs non-zero is exact, which is all the
// forced-cell logic needs; the capped totals are still good enough to rank
// lines and cells for branching.
const COUNT_CAP = 1000000;
// Branch over a line's placements only when there are at most this many.
const PLACEMENT_BRANCH_MAX = 128;
// Work units one probe() call may spend beyond its initial propagation.
const PROBE_WORK_CAP = 120000;
// A line is line-probed only when it has at most this many placements.
const LINE_PROBE_MAX = 64;
// Work units one probe() call may spend on line probing.
const LINE_PROBE_WORK_CAP = 60000;

// ---------------------------------------------------------------- puzzle --

/** Parse puzzle.txt: "<w> <h>", then one clue line per row, then per column. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ------------------------------------------------------------ line DP ------

/** Prefix counts of EMPTY cells, for O(1) "no empty in [a, b)" tests. */
function emptyPrefix(line) {
  const pref = new Int32Array(line.length + 1);
  for (let i = 0; i < line.length; i++) pref[i + 1] = pref[i] + (line[i] === EMPTY ? 1 : 0);
  return pref;
}

/**
 * One line solved exactly by boolean forward/backward DP: `out` gets the
 * cells every placement consistent with `clue` agrees on (FILLED, EMPTY or
 * UNKNOWN). Returns false when no placement fits (contradiction).
 * O(k * L); this is the hot path, so it allocates nothing per call beyond
 * its scratch arrays.
 */
function solveLine(line, clue, out, fwd, bwd, pref, filledBefore) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // The DP never writes fwd[j*W1] or bwd[j*W2+L]; the scratch is reused
  // across calls, so zero the whole region first (fresh zeros are what
  // those cells must hold).
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  const noEmpty = (a, b) => pref[b] - pref[a] === 0;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + (line[i] === EMPTY ? 1 : 0);
  // filledBefore[i]: a FILLED cell in [0, i).
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some placement leaves c empty.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // fillMark: difference array over placements of each block.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Number of placements of `clue` consistent with `line`, capped at
 * COUNT_CAP. O(k * L). Used only to rank lines for branching.
 */
function countLine(line, clue, fwd, bwd) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  fwd.fill(0, 0, (k + 1) * W1);
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);
  const pref = emptyPrefix(line);
  const noEmpty = (a, b) => pref[b] - pref[a] === 0;
  for (let i = 0; i <= L; i++) {
    let v = 1;
    for (let c = 0; c < i; c++) if (line[c] === FILLED) { v = 0; break; }
    fwd[i] = v;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W1 + s - 1];
      }
      fwd[j * W1 + i] = cap(v);
    }
  }
  return fwd[k * W1 + L];
}

/**
 * Analyse one line by counting DP: per-cell fill/empty placement counts
 * (capped) and the total. Only used when picking a single cell to branch
 * on, never in the hot path.
 */
function analyzeLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const fwd = new Float64Array((k + 1) * W);
  const bwd = new Float64Array((k + 1) * (L + 2));
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);
  const pref = emptyPrefix(line);
  const noEmpty = (a, b) => pref[b] - pref[a] === 0;
  for (let i = 0; i <= L; i++) {
    fwd[i] = i === 0 ? 1 : (line[i - 1] !== FILLED && fwd[i - 1] === 1 ? 1 : 0);
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W + s - 1];
      }
      fwd[j * W + i] = cap(v);
    }
  }
  const total = fwd[k * W + L];
  if (total === 0) return null;
  for (let i = L; i >= 0; i--) {
    bwd[k * (L + 2) + i] = i === L ? 1 : (line[i] !== FILLED && bwd[k * (L + 2) + i + 1] === 1 ? 1 : 0);
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[j * (L + 2) + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * (L + 2) + e];
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * (L + 2) + e + 1];
      }
      bwd[j * (L + 2) + i] = cap(v);
    }
  }
  const fillCount = new Float64Array(L);
  const emptyCount = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        emptyCount[c] += fwd[j * W + c] * bwd[j * (L + 2) + c + 1];
        if (emptyCount[c] > COUNT_CAP) { emptyCount[c] = COUNT_CAP; break; }
      }
    }
    if (line[c] !== EMPTY) {
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = c - len + 1; s <= c; s++) {
          if (s < 0 || s + len > L) continue;
          if (!noEmpty(s, s + len)) continue;
          const left = j === 0 ? fwd[s] : (s >= 1 && line[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0);
          if (left === 0) continue;
          const e = s + len;
          const right = j === k - 1 ? bwd[k * (L + 2) + e] : (e < L && line[e] !== FILLED ? bwd[(j + 1) * (L + 2) + e + 1] : 0);
          fillCount[c] += left * right;
          if (fillCount[c] > COUNT_CAP) { fillCount[c] = COUNT_CAP; break; }
        }
        if (fillCount[c] >= COUNT_CAP) break;
      }
    }
  }
  return { fillCount, emptyCount, total };
}

/** Enumerate a line's placements (as filled-cell index arrays), up to `cap`. */
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L);
  const rec = (j, from) => {
    if (out.length >= cap) return;
    if (j === k) {
      // Every cell from the separator after the last block on must be empty.
      for (let c = Math.max(from - 1, 0); c < L; c++) if (line[c] === FILLED) return;
      out.push(Array.from(cur));
      return;
    }
    const len = clue[j];
    // Remaining blocks need at least this much room after this one.
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    for (let s = from; s + len + rest <= L; s++) {
      if (s > from && line[s - 1] === FILLED) break;
      let ok = true;
      for (let c = s; c < s + len; c++) if (line[c] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      // The cell right after the block is its separator: a FILLED cell
      // there rules this start out, but a later start may still cover
      // that cell, so skip, never break.
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let c = s; c < s + len; c++) cur[c] = 1;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = 0;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------ propagation --

/**
 * Propagate a grid to a fixed point. `grid` is changed in place, and the
 * dirty arrays are consumed. Only dirty lines are analysed.
 * Returns 'solved' | 'stuck' | 'contradiction'. `state.work` counts analyses.
 */
function propagate(puzzle, grid, state, rowDirty, colDirty) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const maxK = Math.max(...rows.map((r) => r.length), ...cols.map((c) => c.length));
  const maxL = Math.max(W, H);
  const fwd = new Uint8Array((maxK + 1) * (maxL + 1));
  const bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const pref = new Int32Array(maxL + 1);
  const filledBefore = new Int32Array(maxL + 1);
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++state.work > state.budget) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut, fwd, bwd, pref, filledBefore)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++state.work > state.budget) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut, fwd, bwd, pref, filledBefore)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

/** One trial: `grid` copied, `cell` set to `value`, propagated from that cell. */
function trial(puzzle, grid, cell, value, state) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  rowDirty[(cell / W) | 0] = 1;
  colDirty[cell % W] = 1;
  const status = propagate(puzzle, g, state, rowDirty, colDirty);
  return { grid: g, status };
}

/** One line-placement trial: `grid` copied, the line set to `pattern`, propagated. */
function lineTrial(puzzle, grid, isRow, index, pattern, state) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  for (let c = 0; c < pattern.length; c++) {
    g[isRow ? index * W + c : c * W + index] = pattern[c] ? FILLED : EMPTY;
  }
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (isRow) {
    rowDirty[index] = 1;
    for (let x = 0; x < W; x++) colDirty[x] = 1;
  } else {
    colDirty[index] = 1;
    for (let y = 0; y < H; y++) rowDirty[y] = 1;
  }
  const status = propagate(puzzle, g, state, rowDirty, colDirty);
  return { grid: g, status };
}

/**
 * Line probing (the "fully probing" step of pbnsolve/LalaFrogKK, at line
 * level): for each line with few placements, try every placement,
 * propagate each trial, and set the cells every surviving trial agrees
 * on; a placement whose trial contradicts is eliminated. Repeats until
 * a pass moves nothing or the line-probe work cap is hit. Returns
 * 'solved' | 'stuck' | 'contradiction'. `grid` is changed in place.
 */
function probeLines(puzzle, grid, state) {
  const { width: W, height: H, rows, cols } = puzzle;
  const maxK = Math.max(...rows.map((r) => r.length), ...cols.map((c) => c.length));
  const maxL = Math.max(W, H);
  const fwd = new Float64Array((maxK + 1) * (maxL + 1));
  const bwd = new Float64Array((maxK + 1) * (maxL + 2));
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const startWork = state.work;
  for (;;) {
    if (state.work - startWork > LINE_PROBE_WORK_CAP) return 'stuck';
    const cands = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) n++; }
      if (n === 0) continue;
      if (++state.work > state.budget) return 'stuck';
      const total = countLine(rowBuf, rows[y], fwd, bwd);
      if (total >= 2 && total <= LINE_PROBE_MAX) {
        cands.push({ isRow: true, index: y, total, line: rowBuf.slice(), clue: rows[y] });
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) n++; }
      if (n === 0) continue;
      if (++state.work > state.budget) return 'stuck';
      const total = countLine(colBuf, cols[x], fwd, bwd);
      if (total >= 2 && total <= LINE_PROBE_MAX) {
        cands.push({ isRow: false, index: x, total, line: colBuf.slice(), clue: cols[x] });
      }
    }
    if (cands.length === 0) return 'stuck';
    cands.sort((a, b) => a.total - b.total);
    let changed = false;
    for (const cand of cands.slice(0, 6)) {
      if (state.work - startWork > LINE_PROBE_WORK_CAP) return 'stuck';
      if (state.work > state.budget) return 'stuck';
      const placements = enumeratePlacements(cand.line, cand.clue, LINE_PROBE_MAX + 1);
      const survivors = [];
      for (const p of placements) {
        const t = lineTrial(puzzle, grid, cand.isRow, cand.index, p, state);
        if (t.status === 'solved') { grid.set(t.grid); return 'solved'; }
        if (t.status === 'contradiction') continue;
        if (state.work > state.budget) return 'stuck';
        survivors.push(t.grid);
      }
      if (survivors.length === 0) return 'contradiction';
      for (let c = 0; c < cand.line.length; c++) {
        const cell = cand.isRow ? cand.index * W + c : c * W + cand.index;
        if (grid[cell] !== UNKNOWN) continue;
        const v = survivors[0][cell];
        if (v === UNKNOWN) continue;
        let agree = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][cell] !== v) { agree = false; break; }
        }
        if (agree) { grid[cell] = v; changed = true; }
      }
    }
    if (!changed) return 'stuck';
    const status = propagate(puzzle, grid, state, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (status !== 'stuck') return status;
  }
}

/**
 * Probing on `grid` (changed in place): propagate, then try every unknown
 * cell both ways; a value that contradicts is ruled out, the cells both
 * trials agree on are set, and it repeats until a full pass moves nothing
 * or the probe work cap is hit. This is the deduction that makes the
 * search tractable on the large puzzles: line solving alone leaves
 * thousands of cells unknown, and one cell's trial often cascades.
 */
function probe(puzzle, grid, state, depth) {
  const { width: W, height: H } = puzzle;
  let status = propagate(puzzle, grid, state, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  if (status !== 'stuck' || state.work > state.budget) return status;
  // Line probing is strong but expensive: run it only at the search root,
  // where it can crack the puzzle open; deeper nodes rely on propagation
  // plus placement branching, or the probe caps eat the whole budget.
  if (depth === 0) {
    status = probeLines(puzzle, grid, state);
    if (status !== 'stuck' || state.work > state.budget) return status;
  }
  // Single-cell probing: expensive on a wide-open grid, but it is the
  // engine that cracks the mid-size puzzles. Run it at the root and one
  // level down only; deeper nodes get propagation plus placement
  // branching, or the probe caps eat the whole budget in a few nodes.
  if (depth >= 2) return 'stuck';
  const probeStart = state.work;
  // Deeper nodes get a smaller probe cap.
  const probeCap = depth === 0 ? PROBE_WORK_CAP : 30000;
  for (let moved = true; moved; ) {
    moved = false;
    if (state.work - probeStart > probeCap) return 'stuck';
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (state.work - probeStart > probeCap) return 'stuck';
      const a = trial(puzzle, grid, cell, FILLED, state);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(puzzle, grid, cell, EMPTY, state);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (state.work > state.budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        const rowDirty = new Uint8Array(H);
        const colDirty = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            rowDirty[(i / W) | 0] = 1;
            colDirty[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid, state, rowDirty, colDirty);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

function pickBranchLine(puzzle, grid, state) {
  const { width: W, height: H, rows, cols } = puzzle;
  const counts = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) counts.push({ isRow: true, index: y, n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) counts.push({ isRow: false, index: x, n });
  }
  if (counts.length === 0) return null;
  counts.sort((a, b) => a.n - b.n);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const maxK = Math.max(...rows.map((r) => r.length), ...cols.map((c) => c.length));
  const maxL = Math.max(W, H);
  const fwd = new Float64Array((maxK + 1) * (maxL + 1));
  const bwd = new Float64Array((maxK + 1) * (maxL + 2));
  let best = null;
  for (const ln of counts.slice(0, 12)) {
    let buf;
    let clue;
    if (ln.isRow) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[ln.index * W + x];
      buf = rowBuf;
      clue = rows[ln.index];
    } else {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + ln.index];
      buf = colBuf;
      clue = cols[ln.index];
    }
    if (++state.work > state.budget) return 'over';
    const total = countLine(buf, clue, fwd, bwd);
    if (total === 0) return 'contradiction';
    if (best === null || total < best.total) {
      best = { isRow: ln.isRow, index: ln.index, total, line: buf.slice(), unknown: ln.n };
      if (total <= 2) return best;
    }
  }
  return best;
}

/** Write a placement pattern (0/1 per cell of the line) into a grid copy. */
function applyPlacement(grid, puzzle, branch, pattern) {
  const { width: W } = puzzle;
  const g = grid.slice();
  for (let c = 0; c < branch.line.length; c++) {
    const cell = branch.isRow ? branch.index * W + c : c * W + branch.index;
    g[cell] = pattern[c] ? FILLED : EMPTY;
  }
  return g;
}

function freshState(puzzle, budget) {
  return { budget, work: 0 };
}

/**
 * Depth-first search for one solution. Returns the solved grid, or null.
 * `state.budget` is a hard cap on work units, so the search always ends.
 * Each node is settled by probing (line solving plus both-ways trials),
 * then branches over whole-line placements of the most constrained line,
 * or over a single balanced cell when that line has too many placements.
 */
function search(puzzle, budget) {
  const state = freshState(puzzle, budget);
  const visit = (grid, depth) => {
    const status = probe(puzzle, grid, state, depth);
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    if (state.work > state.budget) return null;
    const branch = pickBranchLine(puzzle, grid, state);
    if (branch === null) return grid; // no unknown left
    if (branch === 'over' || branch === 'contradiction') return null;
    if (branch.total <= PLACEMENT_BRANCH_MAX) {
      const clue = branch.isRow ? puzzle.rows[branch.index] : puzzle.cols[branch.index];
      const placements = enumeratePlacements(branch.line, clue, PLACEMENT_BRANCH_MAX + 1);
      state.work += placements.length;
      for (const p of placements) {
        const sol = visit(applyPlacement(grid, puzzle, branch, p), depth + 1);
        if (sol !== null) return sol;
        if (state.work > state.budget) return null;
      }
      return null;
    }
    // Too many placements: branch on the most balanced unknown cell of the
    // line (fill share closest to one half), majority value first.
    const a = analyzeLine(branch.line, branch.isRow ? puzzle.rows[branch.index] : puzzle.cols[branch.index]);
    if (a === null) return null;
    let cell = -1;
    let bestScore = Infinity;
    let bestValue = FILLED;
    for (let c = 0; c < branch.line.length; c++) {
      if (branch.line[c] !== UNKNOWN) continue;
      const tot = a.fillCount[c] + a.emptyCount[c];
      if (tot === 0) continue;
      const share = a.fillCount[c] / tot;
      const score = Math.abs(share - 0.5);
      if (score < bestScore) {
        bestScore = score;
        cell = c;
        bestValue = share >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    const { width: W } = puzzle;
    for (const v of [bestValue, bestValue === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      const idx = branch.isRow ? branch.index * W + cell : cell * W + branch.index;
      g[idx] = v;
      const sol = visit(g, depth + 1);
      if (sol !== null) return sol;
      if (state.work > state.budget) return null;
    }
    return null;
  };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const sol = visit(grid, 0);
  return { solution: sol, work: state.work };
}

// ------------------------------------------------------------------ main ---

/** A puzzle's work budget from its size alone (deterministic). */
function puzzleBudget(puzzle, totalBudget, totalCells, cellsLeft) {
  // At least 4,000 units, the rest shared in proportion to cells left.
  const share = Math.floor((totalBudget * puzzle.width * puzzle.height) / totalCells);
  return Math.max(4000, share);
}

function solvePuzzle(puzzle, budget) {
  const { solution, work } = search(puzzle, budget);
  const grid = solution ?? new Int8Array(puzzle.width * puzzle.height);
  return { grid, solved: solution !== null, work };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Total work budget for the whole set, split by size with rollover of
  // whatever earlier puzzles did not use. 1,000,000 units runs the practice
  // set in ~25 s on this machine, inside the 60 s wall.
  const TOTAL_BUDGET = 1000000;
  const puzzles = ids.map((id) => ({
    id,
    puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  const totalCells = puzzles.reduce((s, p) => s + p.puzzle.width * p.puzzle.height, 0);
  let remaining = TOTAL_BUDGET;
  let cellsLeft = totalCells;
  for (const { id, puzzle } of puzzles) {
    const cells = puzzle.width * puzzle.height;
    const budget = Math.min(remaining, puzzleBudget(puzzle, remaining, totalCells, cellsLeft));
    const { grid, solved, work } = solvePuzzle(puzzle, budget);
    remaining -= work;
    cellsLeft -= cells;
    const out = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
    if (process.env.MAKEFUN_DEBUG) {
      console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${work} remaining=${remaining}`);
    }
  }
}

main();
