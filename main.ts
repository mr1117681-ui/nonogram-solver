// Nonogram solver: exact line solving (DP), incremental propagation, full
// probing at a stall, depth-first search. No clock, no randomness: two runs
// write identical bytes. Node budgets bound the work, never time, so a hard
// puzzle is abandoned instead of voiding the whole set (0 solved, 1 stalled,
// 2 contradiction).
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const PER = 2000, TOTAL = 8000;
let N = 0, LIM = TOTAL;
const F = new Int16Array(73), E = new Int16Array(73);
const P = new Uint8Array(73 * 73), S = new Uint8Array(73 * 73);
// Line solve: for each cell, whether it can be filled / empty in some
// placement of the clue agreeing with the known cells. Returns forced cells,
// or null when no placement fits. P/S are prefix/suffix DP tables; prefix
// sums make every stretch test O(1).
function line(cl, cs) {
  const n = cs.length, m = cl.length, W = m + 1;
  for (let i = 0; i < n; i++) {
    F[i + 1] = F[i] + (cs[i] !== 0 ? 1 : 0);
    E[i + 1] = E[i] + (cs[i] !== 1 ? 1 : 0);
  }
  P.fill(0, 0, (n + 1) * W); S.fill(0, 0, (n + 1) * W);
  P[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let b = 0; b <= m; b++) {
      if (E[i] - E[i - 1] === 1 && P[(i - 1) * W + b]) P[i * W + b] = 1;
      if (b > 0) {
        const l = cl[b - 1];
        if (i >= l && F[i] - F[i - l] === l) {
          if (i - l === 0) { if (b === 1) P[i * W + b] = 1; }
          else if (E[i - l] - E[i - l - 1] === 1 && P[(i - l - 1) * W + b - 1]) P[i * W + b] = 1;
        }
      }
    }
  }
  if (!P[n * W + m]) return null;
  S[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let b = 0; b <= m; b++) {
      if (E[i + 1] - E[i] === 1 && S[(i + 1) * W + b]) S[i * W + b] = 1;
      if (b < m) {
        const l = cl[b];
        if (i + l <= n && F[i + l] - F[i] === l) {
          if (i + l === n) { if (b === m - 1) S[i * W + b] = 1; }
          else if (E[i + l + 1] - E[i + l] === 1 && S[(i + l + 1) * W + b + 1]) S[i * W + b] = 1;
        }
      }
    }
  }
  const out = new Array(n).fill(-1);
  for (let j = 0; j < n; j++) {
    let cf = false, ce = false;
    for (let b = 0; b < m && !cf; b++) {
      const l = cl[b];
      for (let s = j - l + 1; s <= j; s++) {
        if (s < 0 || s + l > n || F[s + l] - F[s] !== l) continue;
        if ((s === 0 ? b === 0 : (E[s] - E[s - 1] === 1 && P[(s - 1) * W + b])) &&
            (s + l === n ? b === m - 1 : (E[s + l + 1] - E[s + l] === 1 && S[(s + l + 1) * W + b + 1]))) { cf = true; break; }
      }
    }
    for (let b = 0; b <= m; b++)
      if (P[j * W + b] && S[(j + 1) * W + b]) { ce = true; break; }
    if (!cf && !ce) return null;
    out[j] = cf && !ce ? 1 : ce && !cf ? 0 : cs[j];
  }
  return out;
}
// Solve one line read from g at base + k * stride. Returns -1 on
// contradiction, else cells newly set. A fully known line is checked by
// line() itself (null means mismatch).
function step(g, cl, base, stride, len, isRow, h, mark, ln) {
  let u = 0;
  for (let k = 0; k < len; k++) { ln[k] = g[base + k * stride]; if (ln[k] === -1) u++; }
  ln.length = len;
  if (u === 0) return line(cl, ln) === null ? -1 : 0;
  const s = line(cl, ln);
  if (s === null) return -1;
  let n = 0;
  for (let k = 0; k < len; k++)
    if (s[k] !== -1 && g[base + k * stride] === -1) { g[base + k * stride] = s[k]; n++; mark(isRow ? h + k : k); }
  return n;
}
// Incremental propagation: a stack of dirty lines (rows 0..h-1, columns
// h..h+w-1). seeds lists lines to start dirty; null means all.
function prop(g, w, h, R, C, seeds) {
  let unk = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
  const dR = new Uint8Array(h), dC = new Uint8Array(w), st = [];
  const mark = (id) => {
    if (id < h) { if (!dR[id]) { dR[id] = 1; st.push(id); } }
    else if (!dC[id - h]) { dC[id - h] = 1; st.push(id); }
  };
  if (seeds == null) {
    for (let y = 0; y < h; y++) mark(y);
    for (let x = 0; x < w; x++) mark(h + x);
  } else for (const id of seeds) mark(id);
  const ln = new Array(Math.max(w, h));
  while (st.length > 0) {
    const id = st.pop();
    let n;
    if (id < h) {
      if (!dR[id]) continue;
      dR[id] = 0;
      n = step(g, R[id], id * w, 1, w, true, h, mark, ln);
    } else {
      const x = id - h;
      if (!dC[x]) continue;
      dC[x] = 0;
      n = step(g, C[x], x, w, h, false, h, mark, ln);
    }
    if (n === -1) return 2;
    unk -= n;
  }
  return unk === 0 ? 0 : 1;
}
// Probing: at a stall, try both values of unknown cells. A contradicting
// trial forces the other value; cells set the same way in both trials are
// forced too.
function probe(g, w, h, R, C) {
  let rounds = 0;
  for (;;) {
    if (++rounds > 150) return 1;
    const st = prop(g, w, h, R, C, null);
    if (st !== 1) return st;
    let forced = false, tried = 0;
    for (let cell = 0; cell < g.length && tried < 40; cell++) {
      if (g[cell] !== -1) continue;
      tried++;
      const y = cell / w | 0, x = cell % w, seeds = [y, h + x];
      const t = [], s = [];
      for (const v of [1, 0]) {
        const c = g.slice(); c[cell] = v;
        const r = prop(c, w, h, R, C, seeds);
        s.push(r);
        t.push(c);
        if (r === 0) {
          for (let i = 0; i < g.length; i++) g[i] = c[i];
          return 0;
        }
      }
      if (s[0] === 2 && s[1] === 2) return 2;
      if (s[0] === 2) { g[cell] = 0; forced = true; break; }
      if (s[1] === 2) { g[cell] = 1; forced = true; break; }
      for (let i = 0; i < g.length; i++)
        if (g[i] === -1 && t[0][i] !== -1 && t[0][i] === t[1][i]) { g[i] = t[0][i]; forced = true; }
      if (forced) break;
    }
    if (!forced) return 1;
    if (N >= LIM) return 2;
  }
}
// Search: propagate, probe only at the root, then guess an unknown cell
// (filled first, then empty).
function search(g, w, h, R, C, seeds, root) {
  if (N >= LIM) return null;
  N++;
  let st = prop(g, w, h, R, C, seeds);
  if (st !== 1) return st === 0 ? g : null;
  if (root) {
    st = probe(g, w, h, R, C);
    if (st !== 1) return st === 0 ? g : null;
  }
  let cell = -1;
  for (let i = 0; i < g.length; i++) if (g[i] === -1) { cell = i; break; }
  if (cell === -1) return g;
  const y = cell / w | 0, x = cell % w;
  for (const v of [1, 0]) {
    const next = g.slice();
    next[cell] = v;
    const found = search(next, w, h, R, C, [y, h + x], false);
    if (found !== null) return found;
    if (N >= LIM) return null;
  }
  return null;
}
function parse(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (ln) => {
    const p = ln.trim().split(/\s+/).filter((s) => s.length > 0);
    if (p.length === 1 && p[0] === '0') return [];
    return p.map(Number);
  };
  const R = [], C = [];
  for (let y = 0; y < h; y++) R.push(clue(lines[1 + y] || '0'));
  for (let x = 0; x < w; x++) C.push(clue(lines[1 + h + x] || '0'));
  return { w, h, R, C };
}
function solve(text) {
  const { w, h, R, C } = parse(text);
  const g = new Int8Array(w * h).fill(-1);
  LIM = Math.min(N + PER, TOTAL);
  const done = search(g, w, h, R, C, null, true);
  const f = done || g;
  const out = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += f[y * w + x] === 1 ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}
function main() {
  const ids = readdirSync(IN).sort();
  for (const id of ids) {
    let text;
    try { text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'); }
    catch { continue; }
    const solution = solve(text);
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), solution, 'utf8');
  }
}
main();
