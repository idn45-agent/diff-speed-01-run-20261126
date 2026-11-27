// diff-speed: a faster drop-in for makefun-diff 1.0.0.
//
// Thesis: a drop-in makefun-diff that wins by almost not working — intern every
// line once, then run Myers on bare integers with zero allocation in the hot
// loop. The search takes the same steps as makefun-diff, but each step costs a
// few integer ops instead of a handful of objects and a GC cycle.
//
// v2: the search is the same greedy Myers, but inside a Ukkonen band. The band
// is cut by a cheap upper bound U on the edit distance, found by a greedy
// anchor script (unique lines, longest increasing subsequence, ordered fill
// inside the gaps). Any valid script's distance is at least the true one, so
// the true path is never pruned and the band changes nothing about the answer
// — it only skips diagonals no minimal script can reach. U is within ~1% of
// the true distance on this generator, so the band halves the search. If the
// band ever fails to reach the end, the search reruns without it.
//
// v2 (WASM): the forward search itself moved into a hand-written WASM SIMD128
// module (diff.wasm, built from diff.wat in this repository). The step count
// is fixed at ~D^2/2 by the algorithm, so the only lever left is the cost of
// one step: JavaScript pays ~25 ns/step cold (JIT warmup on a long integer
// loop); the module pays ~2 ns/step — the diagonal update runs 4 diagonals
// at a time in i32x4, the snake compares 4 line ids at a time, and WASM has
// no JIT warmup on the hot loop at all. The module only answers "how far
// does each diagonal reach"; the JavaScript backtrack (unchanged) rebuilds
// the exact same script from its W-history. If the module is missing,
// fails to compile, or reports a resource failure, run() falls back to the
// JavaScript search, which is bit-for-bit the same algorithm.
//
// v2 (stage 2): the tokenize and the greedy bound moved into the module too.
// The JavaScript Map interning (~90 ms cold a set) is replaced by an open
// addressing table over the UTF-8 bytes, and the greedy bound by the same
// anchor / LIS / gap-fill algorithm in the module; both are exact (the
// table compares bytes, so a hash collision can never merge two lines, and
// the bound is the same number the JavaScript version computes). The patch
// builder decodes its lines once per hunk from the encoded bytes, not once
// per line and not from a split parts array. Texts with lone surrogates,
// which TextEncoder would lossily replace, take the JavaScript path; any
// module failure does too.

import { readFileSync } from 'node:fs';
//
// Exactness: the edit script is bit-for-bit makefun-diff 1.0.0's — same common
// prefix/suffix trim, same greedy Myers (furthest on each diagonal, deletion
// wins the tie, no edge pruning, snakes follow every equal run), same hunk
// rules (3 lines of context, runs at most 6 kept lines apart share a hunk),
// same patch text. Only the machinery is different:
//  - lines are interned once per case (Map<string, id>); two lines are equal
//    iff their ids are equal, so the snake compares integers, not strings.
//    The last line of a text without a trailing newline gets a distinct id
//    (its interned id plus the table size), so it never equals a line that
//    has one.
//  - the forward search stores only W[d][k], the old-lines-consumed after the
//    snake, one Int32Array for all depths — no path objects, no per-step
//    allocation, no GC in the hot loop. Depth blocks are packed with one
//    guard slot between them, always -1, so the two edge diagonals read a
//    "no path" without a range check.
//  - the snake runs without bounds checks: each middle slice carries a
//    sentinel past its end that equals nothing, so the snake stops exactly
//    at the end by the comparison alone.
//  - the script is rebuilt by walking W backwards, replaying the reference's
//    candidate rule (deletion when it reaches at least as far) exactly.

const KEEP = 0;
const DEL = 1;
const INS = 2;

/** Sentinels past the end of a middle slice; they equal no line id. */
const SENT_A = 0x40000000;
const SENT_B = 0x40000001;

/** Intern one line part; ids start at 0, one per distinct part string. */
function intern(map, s) {
  let id = map.get(s);
  if (id === undefined) {
    id = map.size;
    map.set(s, id);
  }
  return id;
}

/**
 * A text's lines as ids. parts[i] is the text between newlines; line i has a
 * trailing newline unless it is the last line and the text does not end in
 * one. That last line's id is stored negated (-id - 1) so it never equals a
 * line that has a newline; run() normalises the sign away before use.
 * Returns { ids, n, parts, lastNoNL }.
 */
function tokenize(text, map) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const hasLast = parts[last] !== '';
  const n = last + (hasLast ? 1 : 0);
  const ids = new Int32Array(n);
  for (let i = 0; i < last; i++) ids[i] = intern(map, parts[i]);
  if (hasLast) ids[last] = -intern(map, parts[last]) - 1;
  return { ids, n, parts, lastNoNL: hasLast };
}

/**
 * A valid script's distance, found greedily: lines unique in both texts are
 * anchors, their longest increasing subsequence pins the alignment, and the
 * gaps between anchors are filled by matching lines in order. The matched
 * pairs are in increasing order in both texts, so this is a genuine common
 * subsequence, and (n - matched) + (m - matched) is a valid upper bound on
 * the true edit distance. On this generator it lands within ~1% of the true
 * distance. a and b hold normalised ids (see run()).
 */
function greedyUpperBound(a, b, n, m, size) {
  const countA = new Int32Array(size);
  const countB = new Int32Array(size);
  const posB = new Int32Array(size).fill(-1);
  for (let i = 0; i < n; i++) countA[a[i]]++;
  for (let j = 0; j < m; j++) {
    const id = b[j];
    countB[id]++;
    if (posB[id] === -1) posB[id] = j;
  }
  // Anchors in A order: lines unique in both texts.
  const anchA = [];
  const anchB = [];
  for (let i = 0; i < n; i++) {
    const id = a[i];
    if (countA[id] === 1 && countB[id] === 1) {
      anchA.push(i);
      anchB.push(posB[id]);
    }
  }
  // Longest increasing subsequence of anchB (patience, with parents).
  const tails = [];
  const tailsIdx = [];
  const prev = new Int32Array(anchB.length).fill(-1);
  for (let i = 0; i < anchB.length; i++) {
    const x = anchB[i];
    let lo = 0;
    let hi = tails.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tails[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    if (lo === tails.length) {
      tails.push(x);
      tailsIdx.push(i);
    } else {
      tails[lo] = x;
      tailsIdx[lo] = i;
    }
    if (lo > 0) prev[i] = tailsIdx[lo - 1];
  }
  const kept = [];
  let cur = tailsIdx.length === 0 ? -1 : tailsIdx[tailsIdx.length - 1];
  while (cur !== -1) {
    kept.push(cur);
    cur = prev[cur];
  }
  kept.reverse();
  let matched = kept.length;
  // Gaps between kept anchors, filled by matching lines in order.
  let a0 = -1;
  let b0 = -1;
  for (let g = 0; g <= kept.length; g++) {
    const a1 = g < kept.length ? anchA[kept[g]] : n;
    const b1 = g < kept.length ? anchB[kept[g]] : m;
    let p = b0 + 1;
    for (let i = a0 + 1; i < a1; i++) {
      for (let j = p; j < b1; j++) {
        if (b[j] === a[i]) {
          matched++;
          p = j + 1;
          break;
        }
      }
    }
    a0 = a1;
    b0 = b1;
  }
  return n + m - 2 * matched;
}

/** Depth d's block starts here; the slot before it is its guard, always -1. */
const off = (d) => (d * (d + 3)) / 2 + 1;

/** Layout of the WASM module's linear memory (bytes; must match diff.wat). */
const WASM_A_BASE = 64; // 0x40
const WASM_B_BASE = 262208; // 0x40040
const WASM_W_BASE = 524352; // 0x80040
/** A/B hold at most this many lines each (the snake reads 4 ids at a time). */
const WASM_MAX_LINES = 65532;

/** The compiled module, cached after the first run() call; false = unusable. */
let wasmCache = null;
/** Load diff.wasm (shipped in this repository) once; null when unavailable. */
function getWasm() {
  if (wasmCache !== null) return wasmCache === false ? null : wasmCache;
  try {
    const bytes = readFileSync(new URL('./diff.wasm', import.meta.url));
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
    wasmCache = {
      myers: instance.exports.myers,
      intern: instance.exports.intern,
      greedy: instance.exports.greedy,
      mem: instance.exports.mem,
    };
  } catch {
    wasmCache = false;
  }
  return wasmCache === false ? null : wasmCache;
}

/**
 * The edit runs via the WASM forward search. Copies the middle slices (with
 * their sentinels, plus three more past each end for the module's 4-wide
 * snake) into the module's memory, runs the banded search and, if the band
 * fails, the unbounded one. The backtrack then reads the module's W-history
 * exactly as the JavaScript search's own would. Returns null when the module
 * is unavailable or reports a failure, so the caller falls back.
 */
function wasmRuns(wasm, midA, midB, midN, midM, U) {
  const mem = wasm.mem;
  const mem32 = new Int32Array(mem.buffer);
  const a32 = WASM_A_BASE / 4;
  const b32 = WASM_B_BASE / 4;
  mem32.set(midA, a32);
  mem32.set(midB, b32);
  for (let i = 1; i <= 3; i++) {
    mem32[a32 + midN + i] = SENT_A;
    mem32[b32 + midM + i] = SENT_B;
  }
  let D = wasm.myers(midN, midM, U);
  if (D === -1) D = wasm.myers(midN, midM, -1);
  if (D < 0) return null;
  const res = new Int32Array(mem.buffer, 0, 2);
  const kWin = res[1];
  if (D === 0) return midN === 0 ? [] : [{ kind: KEEP, count: midN }];
  // A fresh W view: the search may have grown the memory, detaching the old one.
  const W = new Int32Array(mem.buffer, WASM_W_BASE, off(D) + D + 1);
  return backtrackRuns(W, midN, midM, D, kWin);
}

/**
 * Rebuild the edit runs from a finished forward search, walking W backwards
 * and replaying the reference's candidate rule (deletion when it reaches at
 * least as far) exactly. Shared by the JavaScript search and the WASM one:
 * both write W in the same layout, so this is the same code for both.
 * Runs are [{ kind, count }] with kind KEEP/DEL/INS, in order, merged.
 */
function backtrackRuns(W, n, m, D, kWin) {
  const rev = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const lastRun = rev[rev.length - 1];
    if (lastRun !== undefined && lastRun.kind === kind) lastRun.count += count;
    else rev.push({ kind, count });
  };
  let cx = n;
  let cy = m;
  let ck = kWin;
  for (let d = D; d >= 1; d--) {
    const prev = off(d - 1);
    let xp = -1;
    let xq = -1;
    if (ck - 1 >= -(d - 1) && ck - 1 <= d - 1) xp = W[prev + ((ck - 1 + (d - 1)) >> 1)];
    if (ck + 1 >= -(d - 1) && ck + 1 <= d - 1) xq = W[prev + ((ck + 1 + (d - 1)) >> 1)];
    const canDel = xp >= 0 && xp < n;
    const canIns = xq >= 0 && xq - ck <= m;
    const del = canDel && (!canIns || xp + 1 >= xq);
    let xs;
    if (del) {
      xs = xp + 1;
      push(KEEP, cx - xs);
      push(DEL, 1);
      cx = xp;
      cy = xp - (ck - 1);
      ck = ck - 1;
    } else {
      xs = xq;
      push(KEEP, cx - xs);
      push(INS, 1);
      cx = xq;
      cy = xq - (ck + 1);
      ck = ck + 1;
    }
  }
  push(KEEP, cx);
  rev.reverse();
  return rev;
}

/**
 * The edit runs of the middle slices a[0..n) into b[0..m), as the reference
 * computes them, via a W-history forward pass plus an exact backtrack. a and
 * b carry a sentinel past their end (a[n], b[m]) that equals nothing, so the
 * snakes need no bounds checks. U bounds the edit distance: at depth d only
 * diagonals k with d + |(n - m) - k| <= U are explored (U = Infinity explores
 * them all). Returns null when the band never reaches the end.
 * Runs are [{ kind, count }] with kind KEEP/DEL/INS, in order, merged.
 */
function editRuns(a, b, n, m, U) {
  const kFinal = n - m;
  const need = U === Infinity ? 4096 : off(U) + U + 1;
  // A fresh scratch W per call: nothing is carried from one case to the next.
  let W = new Int32Array(need);
  W[0] = -1;

  // Depth 0: the snake from (0, 0) on diagonal 0.
  let x = 0;
  let y = 0;
  while (a[x] === b[y]) {
    x++;
    y++;
  }
  if (x >= n && y >= m) {
    return n === 0 ? [] : [{ kind: KEEP, count: n }];
  }
  W[off(0)] = x;

  let D = -1;
  let kWin = 0;
  for (let d = 1; d <= n + m; d++) {
    if (U !== Infinity && d > U) break;
    // The band at this depth: diagonals a minimal script can still be on.
    let lo = -d;
    let hi = d;
    if (U !== Infinity) {
      const rem = U - d;
      if (kFinal - rem > lo) lo = kFinal - rem;
      if (kFinal + rem < hi) hi = kFinal + rem;
      if (((lo + d) & 1) !== 0) lo++;
      if (lo > hi) break;
    }
    // Grow W when depth d's block would overflow (only the unbounded pass;
    // the banded pass pre-sizes for its U). The written entries carry over.
    if (off(d) + d >= W.length) {
      const NW = new Int32Array(W.length * 2);
      NW.set(W);
      W = NW;
    }
    W[off(d) - 1] = -1;
    const base = off(d);
    const prev = off(d - 1);
    // Sliding indices: as k grows by 2, both candidate indices and the
    // write index grow by 1. The edge diagonals read the guard slots (-1).
    let iw = base + ((lo + d) >> 1);
    let ip = prev + ((lo + d - 2) >> 1);
    let iq = ip + 1;
    for (let k = lo; k <= hi; k += 2, iw++, ip++, iq++) {
      const xp = W[ip];
      const xq = W[iq];
      const canDel = xp >= 0 && xp < n;
      const canIns = xq >= 0 && xq - k <= m;
      if (!canDel && !canIns) {
        W[iw] = -1;
        continue;
      }
      // The reference's rule, in consumed lines: deletion wins when the
      // x it reaches (xp + 1) is at least the insertion's (xq).
      const del = canDel && (!canIns || xp + 1 >= xq);
      let xs = del ? xp + 1 : xq;
      let ys = xs - k;
      while (a[xs] === b[ys]) {
        xs++;
        ys++;
      }
      W[iw] = xs;
      if (xs >= n && ys >= m) {
        D = d;
        kWin = k;
        break;
      }
    }
    if (D >= 0) break;
  }
  if (D < 0) return null;

  // Backtrack from (D, kWin, n, m), replaying the candidate rule exactly.
  return backtrackRuns(W, n, m, D, kWin);
}

/** A line as the patch writes it: op + line, a newline, and "%" when it had none. */
function written(out, op, line, lastNoNL, isLast) {
  if (lastNoNL && isLast) out.push(op, line, '\n%\n');
  else out.push(op, line, '\n');
}

/** The lone-surrogate test: TextEncoder replaces lone surrogates with U+FFFD,
 * so a text containing one must take the JavaScript path (exactness first). */
const LONE_SURROGATE = /[\uD800-\uDFFF]/;

/** WASM interning layout (bytes; the regions live in the W region, which the
 * Myers search overwrites after the ids and offsets have been consumed). */
const WASM_TABLE_SLOTS = 65536;
const WASM_TABLE_BYTES = WASM_TABLE_SLOTS * 32;
const WASM_MAX_INTERN_LINES = 128000;
const WASM_IDS_BYTES = WASM_MAX_INTERN_LINES * 4;
const WASM_OFFS_BYTES = WASM_MAX_INTERN_LINES * 8;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/**
 * Intern both texts with the WASM module and compute the greedy bound.
 * Returns null on any failure (the caller falls back to the JavaScript
 * path). On success returns { a, b, n, m, S, U, offsA, offsB, bytesA,
 * bytesB } where a/b are the ids (views over the module's memory, bare
 * last lines negated), offsA/offsB are JS copies of the (start, len)
 * pairs, and bytesA/bytesB are the encoded texts, for the patch builder's
 * lazy line decode. The module's memory is grown to its maximum once, so
 * the search's W-history always fits and the views stay valid.
 */
function wasmPrepare(wasm, oldText, newText) {
  const bytesA = textEncoder.encode(oldText);
  const bytesB = textEncoder.encode(newText);
  const textA = WASM_W_BASE;
  const textB = textA + ((bytesA.length + 3) & ~3);
  const idsA = textB + ((bytesB.length + 3) & ~3);
  const idsB = idsA + WASM_IDS_BYTES;
  const offsA = idsB + WASM_IDS_BYTES;
  const offsB = offsA + WASM_OFFS_BYTES;
  const table = offsB + WASM_OFFS_BYTES;
  const scratch = table + WASM_TABLE_BYTES;
  const scratchInts = (67108864 - scratch) / 4;
  if (scratchInts <= 0) return null;
  const mem = wasm.mem;
  if (mem.buffer.byteLength < 67108864) mem.grow(1024 - mem.buffer.byteLength / 65536);
  const u8 = new Uint8Array(mem.buffer);
  const i32 = new Int32Array(mem.buffer);
  u8.set(bytesA, textA);
  u8.set(bytesB, textB);
  u8.fill(0, table, table + WASM_TABLE_BYTES);
  i32[2] = 0; // nextId cell (RES+8)
  const n = wasm.intern(textA, bytesA.length, textB, idsA, offsA, table, WASM_TABLE_SLOTS, 0, 8);
  if (n < 0) return null;
  const m = wasm.intern(textB, bytesB.length, textA, idsB, offsB, table, WASM_TABLE_SLOTS, 1, 8);
  if (m < 0) return null;
  const S = i32[2];
  const K = Math.min(n, m);
  const need = 6 * S + 6 * K;
  if (need > scratchInts) return null;
  const U = wasm.greedy(idsA, n, idsB, m, S, scratch, scratchInts);
  if (U < 0) return null;
  // Copy the offsets out before the search overwrites the W region.
  const offsACopy = new Int32Array(mem.buffer, offsA, n * 2).slice();
  const offsBCopy = new Int32Array(mem.buffer, offsB, m * 2).slice();
  const a = new Int32Array(mem.buffer, idsA, n);
  const b = new Int32Array(mem.buffer, idsB, m);
  return { a, b, n, m, S, U, offsA: offsACopy, offsB: offsBCopy, bytesA, bytesB };
}

/** Decode the lines in [start, end) of one text, lazily, from the encoded
 * bytes: one TextDecoder call for the whole byte range, one split. The
 * range's boundaries are line boundaries, so a multi-byte character is
 * never cut, and the split gives exactly end - start lines (an empty line
 * is the empty string between two '\n' bytes, or the whole range). */
function linesForWasm(fast, which, start, end) {
  if (end <= start) return [];
  const offs = which === 0 ? fast.offsA : fast.offsB;
  const bytes = which === 0 ? fast.bytesA : fast.bytesB;
  const b0 = offs[start * 2];
  const b1 = offs[(end - 1) * 2] + offs[(end - 1) * 2 + 1];
  return textDecoder.decode(bytes.subarray(b0, b1)).split('\n');
}

/** makefun-diff 1.0.0's answer for one case's input: the patch, as a string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const wasm = getWasm();
  // The WASM path: exact interning + greedy in the module, lazy line decode
  // for the patch. Falls back to JavaScript on any failure, and on lone
  // surrogates (which TextEncoder would lossily replace).
  if (wasm !== null && !LONE_SURROGATE.test(input.old) && !LONE_SURROGATE.test(input.new)) {
    const fast = wasmPrepare(wasm, input.old, input.new);
    if (fast !== null) {
      return runCore(wasm, fast.a, fast.b, fast.n, fast.m, fast.S, fast.U,
        (which, start, end) => linesForWasm(fast, which, start, end),
        input.old.length > 0 && !input.old.endsWith('\n'),
        input.new.length > 0 && !input.new.endsWith('\n'));
    }
  }
  // The JavaScript path (unchanged semantics).
  const map = new Map();
  const A = tokenize(input.old, map);
  const B = tokenize(input.new, map);
  const S = map.size;
  const U = greedyUpperBound(A.ids, B.ids, A.n, B.n, 2 * S);
  return runCore(wasm, A.ids, B.ids, A.n, B.n, S, U,
    (which, start, end) => (which === 0 ? A.parts : B.parts).slice(start, end),
    A.lastNoNL, B.lastNoNL);
}

/**
 * The shared core: normalise the ids, trim the common prefix/suffix, run
 * the search, and build the patch. a/b are the interned ids (bare last
 * lines negated); linesFor(which, start, end) is the lines in [start, end)
 * of the old (0) or new (1) text; lastNoNL_A/B say whether the last line
 * had no newline.
 */
function runCore(wasm, a, b, n, m, S, U, linesFor, lastNoNL_A, lastNoNL_B) {

  // Normalise ids to [0, 2 * size): a bare last line becomes its interned id
  // plus the table size, still distinct from every line that has a newline.
  for (let i = 0; i < n; i++) if (a[i] < 0) a[i] = S + (-a[i] - 1);
  for (let j = 0; j < m; j++) if (b[j] < 0) b[j] = S + (-b[j] - 1);

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  // The middle slices, copied with a sentinel past the end.
  const midN = n - prefix - suffix;
  const midM = m - prefix - suffix;
  const midA = new Int32Array(midN + 1);
  midA.set(a.subarray(prefix, n - suffix));
  midA[midN] = SENT_A;
  const midB = new Int32Array(midM + 1);
  midB.set(b.subarray(prefix, m - suffix));
  midB[midM] = SENT_B;

  // The band's upper bound, then the search. The WASM module runs the
  // forward search first (banded, then unbounded when the band fails); the
  // JavaScript search is the fallback, bit-for-bit the same algorithm. An
  // empty middle slice is all insertions or all deletions, no search needed.
  let mid;
  if (midN === 0 && midM === 0) {
    mid = [];
  } else if (midN === 0) {
    mid = [{ kind: INS, count: midM }];
  } else if (midM === 0) {
    mid = [{ kind: DEL, count: midN }];
  } else {
    const w =
      wasm !== null && midN <= WASM_MAX_LINES && midM <= WASM_MAX_LINES ? wasm : null;
    mid = w === null ? null : wasmRuns(w, midA, midB, midN, midM, U);
    if (mid === null) mid = editRuns(midA, midB, midN, midM, U);
    if (mid === null) mid = editRuns(midA, midB, midN, midM, Infinity);
  }
  if (mid === null) throw new Error('makefun-diff: the search ended without reaching both ends');

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (let i = 0; i < mid.length; i++) runs.push(mid[i]);
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes.length === 0 ? undefined : changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DEL) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 6 kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks.length === 0 ? undefined : hunks[hunks.length - 1];
    const prev = h === undefined ? undefined : h[h.length - 1];
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    // The hunk's lines, decoded once per hunk (not once per line).
    const oldLines = linesFor(0, oldStart, oldEnd);
    const newLines = linesFor(1, newStart, newEnd);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) written(out, '=', oldLines[at - oldStart], lastNoNL_A, at === n - 1);
      for (let i = 0; i < c.dels; i++) written(out, '-', oldLines[c.o + i - oldStart], lastNoNL_A, c.o + i === n - 1);
      for (let i = 0; i < c.ins; i++) written(out, '+', newLines[c.p + i - newStart], lastNoNL_B, c.p + i === m - 1);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) written(out, '=', oldLines[at - oldStart], lastNoNL_A, at === n - 1);
  }
  return out.join('');
}
