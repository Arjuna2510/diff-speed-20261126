// A faster drop-in for makefun-diff 1.0.0.
//
// The same answer, by the same rule, computed without the reference's
// per-diagonal path objects: every case's lines are interned once to small
// integer ids, Myers's greedy search runs over one flat Int32Array trace
// (one compact row per edit depth), and the edit script is recovered by
// backtracking with the reference's own tie-break — a deletion wins when a
// deletion and an insertion reach the same point into the old text, and the
// first diagonal to reach both ends, in ascending k, wins the search.
//
// Run kinds: 0 kept, 1 deleted, 2 inserted.
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/**
 * One text's lines. `parts` is text.split('\n'); line i's text is parts[i]
 * and `nl[i]` says whether it ends in "\n". `line[i]` is the line's interned
 * id: (content id << 1) | has-newline, so a bare last line never equals a
 * line of the same text that ends in "\n". `count` is the line count: the
 * empty text has none, "\n" has one empty line, and a trailing empty piece
 * after a final "\n" is no line at all.
 */
function tokenize(text, ids) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const count = last + (parts[last] !== '' ? 1 : 0);
  const line = new Int32Array(count);
  const nl = new Uint8Array(count);
  const map = ids.map;
  let next = ids.next;
  for (let i = 0; i < count; i++) {
    const s = parts[i];
    let cid = map.get(s);
    if (cid === undefined) {
      cid = next;
      map.set(s, next);
      next += 1;
    }
    line[i] = (cid << 1) | (i < last ? 1 : 0);
    nl[i] = i < last ? 1 : 0;
  }
  ids.next = next;
  return { parts, line, nl, count };
}

/**
 * A tight upper bound on the edit distance of a into b: the length of the
 * script of a greedy alignment — the lines it matches, in order, are kept,
 * the rest are deleted and inserted — so it is never below the true
 * distance. The re-sync looks for the next line that matches after at most
 * one more equal line, which keeps it from matching a repeated line to the
 * wrong copy and cascading. a and b are Int32Arrays of interned line ids.
 */
function greedyUB(a, b) {
  const N = a.length;
  const M = b.length;
  const K = 40;
  const L = 2;
  let i = 0;
  let j = 0;
  let matched = 0;
  const runEq = (i0, j0, len) => {
    if (i0 + len > N || j0 + len > M) return false;
    for (let t = 0; t < len; t++) if (a[i0 + t] !== b[j0 + t]) return false;
    return true;
  };
  while (i < N && j < M) {
    if (a[i] === b[j]) {
      matched++;
      i++;
      j++;
      continue;
    }
    let d1 = -1;
    let d2 = -1;
    for (let t = 1; t <= K && j + t < M; t++) {
      if (b[j + t] === a[i] && runEq(i + 1, j + t + 1, L - 1)) {
        d1 = t;
        break;
      }
    }
    for (let t = 1; t <= K && i + t < N; t++) {
      if (a[i + t] === b[j] && runEq(i + t + 1, j + 1, L - 1)) {
        d2 = t;
        break;
      }
    }
    if (d1 === -1 && d2 === -1) {
      i++;
      j++;
    } else if (d2 === -1 || (d1 !== -1 && d1 <= d2)) {
      j += d1;
    } else {
      i += d2;
    }
  }
  return (N - matched) + (M - matched);
}

/**
 * The runs of the edit script of a into b, [{kind, count}] in order, by the
 * header's rule: Myers's greedy search from the first lines, furthest into
 * the old text on each diagonal, deletion on a tie, no move past either
 * text's end, no edge pruning, a snake after every step, the first path to
 * reach both ends. a and b are Int32Arrays of interned line ids.
 */
function myersRuns(a, b, dUb) {
  const N = a.length;
  const M = b.length;
  if (N === 0 && M === 0) return [];
  const delta = N - M;
  // The trace: row d holds d + 1 slots, slot j is diagonal k = 2j - d, and
  // row d starts at off(d) = d * (d + 1) / 2. A slot holds the furthest old
  // position reached on its diagonal after d edits and its snake, or -1
  // when the diagonal is dead. The buffer grows by doubling; the rows
  // through d - 1 end exactly at off(d), so a grow copies that much. Only
  // the band's slots are written; a read of a slot outside the previous
  // row's band is a -1, never a stale zero, and a diagonal outside the band
  // cannot lie on a shortest path, so skipping it changes nothing.
  let cap = 1 << 23;
  let buf = new Int32Array(cap);

  // d = 0: the snake from (0, 0) on diagonal 0.
  let x = 0;
  while (x < N && x < M && a[x] === b[x]) x++;
  buf[0] = x;
  if (x === N && x === M) return x > 0 ? [[KEEP, x]] : [];

  let D = -1;
  let kStar = 0;
  let prevJLo = 0;
  let prevJHi = 0;
  for (let d = 1; d <= N + M; d++) {
    const off = (d * (d + 1)) / 2;
    const prevOff = ((d - 1) * d) / 2;
    if (off + d + 1 > cap) {
      let c = cap;
      while (c < off + d + 1) c *= 2;
      const nb = new Int32Array(c);
      nb.set(buf.subarray(0, off));
      buf = nb;
      cap = c;
    }
    // The diagonals the search may visit at depth d: k in [-d, d] with
    // k ≡ d (mod 2) and |k - delta| <= dUb - d, because a shortest path
    // still needs that many edits to close the diagonal gap.
    let kLo = -d;
    let kHi = d;
    if (dUb < Infinity) {
      const rem = dUb - d;
      if (delta - rem > kLo) kLo = delta - rem;
      if (delta + rem < kHi) kHi = delta + rem;
    }
    if (((kLo - d) & 1) !== 0) kLo++;
    if (((kHi - d) & 1) !== 0) kHi--;
    if (kLo > kHi) throw new Error('makefun-diff: the band is empty');
    const jLo = (kLo + d) / 2;
    const jHi = (kHi + d) / 2;
    // The reads below touch the previous row's slots jLo - 1 through jHi,
    // and the band moves by at most one slot a row, so at most the two edge
    // slots just outside the previous row's band can be read unwritten.
    // Mark them dead here, and the loop needs no band check of its own.
    if (prevJLo > 0) buf[prevOff + prevJLo - 1] = -1;
    if (prevJHi < d - 1) buf[prevOff + prevJHi + 1] = -1;
    let done = false;
    for (let j = jLo; j <= jHi; j++) {
      const k = 2 * j - d;
      // The deletion's path is diagonal k - 1 at depth d - 1, slot j - 1;
      // the insertion's is diagonal k + 1 at depth d - 1, slot j.
      const delV = j > 0 ? buf[prevOff + j - 1] : -1;
      const insV = j < d ? buf[prevOff + j] : -1;
      // A move past the end of either text is no candidate.
      const delOK = delV >= 0 && delV < N;
      const insOK = insV >= 0 && insV - (k + 1) < M;
      const byDel = delOK ? delV + 1 : -2;
      const byIns = insOK ? insV : -2;
      if (byDel < 0 && byIns < 0) {
        buf[off + j] = -1;
        continue;
      }
      // Furthest into the old text, and the deletion when both reach one point.
      let px = byDel >= byIns ? byDel : byIns;
      let py = px - k;
      while (px < N && py < M && a[px] === b[py]) {
        px++;
        py++;
      }
      buf[off + j] = px;
      if (px === N && py === M) {
        D = d;
        kStar = k;
        done = true;
        break;
      }
    }
    prevJLo = jLo;
    prevJHi = jHi;
    if (done) break;
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk the winning path back from (D, kStar) at (N, M): each step is one
  // edit, then the snake that followed it, read off the trace rows.
  const rev = [];
  let k = kStar;
  x = N;
  for (let d = D; d >= 1; d--) {
    const prevOff = ((d - 1) * d) / 2;
    // The previous row's band, in its compact slots, as above.
    const pd = d - 1;
    let pKLo = -pd;
    let pKHi = pd;
    if (dUb < Infinity) {
      const pRem = dUb - pd;
      if (delta - pRem > pKLo) pKLo = delta - pRem;
      if (delta + pRem < pKHi) pKHi = delta + pRem;
    }
    if (((pKLo - pd) & 1) !== 0) pKLo++;
    if (((pKHi - pd) & 1) !== 0) pKHi--;
    const pJLo = (pKLo + pd) / 2;
    const pJHi = (pKHi + pd) / 2;
    const j = (k + d) / 2;
    const delV = j - 1 >= pJLo && j - 1 <= pJHi ? buf[prevOff + j - 1] : -1;
    const insV = j >= pJLo && j <= pJHi ? buf[prevOff + j] : -1;
    const delOK = delV >= 0 && delV < N;
    const insOK = insV >= 0 && insV - (k + 1) < M;
    const byDel = delOK ? delV + 1 : -2;
    const byIns = insOK ? insV : -2;
    if (byDel < 0 && byIns < 0) throw new Error('makefun-diff: the walk back lost the path');
    const isDel = byDel >= byIns;
    const preX = isDel ? byDel : byIns;
    const keep = x - preX;
    if (keep > 0) rev.push([KEEP, keep]);
    rev.push([isDel ? DELETE : INSERT, 1]);
    x = isDel ? delV : insV;
    k = isDel ? k - 1 : k + 1;
  }
  if (buf[0] > 0) rev.push([KEEP, buf[0]]);
  rev.reverse();
  const runs = [];
  for (const [kind, count] of rev) {
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, parts, nl, i) {
  return nl[i] ? `${op}${parts[i]}\n` : `${op}${parts[i]}\n%\n`;
}

/** make.fun's own patch of input.old into input.new (the header's rule). */
function diffPatch(oldText, newText) {
  // One fresh interning per case: nothing is carried from one case to the next.
  const ids = { map: new Map(), next: 0 };
  const a = tokenize(oldText, ids);
  const b = tokenize(newText, ids);
  const n = a.count;
  const m = b.count;
  const A = a.line;
  const B = b.line;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const midA = A.subarray(prefix, n - suffix);
  const midB = B.subarray(prefix, m - suffix);
  // The band: the greedy alignment's script length is an upper bound on the
  // true distance, so the banded search visits only the diagonals a shortest
  // path can use. The diagonal gap itself is a lower bound, so the bound is
  // clamped to it; if the band ever fails, the unbanded search runs instead.
  const dUb = Math.max(greedyUB(midA, midB), Math.abs(midA.length - midB.length));
  let mid;
  try {
    mid = myersRuns(midA, midB, dUb);
  } catch {
    mid = myersRuns(midA, midB, Infinity);
  }
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, prefix);
  for (const [kind, count] of mid) pushRun(kind, count);
  pushRun(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const [kind, count] of runs) {
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', a.parts, a.nl, at));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a.parts, a.nl, c.o + i));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b.parts, b.nl, c.p + i));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a.parts, a.nl, at));
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  return diffPatch(input.old, input.new);
}
