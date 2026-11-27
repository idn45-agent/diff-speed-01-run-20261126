;; diff-speed v2: exact Myers forward search (makefun-diff 1.0.0 tie-break) in WASM SIMD128.
;;
;; Thesis: the step count of Myers is fixed at ~D^2/2 by the algorithm, so the
;; only lever left is the cost of one step. JavaScript pays ~25 ns/step cold
;; (JIT warmup on a long integer loop); this module pays ~2 ns/step: the
;; diagonal update runs 4 diagonals at a time in i32x4, the snake compares 4
;; line ids at a time, and WASM has no JIT warmup on the hot loop at all.
;;
;; Exactness: this is the same search v1 runs in JavaScript, step for step —
;; same common prefix/suffix trim (done by the JS caller), same greedy Myers
;; (furthest on each diagonal, deletion wins the tie, no edge pruning, snakes
;; follow every equal run), same Ukkonen band from the caller's upper bound U,
;; same W-history layout, so the JS backtrack (unchanged) rebuilds the exact
;; same script. The module only answers "how far does each diagonal reach";
;; it never decides what the patch looks like.
;;
;; Memory layout (bytes):
;;   RES 0x00000: D (i32 @0), kWin (i32 @4)
;;   SCR 0x00010: xsV scratch (16B), 0x00020: ysV scratch (16B)
;;   A   0x00040: midA line ids, n+1 i32, sentinel at [n..n+3]
;;   B   0x40040: midB line ids, m+1 i32, sentinel at [m..m+3]
;;   W   0x80040: W-history ints, off(d) = d*(d+3)/2 + 1, guard slot -1
;; A/B hold at most 65532 lines each (the caller falls back to JavaScript
;; beyond that). The sentinel past each slice equals nothing, so every snake
;; stops exactly at the end by the comparison alone, with no bounds check.
;; W grows (memory.grow) as deeper blocks are needed; if it cannot grow, or
;; the depth passes 20000, myers returns -2 and the caller falls back.
;;
;; myers(n, m, U): U >= 0 is the band bound (a valid upper bound on the edit
;; distance); U < 0 means unbounded. Returns D >= 0 (and kWin in RES+4),
;; -1 when the band never reaches the end, -2 on resource failure.
(module
  (memory (export "mem") 64 1024)

  ;; off(d) = d*(d+3)/2 + 1: depth d's block starts here; the slot before it
  ;; is its guard, always -1.
  (func $off (param $d i32) (result i32)
    (i32.add
      (i32.div_u
        (i32.mul (local.get $d) (i32.add (local.get $d) (i32.const 3)))
        (i32.const 2))
      (i32.const 1)))

  ;; Ensure W can hold depth $d's block (indices 0..off(d)+d). Returns 0, or
  ;; -1 when memory cannot grow far enough.
  (func $ensure (param $d i32) (result i32)
    (local $need i32) (local $pages i32) (local $have i32) (local $want i32)
    (local.set $need
      (i32.add (i32.const 524352)
        (i32.mul
          (i32.add (i32.add (call $off (local.get $d)) (local.get $d)) (i32.const 1))
          (i32.const 4))))
    (local.set $pages
      (i32.div_u (i32.add (local.get $need) (i32.const 65535)) (i32.const 65536)))
    (local.set $have (memory.size))
    (if (i32.ge_u (local.get $have) (local.get $pages))
      (then (return (i32.const 0))))
    ;; Grow to at least double the current size, to amortise the growth.
    (local.set $want (local.get $pages))
    (if (i32.gt_u (i32.mul (local.get $have) (i32.const 2)) (local.get $want))
      (then (local.set $want (i32.mul (local.get $have) (i32.const 2)))))
    (if (i32.eq
          (memory.grow (i32.sub (local.get $want) (local.get $have)))
          (i32.const -1))
      (then (return (i32.const -1))))
    (return (i32.const 0)))

  ;; Follow the snake from (x, y): while the lines are equal, advance both.
  ;; Compares 4 line ids at a time; stops exactly at the first mismatch lane,
  ;; so a run of any length costs one vector compare per 4 lines. The caller
  ;; pads both slices with 4 sentinel values past the end, so the loads never
  ;; run off the arrays and the sentinel (which equals nothing) ends the run.
  ;; Returns the new x; the caller recomputes y as x - k.
  (func $snake (param $x i32) (param $y i32) (result i32)
    (local $av v128) (local $bv v128) (local $eq v128)
    (local $mask i32) (local $adv i32)
    (loop $s
      (local.set $av
        (v128.load offset=64 align=4
          (i32.mul (local.get $x) (i32.const 4))))
      (local.set $bv
        (v128.load offset=262208 align=4
          (i32.mul (local.get $y) (i32.const 4))))
      (local.set $eq (i32x4.eq (local.get $av) (local.get $bv)))
      (local.set $mask (i8x16.bitmask (local.get $eq)))
      (if (i32.eq (local.get $mask) (i32.const 65535))
        (then
          (local.set $x (i32.add (local.get $x) (i32.const 4)))
          (local.set $y (i32.add (local.get $y) (i32.const 4)))
          (br $s)))
      ;; First mismatch lane: the lowest clear bit of the mask, over 4.
      (local.set $adv
        (i32.div_u
          (i32.ctz (i32.xor (local.get $mask) (i32.const 65535)))
          (i32.const 4)))
      (local.set $x (i32.add (local.get $x) (local.get $adv))))
    (local.get $x))

  (func (export "myers") (param $n i32) (param $m i32) (param $U i32) (result i32)
    (local $kFinal i32) (local $D i32) (local $kWin i32)
    (local $d i32) (local $lo i32) (local $hi i32) (local $rem i32)
    (local $base i32) (local $prev i32)
    (local $x i32) (local $y i32)
    (local $k i32) (local $iw i32) (local $ip i32) (local $iq i32)
    (local $xp i32) (local $xq i32) (local $xs i32) (local $ys i32)
    (local $kv v128) (local $xpv v128) (local $xqv v128) (local $yv v128)
    (local $canDel v128) (local $canIns v128) (local $del v128)
    (local $xsV v128) (local $ysV v128) (local $valid v128)
    (local $j i32) (local $kj i32)
    (local $nvec v128) (local $mvec v128) (local $onevec v128) (local $zerovec v128)
    (local.set $kFinal (i32.sub (local.get $n) (local.get $m)))
    (local.set $D (i32.const -1))
    (local.set $kWin (i32.const 0))
    ;; Vector constants, hoisted out of the depth loop.
    (local.set $nvec (i32x4.splat (local.get $n)))
    (local.set $mvec (i32x4.splat (local.get $m)))
    (local.set $onevec (i32x4.splat (i32.const 1)))
    (local.set $zerovec (i32x4.splat (i32.const 0)))
    ;; W[0] is the guard of depth 0, always -1.
    (i32.store (i32.const 524352) (i32.const -1))
    ;; Depth 0: the snake from (0, 0) on diagonal 0.
    (local.set $x (call $snake (i32.const 0) (i32.const 0)))
    (local.set $y (local.get $x))
    (if (i32.and
          (i32.ge_s (local.get $x) (local.get $n))
          (i32.ge_s (local.get $y) (local.get $m)))
      (then
        (i32.store (i32.const 0) (i32.const 0))
        (i32.store (i32.const 4) (i32.const 0))
        (return (i32.const 0))))
    ;; W[off(0)] = x (off(0) = 1).
    (i32.store (i32.add (i32.const 524352) (i32.const 4)) (local.get $x))
    (local.set $d (i32.const 1))
    (block $finish
      (loop $depths
        (br_if $finish
          (i32.gt_s (local.get $d) (i32.add (local.get $n) (local.get $m))))
        (br_if $finish
          (i32.and
            (i32.ge_s (local.get $U) (i32.const 0))
            (i32.gt_s (local.get $d) (local.get $U))))
        ;; Safety valve: depths this large cannot come from this generator;
        ;; let the JavaScript fallback handle them.
        (if (i32.gt_s (local.get $d) (i32.const 20000))
          (then
            (i32.store (i32.const 0) (i32.const -2))
            (return (i32.const -2))))
        ;; The band at this depth: diagonals a minimal script can still be on.
        (local.set $lo (i32.sub (i32.const 0) (local.get $d)))
        (local.set $hi (local.get $d))
        (if (i32.ge_s (local.get $U) (i32.const 0))
          (then
            (local.set $rem (i32.sub (local.get $U) (local.get $d)))
            (if (i32.gt_s (i32.sub (local.get $kFinal) (local.get $rem)) (local.get $lo))
              (then (local.set $lo (i32.sub (local.get $kFinal) (local.get $rem)))))
            (if (i32.lt_s (i32.add (local.get $kFinal) (local.get $rem)) (local.get $hi))
              (then (local.set $hi (i32.add (local.get $kFinal) (local.get $rem)))))
            (if (i32.ne
                  (i32.and (i32.add (local.get $lo) (local.get $d)) (i32.const 1))
                  (i32.const 0))
              (then (local.set $lo (i32.add (local.get $lo) (i32.const 1)))))
            (if (i32.gt_s (local.get $lo) (local.get $hi))
              (then (br $finish)))))
        (if (i32.ne (call $ensure (local.get $d)) (i32.const 0))
          (then
            (i32.store (i32.const 0) (i32.const -2))
            (return (i32.const -2))))
        (local.set $base (call $off (local.get $d)))
        (local.set $prev (call $off (i32.sub (local.get $d) (i32.const 1))))
        ;; Guard slot of this depth, always -1.
        (i32.store
          (i32.add (i32.const 524352)
            (i32.mul (i32.sub (local.get $base) (i32.const 1)) (i32.const 4)))
          (i32.const -1))
        (local.set $k (local.get $lo))
        ;; Four diagonals at a time (k, k+2, k+4, k+6). The candidate
        ;; indices slide by 1 per diagonal, so each lane's two candidates
        ;; are contiguous loads; the guards make the edge diagonals read -1
        ;; with no range check, exactly as the JavaScript version reads them.
        (block $vec
          (loop $kvec
            (br_if $vec
              (i32.gt_s (i32.add (local.get $k) (i32.const 6)) (local.get $hi)))
            (local.set $iw
              (i32.add (local.get $base)
                (i32.shr_u (i32.add (local.get $k) (local.get $d)) (i32.const 1))))
            (local.set $ip
              (i32.add (local.get $prev)
                (i32.shr_u (i32.sub (i32.add (local.get $k) (local.get $d)) (i32.const 2)) (i32.const 1))))
            (local.set $iq (i32.add (local.get $ip) (i32.const 1)))
            (local.set $kv
              (i32x4.add (i32x4.splat (local.get $k))
                (v128.const i32x4 0 2 4 6)))
            (local.set $xpv
              (v128.load offset=524352 align=4
                (i32.mul (local.get $ip) (i32.const 4))))
            (local.set $xqv
              (v128.load offset=524352 align=4
                (i32.mul (local.get $iq) (i32.const 4))))
            ;; canDel: xp >= 0 and xp < n. canIns: xq >= 0 and xq - k <= m.
            (local.set $canDel
              (v128.and
                (i32x4.ge_s (local.get $xpv) (local.get $zerovec))
                (i32x4.lt_s (local.get $xpv) (local.get $nvec))))
            (local.set $yv (i32x4.sub (local.get $xqv) (local.get $kv)))
            (local.set $canIns
              (v128.and
                (i32x4.ge_s (local.get $xqv) (local.get $zerovec))
                (i32x4.le_s (local.get $yv) (local.get $mvec))))
            ;; The reference's rule: deletion wins when xp + 1 >= xq.
            (local.set $del
              (v128.and (local.get $canDel)
                (v128.or (v128.not (local.get $canIns))
                  (i32x4.ge_s
                    (i32x4.add (local.get $xpv) (local.get $onevec))
                    (local.get $xqv)))))
            (local.set $xsV
              (v128.bitselect
                (i32x4.add (local.get $xpv) (local.get $onevec))
                (local.get $xqv)
                (local.get $del)))
            (local.set $valid (v128.or (local.get $canDel) (local.get $canIns)))
            (local.set $xsV
              (v128.bitselect (local.get $xsV)
                (v128.const i32x4 -1 -1 -1 -1)
                (local.get $valid)))
            (local.set $ysV (i32x4.sub (local.get $xsV) (local.get $kv)))
            ;; Lanes unrolled (extract_lane takes a literal index), so no
            ;; scratch store/load and no lane loop remains.
            ;; Lane 0 is diagonal k, in increasing k order, so the
            ;; first lane to reach both ends is the winner. The snake fast
            ;; path compares the first pair with two scalar loads and only
            ;; calls $snake when it matches (about 0.3% of lanes); a[xs] and
            ;; b[ys] are always in bounds (xs <= n, ys <= m, sentinels at
            ;; [n] and [m]).
            (local.set $xs (i32x4.extract_lane 0 (local.get $xsV)))
            (local.set $ys (i32x4.extract_lane 0 (local.get $ysV)))
            (if (i32.eq (local.get $xs) (i32.const -1))
              (then
                (i32.store offset=524352
                  (i32.mul (local.get $iw) (i32.const 4))
                  (i32.const -1)))
              (else
                (if (i32.eq
                      (i32.load offset=64 (i32.shl (local.get $xs) (i32.const 2)))
                      (i32.load offset=262208 (i32.shl (local.get $ys) (i32.const 2))))
                  (then (local.set $xs (call $snake (local.get $xs) (local.get $ys)))))
                (local.set $ys (i32.sub (local.get $xs) (local.get $k)))
                (i32.store offset=524352
                  (i32.mul (local.get $iw) (i32.const 4))
                  (local.get $xs))
                (if (i32.and
                      (i32.ge_s (local.get $xs) (local.get $n))
                      (i32.ge_s (local.get $ys) (local.get $m)))
                  (then
                    (local.set $D (local.get $d))
                    (local.set $kWin (local.get $k))
                    (br $finish)))))
            ;; Lane 1 is diagonal k + 2, in increasing k order, so the
            ;; first lane to reach both ends is the winner. The snake fast
            ;; path compares the first pair with two scalar loads and only
            ;; calls $snake when it matches (about 0.3% of lanes); a[xs] and
            ;; b[ys] are always in bounds (xs <= n, ys <= m, sentinels at
            ;; [n] and [m]).
            (local.set $xs (i32x4.extract_lane 1 (local.get $xsV)))
            (local.set $ys (i32x4.extract_lane 1 (local.get $ysV)))
            (if (i32.eq (local.get $xs) (i32.const -1))
              (then
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 1)) (i32.const 4))
                  (i32.const -1)))
              (else
                (if (i32.eq
                      (i32.load offset=64 (i32.shl (local.get $xs) (i32.const 2)))
                      (i32.load offset=262208 (i32.shl (local.get $ys) (i32.const 2))))
                  (then (local.set $xs (call $snake (local.get $xs) (local.get $ys)))))
                (local.set $ys (i32.sub (local.get $xs) (i32.add (local.get $k) (i32.const 2))))
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 1)) (i32.const 4))
                  (local.get $xs))
                (if (i32.and
                      (i32.ge_s (local.get $xs) (local.get $n))
                      (i32.ge_s (local.get $ys) (local.get $m)))
                  (then
                    (local.set $D (local.get $d))
                    (local.set $kWin (i32.add (local.get $k) (i32.const 2)))
                    (br $finish)))))
            ;; Lane 2 is diagonal k + 4, in increasing k order, so the
            ;; first lane to reach both ends is the winner. The snake fast
            ;; path compares the first pair with two scalar loads and only
            ;; calls $snake when it matches (about 0.3% of lanes); a[xs] and
            ;; b[ys] are always in bounds (xs <= n, ys <= m, sentinels at
            ;; [n] and [m]).
            (local.set $xs (i32x4.extract_lane 2 (local.get $xsV)))
            (local.set $ys (i32x4.extract_lane 2 (local.get $ysV)))
            (if (i32.eq (local.get $xs) (i32.const -1))
              (then
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 2)) (i32.const 4))
                  (i32.const -1)))
              (else
                (if (i32.eq
                      (i32.load offset=64 (i32.shl (local.get $xs) (i32.const 2)))
                      (i32.load offset=262208 (i32.shl (local.get $ys) (i32.const 2))))
                  (then (local.set $xs (call $snake (local.get $xs) (local.get $ys)))))
                (local.set $ys (i32.sub (local.get $xs) (i32.add (local.get $k) (i32.const 4))))
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 2)) (i32.const 4))
                  (local.get $xs))
                (if (i32.and
                      (i32.ge_s (local.get $xs) (local.get $n))
                      (i32.ge_s (local.get $ys) (local.get $m)))
                  (then
                    (local.set $D (local.get $d))
                    (local.set $kWin (i32.add (local.get $k) (i32.const 4)))
                    (br $finish)))))
            ;; Lane 3 is diagonal k + 6, in increasing k order, so the
            ;; first lane to reach both ends is the winner. The snake fast
            ;; path compares the first pair with two scalar loads and only
            ;; calls $snake when it matches (about 0.3% of lanes); a[xs] and
            ;; b[ys] are always in bounds (xs <= n, ys <= m, sentinels at
            ;; [n] and [m]).
            (local.set $xs (i32x4.extract_lane 3 (local.get $xsV)))
            (local.set $ys (i32x4.extract_lane 3 (local.get $ysV)))
            (if (i32.eq (local.get $xs) (i32.const -1))
              (then
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 3)) (i32.const 4))
                  (i32.const -1)))
              (else
                (if (i32.eq
                      (i32.load offset=64 (i32.shl (local.get $xs) (i32.const 2)))
                      (i32.load offset=262208 (i32.shl (local.get $ys) (i32.const 2))))
                  (then (local.set $xs (call $snake (local.get $xs) (local.get $ys)))))
                (local.set $ys (i32.sub (local.get $xs) (i32.add (local.get $k) (i32.const 6))))
                (i32.store offset=524352
                  (i32.mul (i32.add (local.get $iw) (i32.const 3)) (i32.const 4))
                  (local.get $xs))
                (if (i32.and
                      (i32.ge_s (local.get $xs) (local.get $n))
                      (i32.ge_s (local.get $ys) (local.get $m)))
                  (then
                    (local.set $D (local.get $d))
                    (local.set $kWin (i32.add (local.get $k) (i32.const 6)))
                    (br $finish)))))
            (local.set $k (i32.add (local.get $k) (i32.const 8)))
            (br $kvec)))
        ;; The remaining 0-3 diagonals, scalar, exactly as the JavaScript
        ;; version computes them.
        (block $scal
          (loop $kscal
            (br_if $scal (i32.gt_s (local.get $k) (local.get $hi)))
            (local.set $iw
              (i32.add (local.get $base)
                (i32.shr_u (i32.add (local.get $k) (local.get $d)) (i32.const 1))))
            (local.set $ip
              (i32.add (local.get $prev)
                (i32.shr_u (i32.sub (i32.add (local.get $k) (local.get $d)) (i32.const 2)) (i32.const 1))))
            (local.set $iq (i32.add (local.get $ip) (i32.const 1)))
            (local.set $xp
              (i32.load offset=524352 (i32.mul (local.get $ip) (i32.const 4))))
            (local.set $xq
              (i32.load offset=524352 (i32.mul (local.get $iq) (i32.const 4))))
            ;; canDel / canIns as i32 flags (0 or 1).
            (local.set $xs ;; reuse $xs as canDel flag
              (i32.and
                (i32.ge_s (local.get $xp) (i32.const 0))
                (i32.lt_s (local.get $xp) (local.get $n))))
            (local.set $ys ;; reuse $ys as canIns flag
              (i32.and
                (i32.ge_s (local.get $xq) (i32.const 0))
                (i32.le_s (i32.sub (local.get $xq) (local.get $k)) (local.get $m))))
            (if (i32.eqz (i32.or (local.get $xs) (local.get $ys)))
              (then
                (i32.store offset=524352
                  (i32.mul (local.get $iw) (i32.const 4))
                  (i32.const -1)))
              (else
                ;; del = canDel && (!canIns || xp + 1 >= xq)
                (if (i32.and (local.get $xs)
                      (i32.or (i32.eqz (local.get $ys))
                        (i32.ge_s (i32.add (local.get $xp) (i32.const 1)) (local.get $xq))))
                  (then (local.set $xp (i32.add (local.get $xp) (i32.const 1))))
                  (else (local.set $xp (local.get $xq))))
                (local.set $xs (local.get $xp))
                (local.set $ys (i32.sub (local.get $xs) (local.get $k)))
                (if (i32.eq
                      (i32.load offset=64 (i32.shl (local.get $xs) (i32.const 2)))
                      (i32.load offset=262208 (i32.shl (local.get $ys) (i32.const 2))))
                  (then (local.set $xs (call $snake (local.get $xs) (local.get $ys)))))
                (local.set $ys (i32.sub (local.get $xs) (local.get $k)))
                (i32.store offset=524352
                  (i32.mul (local.get $iw) (i32.const 4))
                  (local.get $xs))
                (if (i32.and
                      (i32.ge_s (local.get $xs) (local.get $n))
                      (i32.ge_s (local.get $ys) (local.get $m)))
                  (then
                    (local.set $D (local.get $d))
                    (local.set $kWin (local.get $k))
                    (br $finish)))))
            (local.set $k (i32.add (local.get $k) (i32.const 2)))
            (br $kscal)))
        (local.set $d (i32.add (local.get $d) (i32.const 1)))
        (br $depths)))
  (i32.store (i32.const 0) (local.get $D))
  (i32.store (i32.const 4) (local.get $kWin))
  (local.get $D))
  ;; Normalise an interned id: a bare last line (stored negated, -id - 1)
  ;; becomes S + id, still distinct from every line that has a newline.
  (func $norm (param $id i32) (param $S i32) (result i32)
    (if (result i32) (i32.lt_s (local.get $id) (i32.const 0))
      (then (i32.add (local.get $S) (i32.sub (i32.const -1) (local.get $id))))
      (else (local.get $id))))

  ;; Intern one line [start, start + len) of this text into the shared
  ;; table, writing its id (negated when it is the bare last line) to
  ;; ids[idx] and its (start, len) to offs[idx]. Returns 0, or -1 when the
  ;; table fills or a probe runs too long. Table slots are 32 bytes:
  ;; hash, textIdx, start, len, id, countA, countB, pad. A slot is empty
  ;; when its hash is 0 (a real line's hash is forced non-zero).
  (func $internLine
    (param $this i32) (param $other i32) (param $start i32) (param $len i32)
    (param $ids i32) (param $offs i32) (param $idx i32)
    (param $table i32) (param $slots i32) (param $which i32) (param $nextIdPtr i32)
    (param $negate i32)
    (result i32)
    (local $hash i32) (local $slot i32) (local $probes i32) (local $slotPtr i32)
    (local $id i32) (local $j i32) (local $eq i32) (local $base i32)
    ;; FNV-1a over the line's bytes.
    (local.set $hash (i32.const 2166136261))
    (local.set $j (i32.const 0))
    (block $hashDone
      (loop $hashLoop
        (br_if $hashDone (i32.ge_u (local.get $j) (local.get $len)))
        (local.set $hash
          (i32.mul
            (i32.xor (local.get $hash)
              (i32.load8_u (i32.add (local.get $this) (i32.add (local.get $start) (local.get $j)))))
            (i32.const 16777619)))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br $hashLoop)))
    (if (i32.eqz (local.get $hash)) (then (local.set $hash (i32.const 1))))
    ;; Probe for the line.
    (local.set $slot (i32.and (local.get $hash) (i32.sub (local.get $slots) (i32.const 1))))
    (local.set $probes (i32.const 0))
    (block $found
      (loop $probe
        (local.set $slotPtr (i32.add (local.get $table) (i32.mul (local.get $slot) (i32.const 32))))
        (if (i32.eqz (i32.load (local.get $slotPtr)))
          (then
            ;; Empty slot: insert.
            (local.set $id (i32.load (local.get $nextIdPtr)))
            (i32.store (local.get $slotPtr) (local.get $hash))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 4)) (local.get $which))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 8)) (local.get $start))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 12)) (local.get $len))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 16)) (local.get $id))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 20)) (i32.const 0))
            (i32.store (i32.add (local.get $slotPtr) (i32.const 24)) (i32.const 0))
            (i32.store (local.get $nextIdPtr) (i32.add (local.get $id) (i32.const 1)))
            (br $found)))
        (if (i32.and
              (i32.eq (i32.load (local.get $slotPtr)) (local.get $hash))
              (i32.eq (i32.load (i32.add (local.get $slotPtr) (i32.const 12))) (local.get $len)))
          (then
            ;; Same hash and length: compare the bytes.
            (local.set $base
              (if (result i32) (i32.eq (i32.load (i32.add (local.get $slotPtr) (i32.const 4))) (local.get $which))
                (then (local.get $this))
                (else (local.get $other))))
            (local.set $eq (i32.const 1))
            (local.set $j (i32.const 0))
            (block $cmpDone
              (loop $cmp
                (br_if $cmpDone (i32.ge_u (local.get $j) (local.get $len)))
                (if (i32.ne
                      (i32.load8_u (i32.add (local.get $this) (i32.add (local.get $start) (local.get $j))))
                      (i32.load8_u (i32.add (local.get $base) (i32.add (i32.load (i32.add (local.get $slotPtr) (i32.const 8))) (local.get $j)))))
                  (then (local.set $eq (i32.const 0)) (br $cmpDone)))
                (local.set $j (i32.add (local.get $j) (i32.const 1)))
                (br $cmp)))
            (if (local.get $eq)
              (then
                (local.set $id (i32.load (i32.add (local.get $slotPtr) (i32.const 16))))
                (br $found)))))
        ;; Next slot.
        (local.set $slot (i32.and (i32.add (local.get $slot) (i32.const 1)) (i32.sub (local.get $slots) (i32.const 1))))
        (local.set $probes (i32.add (local.get $probes) (i32.const 1)))
        (if (i32.ge_u (local.get $probes) (i32.const 10000)) (then (return (i32.const -1))))
        (br $probe)))
    ;; Found (new or existing): bump this text's counter for the line.
    (if (i32.eqz (local.get $which))
      (then
        (i32.store (i32.add (local.get $slotPtr) (i32.const 20))
          (i32.add (i32.load (i32.add (local.get $slotPtr) (i32.const 20))) (i32.const 1))))
      (else
        (i32.store (i32.add (local.get $slotPtr) (i32.const 24))
          (i32.add (i32.load (i32.add (local.get $slotPtr) (i32.const 24))) (i32.const 1)))))
    ;; Write the id (negated when this is the bare last line) and the offsets.
    (if (local.get $negate)
      (then (local.set $id (i32.sub (i32.const -1) (local.get $id)))))
    (i32.store (i32.add (local.get $ids) (i32.mul (local.get $idx) (i32.const 4))) (local.get $id))
    (i32.store (i32.add (local.get $offs) (i32.mul (local.get $idx) (i32.const 8))) (local.get $start))
    (i32.store (i32.add (local.get $offs) (i32.add (i32.mul (local.get $idx) (i32.const 8)) (i32.const 4))) (local.get $len))
    (i32.const 0))

  ;; Intern one text's lines into shared ids (see $internLine). Lines are
  ;; the segments between newlines, dropping a trailing empty segment
  ;; (exactly String.split('\n') with the last empty part removed: "" has
  ;; 0 lines, "a\n" has 1, "a" has 1, "a\n\n" has 2). The last line is
  ;; bare (its id negated) when the text is non-empty and does not end in
  ;; a newline. Returns the line count, or -1 when the table fills, a
  ;; probe runs too long, or the text has more than 128000 lines.
  (func (export "intern")
    (param $this i32) (param $thisLen i32) (param $other i32)
    (param $ids i32) (param $offs i32)
    (param $table i32) (param $slots i32) (param $which i32) (param $nextIdPtr i32)
    (result i32)
    (local $i i32) (local $lineStart i32) (local $lineIdx i32) (local $bare i32)
    (local.set $i (i32.const 0))
    (local.set $lineStart (i32.const 0))
    (local.set $lineIdx (i32.const 0))
    ;; The last line is bare when the text is non-empty and does not end in '\n'.
    (local.set $bare
      (i32.and
        (i32.gt_s (local.get $thisLen) (i32.const 0))
        (i32.ne (i32.load8_u (i32.add (local.get $this) (i32.sub (local.get $thisLen) (i32.const 1)))) (i32.const 10))))
    (block $done
      (loop $scan
        (br_if $done (i32.ge_u (local.get $i) (local.get $thisLen)))
        (if (i32.eq (i32.load8_u (i32.add (local.get $this) (local.get $i))) (i32.const 10))
          (then
            ;; Segment [lineStart, i): i < thisLen, so never the trailing one.
            (if (i32.ne
                  (call $internLine
                    (local.get $this) (local.get $other) (local.get $lineStart)
                    (i32.sub (local.get $i) (local.get $lineStart))
                    (local.get $ids) (local.get $offs) (local.get $lineIdx)
                    (local.get $table) (local.get $slots) (local.get $which) (local.get $nextIdPtr)
                    (i32.const 0))
                  (i32.const 0))
              (then (return (i32.const -1))))
            (local.set $lineIdx (i32.add (local.get $lineIdx) (i32.const 1)))
            (if (i32.ge_u (local.get $lineIdx) (i32.const 128000))
              (then (return (i32.const -1))))
            (local.set $lineStart (i32.add (local.get $i) (i32.const 1)))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $scan)))
    ;; The final segment [lineStart, thisLen): a line unless it is empty.
    (if (i32.gt_u (local.get $thisLen) (local.get $lineStart))
      (then
        (if (i32.ne
              (call $internLine
                (local.get $this) (local.get $other) (local.get $lineStart)
                (i32.sub (local.get $thisLen) (local.get $lineStart))
                (local.get $ids) (local.get $offs) (local.get $lineIdx)
                (local.get $table) (local.get $slots) (local.get $which) (local.get $nextIdPtr)
                (local.get $bare))
              (i32.const 0))
          (then (return (i32.const -1))))
        (local.set $lineIdx (i32.add (local.get $lineIdx) (i32.const 1)))))
    (local.get $lineIdx))

  ;; The greedy upper bound on the edit distance, exactly as the JavaScript
  ;; greedyUpperBound: anchors are lines unique in both texts, their longest
  ;; increasing subsequence pins the alignment, and the gaps are filled by
  ;; matching lines in order. ids are the interned ids (bare last lines
  ;; negated); they are normalised here with $norm. scratch holds, as i32
  ;; arrays: countA[2S], countB[2S], posB[2S], anchA[K], anchB[K],
  ;; tails[K], tailsIdx[K], prev[K], kept[K], where K = min(n, m).
  ;; Returns n + m - 2*matched, or -1 when the scratch is too small.
  (func (export "greedy")
    (param $a i32) (param $n i32) (param $b i32) (param $m i32)
    (param $S i32) (param $scratch i32) (param $scratchInts i32)
    (result i32)
    (local $K i32) (local $need i32)
    (local $countA i32) (local $countB i32) (local $posB i32)
    (local $anchA i32) (local $anchB i32) (local $tails i32) (local $tailsIdx i32)
    (local $prev i32) (local $kept i32)
    (local $i i32) (local $j i32) (local $id i32) (local $k i32)
    (local $tailsLen i32) (local $x i32) (local $lo i32) (local $hi i32) (local $mid i32)
    (local $cur i32) (local $matched i32) (local $keptLen i32)
    (local $a0 i32) (local $b0 i32) (local $a1 i32) (local $b1 i32) (local $p i32) (local $g i32)
    (local.set $K (if (result i32) (i32.lt_s (local.get $n) (local.get $m)) (then (local.get $n)) (else (local.get $m))))
    (local.set $need (i32.add (i32.mul (i32.const 6) (local.get $S)) (i32.mul (i32.const 6) (local.get $K))))
    (if (i32.gt_s (local.get $need) (local.get $scratchInts)) (then (return (i32.const -1))))
    (local.set $countA (local.get $scratch))
    (local.set $countB (i32.add (local.get $scratch) (i32.mul (i32.const 8) (local.get $S))))
    (local.set $posB (i32.add (local.get $scratch) (i32.mul (i32.const 16) (local.get $S))))
    (local.set $anchA (i32.add (local.get $scratch) (i32.mul (i32.const 24) (local.get $S))))
    (local.set $anchB (i32.add (local.get $anchA) (i32.mul (local.get $K) (i32.const 4))))
    (local.set $tails (i32.add (local.get $anchB) (i32.mul (local.get $K) (i32.const 4))))
    (local.set $tailsIdx (i32.add (local.get $tails) (i32.mul (local.get $K) (i32.const 4))))
    (local.set $prev (i32.add (local.get $tailsIdx) (i32.mul (local.get $K) (i32.const 4))))
    (local.set $kept (i32.add (local.get $prev) (i32.mul (local.get $K) (i32.const 4))))
    ;; Zero the counts and fill posB with -1.
    (local.set $i (i32.const 0))
    (block $initDone
      (loop $init
        (br_if $initDone (i32.ge_u (local.get $i) (i32.mul (i32.const 2) (local.get $S))))
        (i32.store (i32.add (local.get $countA) (i32.mul (local.get $i) (i32.const 4))) (i32.const 0))
        (i32.store (i32.add (local.get $countB) (i32.mul (local.get $i) (i32.const 4))) (i32.const 0))
        (i32.store (i32.add (local.get $posB) (i32.mul (local.get $i) (i32.const 4))) (i32.const -1))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $init)))
    ;; Count occurrences; posB holds each id's first position in b.
    (local.set $i (i32.const 0))
    (block $cADone
      (loop $cA
        (br_if $cADone (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $id (call $norm (i32.load (i32.add (local.get $a) (i32.mul (local.get $i) (i32.const 4)))) (local.get $S)))
        (i32.store (i32.add (local.get $countA) (i32.mul (local.get $id) (i32.const 4)))
          (i32.add (i32.load (i32.add (local.get $countA) (i32.mul (local.get $id) (i32.const 4)))) (i32.const 1)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $cA)))
    (local.set $j (i32.const 0))
    (block $cBDone
      (loop $cB
        (br_if $cBDone (i32.ge_u (local.get $j) (local.get $m)))
        (local.set $id (call $norm (i32.load (i32.add (local.get $b) (i32.mul (local.get $j) (i32.const 4)))) (local.get $S)))
        (i32.store (i32.add (local.get $countB) (i32.mul (local.get $id) (i32.const 4)))
          (i32.add (i32.load (i32.add (local.get $countB) (i32.mul (local.get $id) (i32.const 4)))) (i32.const 1)))
        (if (i32.eq (i32.load (i32.add (local.get $posB) (i32.mul (local.get $id) (i32.const 4)))) (i32.const -1))
          (then (i32.store (i32.add (local.get $posB) (i32.mul (local.get $id) (i32.const 4))) (local.get $j))))
        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        (br $cB)))
    ;; Anchors in A order: lines unique in both texts.
    (local.set $k (i32.const 0))
    (local.set $i (i32.const 0))
    (block $anchDone
      (loop $anch
        (br_if $anchDone (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $id (call $norm (i32.load (i32.add (local.get $a) (i32.mul (local.get $i) (i32.const 4)))) (local.get $S)))
        (if (i32.and
              (i32.eq (i32.load (i32.add (local.get $countA) (i32.mul (local.get $id) (i32.const 4)))) (i32.const 1))
              (i32.eq (i32.load (i32.add (local.get $countB) (i32.mul (local.get $id) (i32.const 4)))) (i32.const 1)))
          (then
            (i32.store (i32.add (local.get $anchA) (i32.mul (local.get $k) (i32.const 4))) (local.get $i))
            (i32.store (i32.add (local.get $anchB) (i32.mul (local.get $k) (i32.const 4)))
              (i32.load (i32.add (local.get $posB) (i32.mul (local.get $id) (i32.const 4)))))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $anch)))
    ;; Longest increasing subsequence of anchB (patience, with parents).
    (local.set $tailsLen (i32.const 0))
    (local.set $i (i32.const 0))
    (block $lisDone
      (loop $lis
        (br_if $lisDone (i32.ge_u (local.get $i) (local.get $k)))
        (local.set $x (i32.load (i32.add (local.get $anchB) (i32.mul (local.get $i) (i32.const 4)))))
        (i32.store (i32.add (local.get $prev) (i32.mul (local.get $i) (i32.const 4))) (i32.const -1))
        (local.set $lo (i32.const 0))
        (local.set $hi (local.get $tailsLen))
        (block $bsDone
          (loop $bs
            (br_if $bsDone (i32.ge_u (local.get $lo) (local.get $hi)))
            (local.set $mid (i32.shr_u (i32.add (local.get $lo) (local.get $hi)) (i32.const 1)))
            (if (i32.lt_s (i32.load (i32.add (local.get $tails) (i32.mul (local.get $mid) (i32.const 4)))) (local.get $x))
              (then (local.set $lo (i32.add (local.get $mid) (i32.const 1))))
              (else (local.set $hi (local.get $mid))))
            (br $bs)))
        (i32.store (i32.add (local.get $tails) (i32.mul (local.get $lo) (i32.const 4))) (local.get $x))
        (i32.store (i32.add (local.get $tailsIdx) (i32.mul (local.get $lo) (i32.const 4))) (local.get $i))
        (if (i32.eq (local.get $lo) (local.get $tailsLen))
          (then (local.set $tailsLen (i32.add (local.get $tailsLen) (i32.const 1)))))
        (if (i32.gt_s (local.get $lo) (i32.const 0))
          (then
            (i32.store (i32.add (local.get $prev) (i32.mul (local.get $i) (i32.const 4)))
              (i32.load (i32.add (local.get $tailsIdx) (i32.mul (i32.sub (local.get $lo) (i32.const 1)) (i32.const 4)))))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lis)))
    ;; Reconstruct the kept anchors (decreasing order), then reverse.
    (local.set $matched (i32.const 0))
    (local.set $cur
      (if (result i32) (i32.eqz (local.get $tailsLen))
        (then (i32.const -1))
        (else (i32.load (i32.add (local.get $tailsIdx) (i32.mul (i32.sub (local.get $tailsLen) (i32.const 1)) (i32.const 4)))))))
    (block $keepDone
      (loop $keep
        (br_if $keepDone (i32.eq (local.get $cur) (i32.const -1)))
        (i32.store (i32.add (local.get $kept) (i32.mul (local.get $matched) (i32.const 4))) (local.get $cur))
        (local.set $matched (i32.add (local.get $matched) (i32.const 1)))
        (local.set $cur (i32.load (i32.add (local.get $prev) (i32.mul (local.get $cur) (i32.const 4)))))
        (br $keep)))
    (local.set $i (i32.const 0))
    (block $revDone
      (loop $rev
        (br_if $revDone (i32.ge_u (local.get $i) (i32.shr_u (local.get $matched) (i32.const 1))))
        (local.set $j (i32.sub (i32.sub (local.get $matched) (i32.const 1)) (local.get $i)))
        (local.set $x (i32.load (i32.add (local.get $kept) (i32.mul (local.get $i) (i32.const 4)))))
        (i32.store (i32.add (local.get $kept) (i32.mul (local.get $i) (i32.const 4)))
          (i32.load (i32.add (local.get $kept) (i32.mul (local.get $j) (i32.const 4)))))
        (i32.store (i32.add (local.get $kept) (i32.mul (local.get $j) (i32.const 4))) (local.get $x))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $rev)))
    ;; Gaps between kept anchors, filled by matching lines in order.
    ;; The loop runs over the kept anchors (a fixed count); $matched grows
    ;; as the gaps fill, so it must not be the bound.
    (local.set $keptLen (local.get $matched))
    (local.set $a0 (i32.const -1))
    (local.set $b0 (i32.const -1))
    (local.set $g (i32.const 0))
    (block $gapDone
      (loop $gap
        (br_if $gapDone (i32.gt_u (local.get $g) (local.get $keptLen)))
        (local.set $a1
          (if (result i32) (i32.lt_u (local.get $g) (local.get $keptLen))
            (then (i32.load (i32.add (local.get $anchA) (i32.mul (i32.load (i32.add (local.get $kept) (i32.mul (local.get $g) (i32.const 4)))) (i32.const 4)))))
            (else (local.get $n))))
        (local.set $b1
          (if (result i32) (i32.lt_u (local.get $g) (local.get $keptLen))
            (then (i32.load (i32.add (local.get $anchB) (i32.mul (i32.load (i32.add (local.get $kept) (i32.mul (local.get $g) (i32.const 4)))) (i32.const 4)))))
            (else (local.get $m))))
        (local.set $p (i32.add (local.get $b0) (i32.const 1)))
        (local.set $i (i32.add (local.get $a0) (i32.const 1)))
        (block $fillDone
          (loop $fill
            (br_if $fillDone (i32.ge_u (local.get $i) (local.get $a1)))
            (local.set $id (call $norm (i32.load (i32.add (local.get $a) (i32.mul (local.get $i) (i32.const 4)))) (local.get $S)))
            (local.set $j (local.get $p))
            (block $scanDone
              (loop $scan
                (br_if $scanDone (i32.ge_u (local.get $j) (local.get $b1)))
                (if (i32.eq (call $norm (i32.load (i32.add (local.get $b) (i32.mul (local.get $j) (i32.const 4)))) (local.get $S)) (local.get $id))
                  (then
                    (local.set $matched (i32.add (local.get $matched) (i32.const 1)))
                    (local.set $p (i32.add (local.get $j) (i32.const 1)))
                    (br $scanDone)))
                (local.set $j (i32.add (local.get $j) (i32.const 1)))
                (br $scan)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $fill)))
        (local.set $a0 (local.get $a1))
        (local.set $b0 (local.get $b1))
        (local.set $g (i32.add (local.get $g) (i32.const 1)))
        (br $gap)))
    (i32.sub (i32.add (local.get $n) (local.get $m)) (i32.mul (i32.const 2) (local.get $matched))))
)
