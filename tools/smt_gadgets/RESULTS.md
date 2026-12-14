# zkGPT nonlinear gadgets: machine checks (Z3 + interval arithmetic)

Source: `src/neuralNetwork.cpp`, working tree as of 2026-12-10. This version includes:

* the LayerNorm d2 limb split (`d2 = lo + 2^64 hi`);
* the LayerNorm fix in `ln_checker_layer1`: cells `w = 2^11 (sigma - 1)` and
  `e1 = sigma^2 + sigma - B`, both range-checked U64, with their zero gates.

Line numbers refer to that version.

To reproduce, run `python gadget_check.py all` (about 1 min). Each group runs in its own process.
To run one group, pass its name instead of `all`: `round`, `core`, `ln`, `gelu`, `qk`, `softmax` or `field`.

Field: BN254 scalar field, r is about 2^253.6. Every gadget is encoded from the gates
(`uni_gates`/`bin_gates` and zero regions). The prover code is used only for the intended values.

## Method

* **no-wrap**: interval arithmetic over exact integers.
  * Every zero-checked equation is evaluated on the bounds. If the max |value| is below r, the
    field equation implies the integer equation.
  * Some bounds hold only in one case, for example under a boolean selector, or a sigma bound
    that comes from the `w` cell. Those use a case split. The "guard" equations that justify the
    split are checked on the full box first.
  * A wire may be replaced by the range-checked cell that a guard equates it to. For example,
    f1 is replaced by e1 in the LN d1 product. This is used only for the interval bound. Z3
    always uses the gate form.
* **uniqueness**: Z3 over the integers. Same inputs, two satisfying assignments, different
  outputs. UNSAT = PROVED.
* **spec**: Z3 over the integers. A satisfying assignment whose output differs from the
  intended integer function. UNSAT = PROVED.
* **field-level SMT** (LN only): every zero cell is written `eq = k*r`, with a free integer k
  per cell. All variables are integers inside their range checks. This checks the field circuit
  directly, without relying on the no-wrap argument.
* **weakened**: one range check or gate is dropped, and the same checker must find a
  counterexample. For the pre-fix LN, the integer checks cannot fire (the bug is a wrap). That
  encoding fires at field level on the old witness instead.
* **Rounding-core lemma**: term1 = H + D, term2 = H - 1 - D, D = Z - 2H q, term1*term2 = d >= 0.
  For arbitrary integer Z and any H >= 1, this forces q = floor((Z+H)/2H), and q is unique.
  With H >= 0 there is a counterexample. This covers every rounding gadget for every constant.

## Constants (from the code; `derive_constants()` replicates `search()` in double/float32)

| gadget | constants |
|---|---|
| input scale (2339) | search(0.01) = (e=-10, c=10) |
| roundLayer (602, 1647) | scale 10/7*2^-12 = 3.49e-4. search gives (m=-10, c=1), so M=10, kA=2. Also proved for every c in [1,800], m in [-10,10] |
| LayerNorm (989-999) | e1=2, c1=709, e2=-10, c2=410, m=10, n=768; qw=qb=1. Also proved for every search() result (see the LN rows below) |
| GeLU (612, 1364-1373) | C1=7*2^24, C2=16464, C3=2722048, C4=115605504, C5=3*2^24, C6=615, C7=7. These are literals, not search() results |
| softmax t (1895-1898) | (e1=-10, c1=392), e'=9. Also every c1 in [1,800], e1 in [-10,10] |
| softmax S (2098-2101) | (e1=-10, c1=28), e'=10 (Sy = pow(1,-8) = 1). Also every c1, e1 |
| exp table (1827-) | T[t] = max(round(exp(-t/2^9) * 2^20), 1), padded with 1 to 2^20. So E is in [1, 2^20] |

## Bounds used (loosest values the constraints enforce)

* **FC inputs**: activations entering an FC (Round.q, LN.qy, GeLU.y, Softmax.S) are
  range-checked to signed 64.
* **Weights**: in [0, 65536). This is the verifier check (`verifier.cpp:808`); the demo uses
  [0, 1024).
* **Padded inner dimension**: up to 4096.
* **FC outputs**: |p| <= 4096 * 2^63 * 65535 < 2^91.
* **QK scores**: |p| <= 64 * 2^126 = 2^132.
* **Softmax**:
  * E in [1, 2^20]
  * t in [0, 2^20)
  * rows of at most 32 entries
  * |Q| <= 2^88
  * sumE in [1, 2^25]
* **LayerNorm**:
  * x is signed 64. The first LN of a block reads the public input X, which has no range check.
  * |a| <= 767 * 2^64. This loosest bound is used for `a` in every LN variant, including the
    fixed one.
  * B = 1 + sum a^2 <= 2^156.8.
  * sigma: ge1 gives [1, 2^64], and the `w` cell gives sigma <= 2^53.
* **Pinned cells**: some val0 cells have no range check but are pinned by one zero cell (LN
  `sum`, LN `B`, softmax `pmax`, `sumE`, and `d2`/`d3`). Their value is taken as the one that
  zero cell defines, and that equation is checked for no-wrap.

## Results

### LayerNorm (actual gates, after the fix)

| gadget | equations (gates, file:line) | bounds (source) | no-wrap | uniqueness | spec | weakened variant |
|---|---|---|---|---|---|---|
| LN sum / a / B | sum_x - sum (1182, 1194); a = n x - sum (1176-1177); sum a^2 + 1 - B (LN2 1270, 1282-1283) | x signed 64 | OK, 2^157.8 | no aux freedom | - | - |
| **LN sigma** | f1 = sigma^2+sigma-B, f2 = B-sigma^2+sigma-1 (LN1 1184-1193); f1*f2 - d1 (LN2 1279-1281); **w - 2^11 sigma + 2^11 one** (LN1 1197-1200); **e1 - sigma^2 - sigma + B** (LN1 1201-1205); zero region block_len+2len .. block_len+5len (1002-1005) | B <= 2^156.8; sigma ge1 (1146); d1 U64 (1141); **w U64 (1155)**; **e1 U64 (1156)**; case sigma <= 2^53 from w; f1 = e1 from the e1 eq | **OK, 2^156.8** | **PROVED**; field-level (eq = k r): **PROVED** | **PROVED** (sigma = round(sqrt B), sigma >= 1); field-level: **PROVED** | drop the d1 range: CE (B=2, sigma=2 or 1). Pre-fix gates: no-wrap FAIL 2^313.5, and the old witness is SAT at field level (see `field`) |
| **LN qy** (code constants) | term1 = 2^m sigma qy - Z + H - 1, term2 = Z - 2^m sigma qy + H (LN2 1258-1268); term1*term2 - d2 and d2 - lo - 2^64 hi (LN3 1339-1347); w cell as above | \|a\| <= 767*2^64; qw, qb < 2^16; qy signed (1123); lo, hi U64 (1120-1121); sigma <= 2^53 (w) | **OK, 2^252.0** | **PROVED**; field-level: **PROVED** | **PROVED** (round half up); field-level: **PROVED** | drop the hi range: CE. Drop the w range: the old forgery values are SAT at field level. Pre-fix gates: no-wrap FAIL 2^274.0 |
| **LN qy, whole search() range** | same gates, with every (e1,e2) in [-10,10]^2 and c1, c2 symbolic in [1,800] | same | **OK, max 2^252.0** at (e1,e2) = (10,-10) | **PROVED** in one model covering every search() result: K1 = 2^(e1+m) c1 and K2 in [1, 2^20*800], 2^(m-1) in [1, 2^9] | **PROVED** (same model) | - |
| LN sigma, without the ge1 check | actual gates, sigma in [0, 2^64] | | OK | PROVED | PROVED | (redundancy: w = 2^11(sigma-1) in U64 already forces sigma >= 1) |

### Old LN witnesses against the actual gates (`field` group)

The old instances are regenerated by the unchanged pre-fix search, which is deterministic. No
new forgery inputs are searched for.

| check | pre-fix gates | actual gates |
|---|---|---|
| full-row forgery (sigma = 18014398510473791 = 2^54.0): new cells evaluated | - | w = 2^11 (sigma-1) = 2^65.00 **violates LN.w** (U64). e1 = 191 passes |
| same, field-level SMT with the old values pinned (a0, sigma, qy0, d2, lo, hi; qw = qb = 1) | SAT (witness valid) | **UNSAT** (LN qy and LN sigma) |
| same, actual gates without the LN.w range check | - | SAT. The w range check is what excludes it |
| sigma-subsystem wrap (sigma = 2^63.15, B = 2^127.88): new cells | - | w = 2^74.15 **violates LN.w**. e1 mod r is about 2^253.6 and **violates LN.e1** |
| same, field-level SMT with sigma, B, d1 pinned | SAT | **UNSAT** |
| actual LN qy gates with sigma > 2^53, field-level SMT | - | **UNSAT**. The whole forgery window (sigma >= about 2^53.8) is excluded |

### Other gadgets (unchanged by the fix; re-run on the current file)

| gadget | equations (gates, file:line) | bounds (source) | no-wrap | uniqueness | spec | weakened variant |
|---|---|---|---|---|---|---|
| roundLayer (code c=1, m=-10) | (h+D)(h-D-1) - s, D = kA p - 2^(M+1) q (1777-1783); one pinned (1660) | p < 2^91; s U64 (1757); q signed (1762) | OK, 2^184.0 | PROVED | PROVED (round half up) | old closed gate s = 4^M - D^2: tie CE. Drop the s range: CE |
| roundLayer, every c in [1,800], m in [-10,10] | same, c symbolic | same | OK, max 2^223.3 | PROVED (21/21) | PROVED (21/21) | - |
| rounding-core lemma | term1*term2 = d >= 0 | Z any integer, H >= 1 | n/a | PROVED | PROVED | H >= 0: CE |
| GeLU | abs+1-d1; -(C6+1)+(2C6+1)t+C7 abs-2C7 abs t-d2; t^2-t; q^2-abs^2 (GELU_1 1492-1510); term1/term2 (GELU_2 1569-1584); term1*term2-d3 (GELU_3 1621-1622) | q signed 64; abs, d1, d2, d3 U64, y signed (1459-1466); split t=1 (abs <= 87) and t=0 (abs >= 88) | OK, 2^182.6 | PROVED (proved lemmas: abs = \|q\|, t = [7 abs <= 615]) | PROVED | drop the q^2 = abs^2 gate: CE. Drop the d2 range: CE |
| GeLU without the abs range check | same | abs >= -1 from d1 | OK, 2^182.6 | PROVED | PROVED | (redundancy) |
| MHA QK | p = sum_{k<64} Q K (1818); no rounding | Q, K signed 64 | OK, 2^133.0 | no aux | - | - |
| softmax pmax (every row length L = 1..32) | pmax - p_j - dt1_j (2035-2037); b^2-b, sum b - 1, sum b dt1 (2060-2069) | p <= 2^132; dt1 U64 (1998) | OK, 2^133.0 | PROVED (32/32) | PROVED (32/32, pmax = row max) | drop the dt1 range: CE. Drop the sum b dt1 gate: CE |
| softmax t, E (c1=392, e1=-10) | term1/term2 (2041-2047); term1*term2 - dt2 (2199-2200); (t, E) lookup (2004) | dt1, dt2 U64 (1995); t < 2^20; E = T[t] | OK, 2^145.2 | PROVED | PROVED | drop the dt2 range: CE |
| softmax t, every c1, e1 | same | same | OK, max 2^169.3 | PROVED (21/21) | PROVED (21/21) | - |
| softmax sumE / Q | sum E - sumE (2050-2055); Q = sum V E (2021) | E <= 2^20, rows <= 32 | OK, 2^25 / 2^89 | pinned | - | - |
| softmax S (c1=28, e1=-10) | term1/term2 (2177-2184); term1*term2 - d3, d3 - lo - 2^64 hi (2243-2250) | Q <= 2^88; sumE in [1, 2^25]; S signed (2175); lo, hi U64 (2156-2157) | OK, 2^196.1 | PROVED | PROVED | drop the hi range: CE |
| softmax S, every c1, e1 | same | same | OK, max 2^217.3 | PROVED (21/21) | PROVED (21/21) | - |

## Findings

### 1. LayerNorm: wrap found before the fix; closed by the fix in the current code

**Before the fix** (d2 limb split, no `w`/`e1` cells):

* Both LN products wrap: d1 up to 2^313.5, and d2 up to 2^274.
* A full LN row was forged and checked mod r:
  * 768 inputs with |x| <= 2^43.6; sigma = 18014398510473791, which is the correct round(sqrt B).
  * The forged output qy_0 = 8020209760729471991, where the honest value is -1215.
  * The wrapped d2 is about 1.59e38, below 2^128.
* The 2^128 window introduced by the limb split is what made the construction cheap to find.
* Reachability:
  * Second LN of each block: its input is a round output, which is honestly determined.
  * First LN: its input is the public input X, with no range check. A statement with X entries
    of about 2^44 would be needed.
  * This was not run end-to-end in C++.

**After the fix** (current code):

* The w cell bounds sigma <= 2^53, which caps the d2 product at 2^252.0 < r.
* The e1 cell makes f1 = e1 in U64, which caps the d1 product below 2^118 (2^156.8 is the max
  over all LN equations).
* no-wrap holds over the whole search() range.
* Uniqueness and spec are proved both over the integers and at field level.
* The old instances are infeasible: w violates its range check, and the field-level SMT is UNSAT.
* Dropping only the w range check makes the old row forgery satisfiable again, so the w check
  is load-bearing.

Cost: +2 lookups per real LN row (+60 per LN call, about +0.09%).

### 2. Redundant range checks (minor, optional)

* LN: the ge1 check on sigma is now implied by w = 2^11(sigma - 1) in U64. Removing it would
  save one lookup per row.
* GeLU: the abs range check is implied by d1 = abs + 1 in U64. abs = -1 is possible only at
  q = ±1, and it gives the same y. Removing it would save one lookup per element.
* In both cases Z3 proves uniqueness and spec without the check. Keeping them as defence in
  depth is also reasonable.

### 3. Round, GeLU, QK and softmax: no-wrap OK and PROVED (unchanged)

### 4. Side observations (not soundness)

* The round scale 3.49e-4 is below the smallest value search() can return, so 2^-10 is used.
* softmax uses Sy = pow(1,-8) = 1.
* softmax_layer_1 declares Se = 2^-16, but the table uses 2^-20.
* LN carries a "TODO: s1 is wrong" (989).
* Padded LN rows (30 and 31) have no LN gates and no range check on their qy. They appear not to
  affect the real rows, but the harness does not check this.

## Scope and caveats

* Gadget-level analysis. Inputs are taken at the loosest bounds that the upstream checks
  enforce. Stages compose by matching bounds:
  * LN: definitions -> sigma -> qy;
  * softmax: pmax -> t/E -> sumE/Q -> S.
* Integer uniqueness and spec apply to the field circuit where no-wrap is OK, which is now every
  gadget. For LN, the field-level SMT confirms this directly.
* Not checked: the lookup and range arguments themselves, the merge and zero-interval
  bookkeeping (including that LN1's new zero cells, block_len+3len .. block_len+5len, are
  actually folded), the matrix-product sumchecks, and the pinning of the constant-one cell.
