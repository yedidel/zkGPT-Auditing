"""Machine checks for the zkGPT circuit gadgets (src/neuralNetwork.cpp).

For each gadget we check three properties, given the bounds that the range
checks and the earlier layers place on its inputs and auxiliary values:

  no-wrap      every zero-checked gate equation, evaluated on integers inside
               the bounds, has absolute value below the BN254 scalar-field
               modulus r, so the equation holding in the field implies it
               holds over the integers (interval arithmetic, exact Python
               integers). Where a bound is only valid in a case (e.g. a
               boolean selector), the case split is justified by "guard"
               equations that are themselves checked on the full box;
  uniqueness   for fixed inputs, no two assignments of the auxiliary values
               that satisfy the integer equations and the ranges give
               different outputs (Z3, UNSAT expected);
  spec         every satisfying assignment gives the output of the gadget's
               specification (Z3, UNSAT expected for "output != spec").

Uniqueness and spec are over the INTEGERS. They say something about the field
circuit only when no-wrap is OK. Where no-wrap FAILs, field_witnesses() looks
for a concrete field-level counterexample and checks it modulo r.

Every PROVED result is backed by a weakened variant (one range check or gate
dropped) for which the same checker must find a counterexample.

Run:  python gadget_check.py all          (everything, ~40 s, one process per group)
      python gadget_check.py <group>      round | ln | gelu | qk | softmax | core | field
"""
import math
import struct
import sys
import time
from math import isqrt

from z3 import Int, Solver, And, Or, Not, unsat, sat, If, Function, IntSort, Sum

R = 21888242871839275222246405745257275088548364400416034343698204186575808495617
LOG2R = math.log2(R)


def lg(x):
    return math.log2(x) if x > 0 else float("-inf")


# ------------------------------------------------------------------ intervals
class Iv:
    """Closed integer interval with exact arithmetic."""

    def __init__(self, lo, hi=None):
        self.lo, self.hi = (lo, lo if hi is None else hi)

    @staticmethod
    def of(x):
        return x if isinstance(x, Iv) else Iv(x)

    def __add__(self, o):
        o = Iv.of(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-Iv.of(o))

    def __rsub__(self, o):
        return Iv.of(o) - self

    def __mul__(self, o):
        o = Iv.of(o)
        p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return Iv(min(p), max(p))

    __rmul__ = __mul__

    def absmax(self):
        return max(abs(self.lo), abs(self.hi))


def isum(xs):
    out = 0
    for x in xs:
        out = out + x
    return out


# ------------------------------------------------------------------ gadget
class Gadget:
    """inputs/aux: dict name -> (lo, hi) inclusive bounds; outputs: names in aux;
    eqs: dict label -> (env -> expression that must equal 0);
    extra: list of env -> z3 constraint;
    spec: env -> list of z3 constraints defining the intended outputs;
    cases: list of (label, {name: (lo, hi)}) bound overrides for the no-wrap
           check of the non-guard equations; guards: labels of the equations
           that justify the case split (checked on the full box);
    funcs: names of uninterpreted unary functions (public tables), shared by
           both copies in the uniqueness check;
    nowrap_only: no auxiliary freedom, only the no-wrap check applies."""

    def __init__(self, name, inputs, aux, outputs, eqs, spec=None, extra=(), cases=None,
                 guards=(), funcs=(), nowrap_only=False, note="", splits=None, lemmas=(),
                 nowrap_forms=None):
        self.name, self.inputs, self.aux, self.outputs = name, inputs, aux, outputs
        self.eqs, self.spec, self.extra = eqs, spec, list(extra)
        self.cases, self.guards, self.funcs = cases, set(guards), list(funcs)
        self.nowrap_only, self.note = nowrap_only, note
        # splits: optional exhaustive case split for the uniqueness query, a list
        # of functions (env1, env2) -> z3 constraint whose disjunction is valid.
        # The query is UNSAT iff every case is UNSAT.
        self.splits = splits
        # lemmas: (label, env -> z3 constraint). Each is first proved to follow from
        # the constraints (UNSAT of constraints and not lemma); the proved lemmas are
        # then added to the uniqueness and spec queries (compositional proof).
        self.lemmas = list(lemmas)
        self._lemmas_ok = None
        # nowrap_forms: label -> env -> expression with the SAME integer value as
        # eqs[label] under the guard equations (e.g. a wire replaced by the
        # range-checked cell a guard equates it to). Used only by no_wrap(); Z3
        # always uses the gate form in eqs.
        self.nowrap_forms = nowrap_forms or {}

    def no_wrap(self):
        if any(b is None for bb in {**self.inputs, **self.aux}.values() for b in bb):
            return None, 0, "unbounded variable (weakened/abstract model)"
        box = {k: Iv(*b) for k, b in {**self.inputs, **self.aux}.items()}
        worst, where = 0, ""
        if self.cases is None:
            for lab, e in self.eqs.items():
                v = Iv.of(e(box)).absmax()
                if v > worst:
                    worst, where = v, lab
            return worst < R, worst, where
        for lab in self.guards & set(self.eqs):
            v = Iv.of(self.eqs[lab](box)).absmax()
            if v > worst:
                worst, where = v, lab
        for clab, ov in self.cases:
            env = dict(box)
            env.update({k: Iv(*b) for k, b in ov.items()})
            for lab, e in self.eqs.items():
                if lab in self.guards:
                    continue
                v = Iv.of(self.nowrap_forms.get(lab, e)(env)).absmax()
                if v > worst:
                    worst, where = v, f"{lab} [{clab}]"
        return worst < R, worst, where

    def _vars(self, suffix):
        return {k: Int(k + suffix) for k in self.aux}

    def _funcs(self):
        return {f: Function(f, IntSort(), IntSort()) for f in self.funcs}

    def _constrain(self, s, env, with_lemmas=True, field=None):
        """field: None for integer equations; a suffix string for field-level
        equations eq == k*r with a fresh unbounded integer k per equation
        (all variables are integers inside their range checks)."""
        for k, (lo, hi) in {**self.inputs, **self.aux}.items():
            if lo is not None:
                s.add(env[k] >= lo)
            if hi is not None:
                s.add(env[k] <= hi)
        for lab, e in self.eqs.items():
            if field is None:
                s.add(e(env) == 0)
            else:
                s.add(e(env) == Int(f"k_{lab}{field}") * R)
        for x in self.extra:
            s.add(x(env))
        if with_lemmas and self.lemmas:
            assert self.prove_lemmas(), f"{self.name}: a lemma is not proved"
            for _, l in self.lemmas:
                s.add(l(env))

    def prove_lemmas(self, timeout_ms=120000):
        if self._lemmas_ok is None:
            self._lemmas_ok = True
            for lab, l in self.lemmas:
                s = Solver()
                s.set("timeout", timeout_ms)
                env = {**{k: Int(k) for k in self.inputs}, **self._funcs(), **self._vars("")}
                self._constrain(s, env, with_lemmas=False)
                s.add(Not(l(env)))
                r = s.check()
                print(f"   lemma [{lab}]: {'PROVED' if r == unsat else r}", flush=True)
                self._lemmas_ok &= (r == unsat)
        return self._lemmas_ok

    def uniqueness(self, timeout_ms=120000, field=False):
        if self.nowrap_only:
            return None, None
        s = Solver()
        s.set("timeout", timeout_ms)
        ins = {k: Int(k) for k in self.inputs}
        fn = self._funcs()
        e1 = {**ins, **fn, **self._vars("_1")}
        e2 = {**ins, **fn, **self._vars("_2")}
        self._constrain(s, e1, field="_1" if field else None, with_lemmas=not field)
        self._constrain(s, e2, field="_2" if field else None, with_lemmas=not field)
        s.add(Or([e1[o] != e2[o] for o in self.outputs]))
        if not self.splits:
            r = s.check()
            return r, (s.model() if r == sat else None)
        s.push()
        s.add(Not(Or([c(e1, e2) for c in self.splits])))     # the split is exhaustive
        assert s.check() == unsat, "case split not exhaustive"
        s.pop()
        verdict = unsat
        for c in self.splits:
            s.push()
            s.add(c(e1, e2))
            r = s.check()
            if r == sat:
                return r, s.model()
            if r != unsat:
                verdict = r
            s.pop()
        return verdict, None

    def matches_spec(self, timeout_ms=120000, field=False):
        if self.spec is None or self.nowrap_only:
            return None, None
        s = Solver()
        s.set("timeout", timeout_ms)
        env = {**{k: Int(k) for k in self.inputs}, **self._funcs(), **self._vars("")}
        self._constrain(s, env, field="" if field else None, with_lemmas=not field)
        s.add(Not(And(self.spec(env))))
        r = s.check()
        return r, (s.model() if r == sat else None)


def _fmt(r, m, expect_unsat=True):
    if r is None:
        return "-"
    if r == unsat:
        return "PROVED" if expect_unsat else "no counterexample (checker did NOT fire)"
    if r == sat:
        mm = {str(d): m[d] for d in m.decls() if d.arity() == 0}
        short = ", ".join(f"{k}={v}" for k, v in sorted(mm.items())[:8])
        return ("COUNTEREXAMPLE" if expect_unsat else "COUNTEREXAMPLE (expected)") + f" {{{short}}}"
    return "UNKNOWN"


RESULTS = []


def check(g, weakened=False):
    t = time.time()
    ok, worst, where = g.no_wrap()
    u, um = g.uniqueness()
    sp, sm = g.matches_spec()
    nw = ("n/a" if ok is None else
          f"{'OK' if ok else 'FAIL'} (max |eq| < 2^{lg(worst + 1):.1f}{', at ' + where if not ok else ''})")
    line = (f"{'[weakened] ' if weakened else ''}{g.name}: no-wrap={nw}, "
            f"uniqueness={_fmt(u, um, not weakened)}, spec={_fmt(sp, sm, not weakened)}"
            f"  [{time.time() - t:.1f}s]")
    print(line, flush=True)
    RESULTS.append((g.name, weakened, ok, worst, u, sp))
    return ok, u, sp


def fires(g):
    """A weakened variant: the checker must find a counterexample."""
    _, u, sp = check(g, weakened=True)
    if not (u == sat or sp == sat):
        print(f"   !!! weakened variant '{g.name}' did not fire", flush=True)


# ------------------------------------------------------------------ constants
# search() of neuralNetwork.cpp:906-922, replicated in double precision;
# float arguments are rounded to float32 where the C++ code passes floats.
def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def search(scale):
    mind, be, bc = 1e9, None, None
    for e in range(-10, 11):
        for c in range(1, 801):
            s = math.pow(2, e) * c
            if abs(s - scale) < mind:
                mind, be, bc = abs(s - scale), e, c
    return be, bc


def derive_constants():
    C = {}
    ie, ic = search(0.01)                                   # calcInputLayer
    C["input"] = (ie, ic)
    sy = math.pow(2, ie) * ic
    real_cn_in = 768
    e1, c1 = search(1.0 * math.sqrt(real_cn_in) / sy)        # ln_checker_layer1 (cw=1, ew=0)
    e2, c2 = search(math.pow(2, -8) * 1 / sy)               # (cb=1, eb=-8)
    C["ln"] = dict(e1=e1, c1=c1, e2=e2, c2=c2, m=max(1, -e1, -e2), n=real_cn_in)
    cA = f32(ic)                                            # create(): c_A=input_c, e_A=input_e
    scale = f32(f32(f32(cA * f32(1.0)) / f32(7.0)) * math.pow(2, ie + (-10) - (-8)))
    m, c = search(scale)
    C["round"] = dict(c=c, m=m, scale=scale)
    SQ = f32(math.pow(2, -8) * 7)                          # pow(2,e_C)*c_C
    St = f32(math.pow(2, -9))
    e, c = search(f32(f32(SQ * SQ) / St))                   # softmax_layer_1
    C["sm_t"] = dict(e1=e, c1=c, ep=max(-e - 1, 0))
    e, c = search(f32(SQ / f32(math.pow(1, -8))))           # softmax_layer_2 (Sy = pow(1,-8) = 1)
    C["sm_S"] = dict(e1=e, c1=c, ep=max(-e, 1))
    # GeLU: literal arguments in create() (neuralNetwork.cpp gelu_checker_layer1 call)
    ea, ca, eb, cb, ec, cc, ed, cd, ex, cx, ey, cy = -8, 48, -8, 217, -8, 252, -8, 615, -8, 7, -8, 3
    m1 = max(0, -ec, -eb - ex, -ea - 2 * ex, ex - ey)
    m2 = max(0, -ed, -ex)
    C["gelu"] = dict(
        C1=cx * (1 << m1),
        C2=(1 << (ea + 2 * ex + m1)) * cx * ca * cx * cx,
        C3=(1 << (eb + ex + m1)) * cx * cb * cx,
        C4=cx * cc * (1 << (ec + m1)),
        C5=(1 << (ey - ex + m1)) * cy,
        C6=cd * (1 << (ed + m2)),
        C7=cx * (1 << (ex + m2)),
        m1=m1, m2=m2)
    return C


CONST = derive_constants()

# ------------------------------------------------------------------ bounds
X64 = (-(1 << 63), (1 << 63) - 1)       # range_check_signed
U64 = (0, (1 << 64) - 1)                # lasso_range_indices
GE1 = (1, 1 << 64)                      # range_check_ge1
W_MAX = 65535                           # verifier: weight table entries in [0, 65536)
FC_INNER = 4096                         # largest padded inner dimension (channel_in of FC 3: 2304 -> 4096)
P_BOUND = FC_INNER * (1 << 63) * W_MAX  # |FC output| for range-checked signed-64 activations
LEN = 32                                # padded sequence length (len = 30 -> 32)
E_MAX = 1 << 20                         # exp table: max(round(exp(-t/2^9) * 2^20), 1), padded with 1
T_SIZE = 1 << 20                        # padded exp-table size: t in [0, 2^20)
HSIZE = 64


# ================================================================== rounding
# roundLayer (neuralNetwork.cpp, gates "-A^2 ... -s"): with kA = c*2^(m+M+1),
# h = 2^M (M = max(-m,0)), D = kA*p - 2^(M+1)*q, the zero-checked cell is
#   (h^2 - h)*one - D^2 - D - s   ==   (h + D)(h - D - 1) - s   (one = 1).
# Ranges: s in [0,2^64) (Round.s), q signed 64 (Round.q).
def round_gadget(c, m, variant=None):
    M = max(-m, 0)
    kA = c * (1 << (m + M + 1))
    h, B = 1 << M, 1 << (M + 1)
    aux = {"q": X64, "s": U64}

    def gate(e):
        D = kA * e["p"] - B * e["q"]
        if variant == "closed":          # the pre-fix gate s = 4^M - x^2 (closed interval)
            return (1 << (2 * M)) - D * D - e["s"]
        return h * h - h - D * D - D - e["s"]

    if variant == "no-s-range":
        aux["s"] = (None, None)

    def spec(e):  # round half up: q = floor(c 2^m p + 1/2)
        return [B * e["q"] <= kA * e["p"] + h, kA * e["p"] + h < B * (e["q"] + 1)]

    return Gadget(f"round(c={c},m={m}{',' + variant if variant else ''})",
                  inputs={"p": (-P_BOUND, P_BOUND)}, aux=aux, outputs=["q"],
                  eqs={"s": gate}, spec=spec)


def round_gadget_sym(m):
    """c symbolic over its whole search() range [1, 800], one exponent m."""
    M = max(-m, 0)
    K, B, h = 1 << (m + M + 1), 1 << (M + 1), 1 << M

    def gate(e):
        D = e["c"] * K * e["p"] - B * e["q"]
        return h * h - h - D * D - D - e["s"]

    def spec(e):
        return [B * e["q"] <= e["c"] * K * e["p"] + h, e["c"] * K * e["p"] + h < B * (e["q"] + 1)]

    return Gadget(f"round(c in [1,800], m={m})",
                  inputs={"p": (-P_BOUND, P_BOUND), "c": (1, 800)},
                  aux={"q": X64, "s": U64}, outputs=["q"], eqs={"s": gate}, spec=spec)


# ------------------------------------------------------------------ rounding core
# Every rounding gadget (round, LN qy, GeLU y, softmax t, softmax S) has the
# form  term1 = H + D, term2 = H - 1 - D, D = Z - 2H*q, term1*term2 = d >= 0.
# This lemma covers all constants at once (Z any integer, H >= 1 any integer).
def rounding_core(variant=None):
    lo = 1 if variant != "H>=0" else 0

    def eq(e):
        D = e["Z"] - 2 * e["H"] * e["q"]
        return (e["H"] + D) * (e["H"] - 1 - D) - e["d"]

    def spec(e):
        return [2 * e["H"] * e["q"] <= e["Z"] + e["H"], e["Z"] + e["H"] < 2 * e["H"] * (e["q"] + 1)]

    return Gadget(f"rounding-core(Z, H>={lo} arbitrary){',' + variant if variant else ''}",
                  inputs={"Z": (None, None), "H": (lo, None)},
                  aux={"q": (None, None), "d": (0, None)}, outputs=["q"], eqs={"prod": eq}, spec=spec)


# ================================================================== LayerNorm
# ln_checker_layer1/2/3. Per row i (n = 768 real columns):
#   sum  = sum_co x_co                       (zero cell, LN1)
#   a_co = n*x_co - sum                      (wire, LN1)
#   f1 = sigma^2 + sigma - B, f2 = B - sigma^2 + sigma - 1   (wires, LN1)
#   f1*f2 - d1 = 0 ;  sum_co a_co^2 + 1 - B = 0               (zero cells, LN2)
#   term1 = 2^m sigma qy - Z + H - 1, term2 = Z - 2^m sigma qy + H  (wires, LN2)
#     Z = 2^(e1+m) c1 qw a + 2^(e2+m) c2 qb sigma, H = 2^(m-1) sigma
#   term1*term2 - d2 = 0 ; d2 - lo - 2^64 hi = 0              (zero cells, LN3)
# Ranges: d1 U64, sigma >= 1 (GE1), qy X64, lo/hi U64. B, sum are val0 cells
# pinned by their zero cell (no range check); qw, qb are committed model values.
LN = CONST["ln"]
LN_N = LN["n"]
A_MAX = (LN_N - 1) * (1 << 64)                 # |a| = |(n-1) x_i - sum_{j!=i} x_j|
B_MAX = 1 + LN_N * A_MAX * A_MAX
SIG_FIX = 53                                    # proposed fix: sigma <= 2^53


def ln_defs():
    """sum, a, B: no auxiliary freedom (each is pinned by one zero cell)."""
    n = LN_N

    def e_sum(e):
        return isum([e["x"]] * n) - e["sum"]

    def e_B(e):
        return isum([e["a"] * e["a"]] * n) + 1 - e["B"]

    return Gadget("LN sum/a/B definitions (n=768)",
                  inputs={"x": X64, "a": (-A_MAX, A_MAX)},
                  aux={"sum": (-n * (1 << 63), n * (1 << 63)), "B": (1, B_MAX)},
                  outputs=[], eqs={"sum": e_sum, "B": e_B}, nowrap_only=True)


SIG_W = 11       # LN fix in the code: w = 2^11 (sigma - 1) in U64, i.e. sigma <= 2^53
SIG_CAP = 1 << (64 - SIG_W)


def _ln_w_eq(e):
    # LN1 zero cell block_len+3len+i: w - 2^11 sigma + 2^11 * one
    return e["w"] - (1 << SIG_W) * e["sigma"] + (1 << SIG_W)


def ln_sigma(variant="actual"):
    """variant 'actual': the gates in the code (LN1 f1, f2 wires, w and e1 zero
    cells; LN2 d1 zero cell). 'pre-fix': without the w and e1 cells (the
    encoding before the fix). 'sigma>=0': actual gates with the ge1 check
    on sigma replaced by U64 (must fire)."""
    actual = variant != "pre-fix"
    sig = (0, 1 << 64) if variant == "sigma>=0" else GE1
    aux = {"sigma": sig, "d1": U64}
    if variant == "no-d1-range":
        aux["d1"] = (None, (1 << 64) - 1)

    def f1(e):
        return e["sigma"] * e["sigma"] + e["sigma"] - e["B"]

    def f2(e):
        return e["B"] - e["sigma"] * e["sigma"] + e["sigma"] - 1

    eqs = {"d1": lambda e: f1(e) * f2(e) - e["d1"]}
    cases, guards, forms = None, [], {}
    if actual:
        aux["w"] = (None, None) if variant == "no-w-range" else U64
        aux["e1"] = U64
        eqs["w"] = _ln_w_eq
        # LN1 zero cell block_len+4len+i: e1 - sigma^2 - sigma + B
        eqs["e1"] = lambda e: e["e1"] - e["sigma"] * e["sigma"] - e["sigma"] + e["B"]
        guards = ["w", "e1"]
        cases = [("sigma <= 2^53 (w), f1 = e1 (e1 eq)", {"sigma": (sig[0], SIG_CAP)})]
        # f1 = e1 as integers (guard 'e1'), f2 = 2 sigma - 1 - f1 identically.
        forms = {"d1": lambda e: e["e1"] * (2 * e["sigma"] - 1 - e["e1"]) - e["d1"]}

    def spec(e):  # sigma = round(sqrt(B)): sigma^2 - sigma + 1 <= B <= sigma^2 + sigma, sigma >= 1
        s_ = e["sigma"]
        return [s_ >= 1, s_ * s_ - s_ + 1 <= e["B"], e["B"] <= s_ * s_ + s_]

    return Gadget(f"LN sigma({variant})", inputs={"B": (1, B_MAX)}, aux=aux, outputs=["sigma"],
                  eqs=eqs, spec=spec, cases=cases, guards=guards, nowrap_forms=forms)


def ln_qy(variant="actual", e1=None, c1=None, e2=None, c2=None, sym_c=False, sym_all=False):
    """variant 'actual': LN2 term1/term2 wires, LN3 product and limb-split cells,
    plus the w cell bounding sigma. 'pre-fix': without the w cell.
    'no-hi-range': actual gates without the range check on hi (must fire).
    a is taken at its loosest bound |a| <= 767*2^64 in every variant.
    sym_all: one model covering every search() result at once: K1 = 2^(e1+m) c1 and
    K2 = 2^(e2+m) c2 symbolic in [1, 2^20 * 800], hm = 2^(m-1) symbolic in [1, 2^9]
    (a superset: m = max(1,-e1,-e2) <= 10, e+m <= 20, c <= 800)."""
    e1 = LN["e1"] if e1 is None else e1
    c1 = LN["c1"] if c1 is None else c1
    e2 = LN["e2"] if e2 is None else e2
    c2 = LN["c2"] if c2 is None else c2
    m = max(1, -e1, -e2)
    P1, P2 = 1 << (e1 + m), 1 << (e2 + m)
    actual = variant != "pre-fix"
    aux = {"qy": X64, "lo": U64, "hi": U64, "d2": (0, (1 << 128) - 1)}
    ins = {"a": (-A_MAX, A_MAX), "sigma": GE1, "qw": (0, W_MAX), "qb": (0, W_MAX)}
    if sym_c:
        ins["c1"] = (1, 800)
        ins["c2"] = (1, 800)
    if sym_all:
        ins["K1"] = (1, (1 << 20) * 800)
        ins["K2"] = (1, (1 << 20) * 800)
        ins["hm"] = (1, 1 << 9)
    if variant == "no-hi-range":
        aux["hi"] = (None, (1 << 64) - 1)
        aux["d2"] = (None, (1 << 128) - 1)

    def Z(e):
        if sym_all:
            return e["K1"] * e["qw"] * e["a"] + e["K2"] * e["qb"] * e["sigma"]
        k1 = P1 * (e["c1"] if sym_c else c1)
        k2 = P2 * (e["c2"] if sym_c else c2)
        return k1 * e["qw"] * e["a"] + k2 * e["qb"] * e["sigma"]

    def hm(e):
        return e["hm"] if sym_all else (1 << (m - 1))

    def t1(e):
        return 2 * hm(e) * e["sigma"] * e["qy"] - Z(e) + hm(e) * e["sigma"] - 1

    def t2(e):
        return Z(e) - 2 * hm(e) * e["sigma"] * e["qy"] + hm(e) * e["sigma"]

    eqs = {"split": lambda e: e["d2"] - e["lo"] - (1 << 64) * e["hi"],
           "d2": lambda e: t1(e) * t2(e) - e["d2"]}
    guards = ["split"]
    case = {}
    if actual:
        aux["w"] = (None, None) if variant == "no-w-range" else U64
        eqs["w"] = _ln_w_eq
        guards.append("w")
        case = {"sigma": (1, SIG_CAP)}

    def spec(e):
        H2 = 2 * hm(e) * e["sigma"]
        return [H2 * e["qy"] <= Z(e) + hm(e) * e["sigma"],
                Z(e) + hm(e) * e["sigma"] < H2 * (e["qy"] + 1)]

    cs = "[1,800]" if sym_c else None
    nm = (f"LN qy(K1,K2 in [1,2^20*800], 2^(m-1) in [1,2^9]: all search() results,{variant})" if sym_all else
          f"LN qy(e1={e1},c1={cs or c1},e2={e2},c2={cs or c2},m={m},{variant})")
    return Gadget(nm,
                  inputs=ins, aux=aux, outputs=["qy"], eqs=eqs, spec=spec,
                  cases=[("d2 = lo + 2^64 hi" + (", sigma <= 2^53 (w)" if actual else ""), case)],
                  guards=guards)


def ln_qy_sweep(variant, z3=False):
    """no-wrap (and, with z3=True, uniqueness/spec) of the qy gadget for every
    (e1, e2) in [-10,10]^2 with c1, c2 symbolic in [1, 800]."""
    worst, at, bad = 0, None, []
    for e1 in range(-10, 11):
        for e2 in range(-10, 11):
            g = ln_qy(variant, e1=e1, e2=e2, sym_c=True)
            ok, w, _ = g.no_wrap()
            if w > worst:
                worst, at = w, (e1, e2)
            if z3:
                u, _ = g.uniqueness(timeout_ms=60000)
                sp, _ = g.matches_spec(timeout_ms=60000)
                if u != unsat or sp != unsat:
                    bad.append(((e1, e2), str(u), str(sp)))
    return worst, at, bad


# ================================================================== GeLU
# gelu_checker_layer1/2/3 with the literal constants of create().
#   LN-style cells (GELU_1, zero region from 2*block_len):
#     abs + 1 - d1 ; -(C6+1) + (2C6+1) t + C7 abs - 2 C7 abs t - d2 ; t^2 - t ; q^2 - abs^2
#   GELU_2 wires: term1 = (C5-1) + 2C5 y - C1 abs - C1 q + C4 (abs t) + C2 (abs t) q^2 - C3 q^2 t
#                 term2 = C5 - 2C5 y + C1 abs + C1 q - C4 (abs t) - C2 (abs t) q^2 + C3 q^2 t
#   GELU_3: term1*term2 - d3.
# Ranges: d1, d2, d3, abs U64; y X64; q (input) X64 (Round.q). t: booleanity gate.
G = CONST["gelu"]


def gelu(variant=None):
    C1, C2, C3, C4, C5, C6, C7 = (G[k] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"))
    aux = {"abs": U64, "t": (0, 1), "d1": U64, "d2": U64, "d3": U64, "y": X64}
    if variant == "no-abs-range":
        # without the range check on abs, d1 = abs + 1 in [0, 2^64) still gives abs >= -1
        aux["abs"] = (-1, (1 << 64) - 1)

    def term1(e):
        q2 = e["q"] * e["q"]
        at = e["abs"] * e["t"]
        return (C5 - 1) + 2 * C5 * e["y"] - C1 * e["abs"] - C1 * e["q"] + C4 * at + C2 * at * q2 - C3 * q2 * e["t"]

    def term2(e):
        return 2 * C5 - 1 - term1(e)   # gates of term2 are the negation plus C5 (no -1)

    eqs = {
        "dt1": lambda e: e["abs"] + 1 - e["d1"],
        "dt2": lambda e: -(C6 + 1) + (2 * C6 + 1) * e["t"] + C7 * e["abs"] - 2 * C7 * e["abs"] * e["t"] - e["d2"],
        "t2": lambda e: e["t"] * e["t"] - e["t"],
        "abs": lambda e: e["q"] * e["q"] - e["abs"] * e["abs"],
        "d3": lambda e: term1(e) * term2(e) - e["d3"],
    }
    if variant == "no-abs-gate":
        del eqs["abs"]
    if variant == "no-d2-range":
        aux["d2"] = (None, (1 << 64) - 1)

    def spec(e):
        q = e["q"]
        a = If(q < 0, -q, q)
        t = If(C7 * a <= C6, 1, 0)
        X = C1 * q + C1 * a + t * (-C2 * a * a * a + C3 * a * a - C4 * a)
        return [2 * C5 * e["y"] <= X + C5, X + C5 < 2 * C5 * (e["y"] + 1)]

    amax_t1 = C6 // C7          # t = 1 and d2 = C6 - C7 abs >= 0  ->  abs <= 87
    lemmas = []
    if "abs" in eqs and variant == "no-abs-range":
        lemmas.append(("abs = |q| or (abs = -1, |q| = 1)", lambda e: Or(
            e["abs"] == If(e["q"] < 0, -e["q"], e["q"]),
            And(e["abs"] == -1, Or(e["q"] == 1, e["q"] == -1)))))
    elif "abs" in eqs:
        lemmas.append(("abs = |q|", lambda e: e["abs"] == If(e["q"] < 0, -e["q"], e["q"])))
    if aux["d2"][0] is not None:
        lemmas.append(("t = [C7 abs <= C6]", lambda e: e["t"] == If(C7 * e["abs"] <= C6, 1, 0)))
    alo = aux["abs"][0] if aux["abs"][0] is not None else 0
    return Gadget(f"GeLU(C1..C7={C1},{C2},{C3},{C4},{C5},{C6},{C7}){',' + variant if variant else ''}",
                  inputs={"q": X64}, aux=aux, outputs=["y"], eqs=eqs, spec=spec,
                  cases=[("t=1: abs<=87, |q|<=87", {"t": (1, 1), "abs": (alo, amax_t1), "q": (-amax_t1, amax_t1)}),
                         ("t=0: abs in [88, 2^63]", {"t": (0, 0), "abs": (amax_t1 + 1, 1 << 63)})],
                  guards=["dt1", "dt2", "t2", "abs"],
                  lemmas=lemmas)


# ================================================================== QK
def qk():
    """multi_head_matrix_QK: p = sum_{k<64} Q_ik K_jk, no rounding, no auxiliary value."""
    return Gadget("MHA QK (64-term product, no rounding)",
                  inputs={"Q": X64, "K": X64}, aux={"p": (-HSIZE * (1 << 126), HSIZE * (1 << 126))},
                  outputs=[], eqs={"p": lambda e: isum([e["Q"] * e["K"]] * HSIZE) - e["p"]},
                  nowrap_only=True)


# ================================================================== softmax
# softmax_layer_1/2/3.
P_QK = HSIZE * (1 << 126)                      # |score| from QK


def sm_pmax(L, variant=None):
    """One row of L scores: b_j^2 = b_j, sum b = 1, sum b_j dt1_j = 0, pmax - p_j - dt1_j = 0,
    dt1 in U64. pmax is a val0 cell without range check: its representative is taken as
    p_0 + dt1_0 (equation j=0); the other equations are then integer equations."""
    ins = {f"p{j}": (-P_QK, P_QK) for j in range(L)}
    aux = {f"b{j}": (0, 1) for j in range(L)}
    aux.update({f"dt1_{j}": U64 for j in range(L)})
    aux["pmax"] = (-P_QK, P_QK + (1 << 64))
    if variant == "no-dt1-range":
        aux.update({f"dt1_{j}": (None, (1 << 64) - 1) for j in range(L)})
    eqs = {}
    for j in range(L):
        eqs[f"bool{j}"] = (lambda j: lambda e: e[f"b{j}"] * e[f"b{j}"] - e[f"b{j}"])(j)
        eqs[f"seg{j}"] = (lambda j: lambda e: e["pmax"] - e[f"p{j}"] - e[f"dt1_{j}"])(j)
    eqs["rowsum"] = lambda e: isum([e[f"b{j}"] for j in range(L)]) - 1
    if variant != "no-rowdot":
        eqs["rowdot"] = lambda e: isum([e[f"b{j}"] * e[f"dt1_{j}"] for j in range(L)])

    def spec(e):
        mx = e["p0"]
        for j in range(1, L):
            mx = If(e[f"p{j}"] > mx, e[f"p{j}"], mx)
        return [e["pmax"] == mx]

    return Gadget(f"softmax pmax(row L={L}){',' + variant if variant else ''}",
                  inputs=ins, aux=aux, outputs=["pmax"] + [f"dt1_{j}" for j in range(L)],
                  eqs=eqs, spec=spec)


def sm_t(c1=None, e1=None, variant=None, sym_c=False):
    """t = round(c (pmax - p_j)), E = T[t]. term1 = H + D, term2 = H - 1 - D,
    D = c1 2^(e1+e'+1) dt1 - 2H t, H = 2^e', e' = max(-e1-1, 0); term1*term2 - dt2 = 0
    (SOFTMAX_2 'now' cell); dt2 U64; (t, E) in the exp-table lookup: t in [0, 2^20), E = T[t]."""
    e1 = CONST["sm_t"]["e1"] if e1 is None else e1
    c1 = CONST["sm_t"]["c1"] if c1 is None else c1
    ep = max(-e1 - 1, 0)
    K, H = 1 << (e1 + ep + 1), 1 << ep
    ins = {"dt1": U64}
    if sym_c:
        ins["c1"] = (1, 800)
    aux = {"t": (0, T_SIZE - 1), "dt2": U64, "E": (1, E_MAX)}
    if variant == "no-dt2-range":
        aux["dt2"] = (None, (1 << 64) - 1)

    def A(e):
        return (e["c1"] if sym_c else c1) * K * e["dt1"]

    def eq(e):
        D = A(e) - 2 * H * e["t"]
        return (H + D) * (H - 1 - D) - e["dt2"]

    extra = [lambda e: e["E"] == e["T"](e["t"])]

    def spec(e):
        return [2 * H * e["t"] <= A(e) + H, A(e) + H < 2 * H * (e["t"] + 1),
                e["E"] == e["T"](e["t"])]

    nm = f"softmax t,E(c1={'[1,800]' if sym_c else c1},e1={e1},e'={ep}){',' + variant if variant else ''}"
    return Gadget(nm, inputs=ins, aux=aux, outputs=["t", "E"], eqs={"dt2": eq}, spec=spec,
                  extra=extra, funcs=["T"])


def sm_sumE():
    return Gadget("softmax sumE = sum_j E_j (row <= 32)",
                  inputs={"E": (1, E_MAX)}, aux={"sumE": (1, LEN * E_MAX)}, outputs=[],
                  eqs={"sumE": lambda e: isum([e["E"]] * LEN) - e["sumE"]}, nowrap_only=True)


def sm_Q():
    return Gadget("softmax Q = sum_k V_k E_k (row <= 32)",
                  inputs={"V": X64, "E": (1, E_MAX)}, aux={"Q": (-LEN * (1 << 63) * E_MAX, LEN * (1 << 63) * E_MAX)},
                  outputs=[], eqs={"Q": lambda e: isum([e["V"] * e["E"]] * LEN) - e["Q"]}, nowrap_only=True)


Q_MAX = LEN * (1 << 63) * E_MAX


def sm_S(c1=None, e1=None, variant=None, sym_c=False):
    """S = round(c Q / sumE). term1 = A + H - 2H S (= H + D), term2 = H - 1 - D,
    A = c1 2^(e1+e') Q, H = 2^(e'-1) sumE, e' = max(-e1, 1);
    SOFTMAX_3: term1*term2 - d3 = 0, d3 - lo - 2^64 hi = 0; lo, hi U64; S X64."""
    e1 = CONST["sm_S"]["e1"] if e1 is None else e1
    c1 = CONST["sm_S"]["c1"] if c1 is None else c1
    ep = max(-e1, 1)
    K = 1 << (e1 + ep)
    ins = {"Q": (-Q_MAX, Q_MAX), "sumE": (1, LEN * E_MAX)}
    if sym_c:
        ins["c1"] = (1, 800)
    aux = {"S": X64, "lo": U64, "hi": U64, "d3": (0, (1 << 128) - 1)}
    if variant == "no-hi-range":
        aux["hi"] = (None, (1 << 64) - 1)
        aux["d3"] = (None, (1 << 128) - 1)

    def A(e):
        return (e["c1"] if sym_c else c1) * K * e["Q"]

    def H(e):
        return (1 << (ep - 1)) * e["sumE"]

    def eq(e):
        t1 = A(e) + H(e) - (1 << ep) * e["S"] * e["sumE"]
        t2 = H(e) - A(e) + (1 << ep) * e["S"] * e["sumE"] - 1
        return t1 * t2 - e["d3"]

    eqs = {"split": lambda e: e["d3"] - e["lo"] - (1 << 64) * e["hi"], "d3": eq}

    def spec(e):
        return [2 * H(e) * e["S"] <= A(e) + H(e), A(e) + H(e) < 2 * H(e) * (e["S"] + 1)]

    nm = f"softmax S(c1={'[1,800]' if sym_c else c1},e1={e1},e'={ep}){',' + variant if variant else ''}"
    return Gadget(nm, inputs=ins, aux=aux, outputs=["S"], eqs=eqs, spec=spec,
                  cases=[("d3 = lo + 2^64 hi", {})], guards=["split"])


# ================================================================== field witnesses
def ln_row_forgery(time_budget=120):
    """A concrete LayerNorm row (n = 768 inputs x, signed 64-bit) and an
    assignment of every LN auxiliary value that satisfies all LN zero cells
    modulo r and every LN range check, with qy_0 != round(...). The forged
    element uses a wrapped product: term2 = -t < 0, term1 = 2H - 1 + t,
    term1*term2 = -(k r - d2) == d2 (mod r), d2 in [0, 2^128)."""
    n, m = LN_N, LN["m"]
    K1, K2 = (1 << (LN["e1"] + m)) * LN["c1"], (1 << (LN["e2"] + m)) * LN["c2"]
    qw = qb = 1                                     # the committed LN parameters (read_layer_norm)
    n2 = n * n
    t0 = time.time()
    sig = (1 << 54) + 12345
    while time.time() - t0 < time_budget:
        sig += 2
        if sig % 3 == 0 or math.gcd(sig, 4 * LN["c1"]) != 1:
            continue
        H = (1 << (m - 1)) * sig
        sp = 2 * H - 1
        for k in (1, 2, 3):
            N = k * R
            t = (isqrt(sp * sp + 4 * N) - sp) // 2       # largest t with t(t+sp) <= N
            if (t + H + K2 * sig) % (1 << m):
                continue
            d2 = N - t * (t + sp)
            if not 0 <= d2 < (1 << 128):
                continue
            rhs = (-(t + H + K2 * sig)) >> m
            ab = (rhs * pow(K1 >> m, -1, sig)) % sig     # K1*a0 == -(t+H+K2 sig) (mod 2H)
            for a0 in (ab, ab - sig):
                qy0 = (t + H + K1 * a0 + K2 * sig) // (2 * H)
                if not X64[0] <= qy0 <= X64[1]:
                    continue
                Treq = (-n * (a0 * a0 % n)) % n2         # sum a^2 == -n S^2 (mod n^2), S == -a0 (mod n)
                for B0, sgn in ((sig * sig + sig - 1, -1), (sig * sig - sig, 1)):
                    e = ((B0 - Treq) if sgn < 0 else (Treq - B0)) % n2
                    T = B0 - e if sgn < 0 else B0 + e
                    B = T + 1
                    d1 = (sig * sig + sig - B) * (B - sig * sig + sig - 1)
                    if not 0 <= d1 < (1 << 64):
                        continue
                    for w in range(8):
                        S = (-a0) % n + n * w
                        x0 = (a0 + S) // n
                        Sp = S - x0
                        num = T - a0 * a0 + 2 * n * S * (S - x0) - (n - 1) * S * S
                        if num % n2:
                            continue
                        rem = num // n2 - Sp * Sp
                        if rem < 0 or rem % 2:
                            continue
                        x = _ln_complete_row(x0, Sp, rem // 2, n)
                        if x is None:
                            continue
                        return _ln_verify_row(x, sig, B, d1, qy0, qw, qb, K1, K2, m, k)
    return None


def _ln_complete_row(x0, Sp, half, n):
    """x_1 = Sp, then pairs (w, -w) with sum of w^2 = half (greedy squares)."""
    ws, r = [], half
    while r > 0:
        w = isqrt(r)
        ws.append(w)
        r -= w * w
    if 1 + 2 * len(ws) > n - 1:
        return None
    x = [x0, Sp]
    for w in ws:
        x += [w, -w]
    x += [0] * (n - len(x))
    return x


def _ln_verify_row(x, sig, B, d1, qy0, qw, qb, K1, K2, m, k):
    n = len(x)
    F = lambda v: v % R
    S = sum(x)
    a = [n * xi - S for xi in x]
    H = (1 << (m - 1)) * sig
    rep = {"k": k, "sigma": sig, "B": B, "d1": d1}
    ok = all(X64[0] <= xi <= X64[1] for xi in x)
    # LN1 zero cell (sum), LN2 zero cells (B, d1)
    ok &= F(sum(x) - S) == 0
    ok &= F(sum(ai * ai for ai in a) + 1 - B) == 0
    f1, f2 = sig * sig + sig - B, B - sig * sig + sig - 1
    ok &= F(f1 * f2 - d1) == 0 and U64[0] <= d1 <= U64[1] and GE1[0] <= sig <= GE1[1]
    sigma_ok = sig * sig - sig + 1 <= B <= sig * sig + sig
    qys, honest = [], []
    for i, ai in enumerate(a):
        Z = K1 * qw * ai + K2 * qb * sig
        qh = (Z + H) // (2 * H)
        q = qy0 if i == 0 else qh
        t1 = (1 << m) * sig * q - Z + H - 1
        t2 = Z - (1 << m) * sig * q + H
        d2 = F(t1 * t2)                          # the value the prover writes
        lo, hi = d2 & ((1 << 64) - 1), d2 >> 64
        ok &= hi <= U64[1] and F(t1 * t2 - d2) == 0 and F(d2 - lo - (1 << 64) * hi) == 0
        ok &= X64[0] <= q <= X64[1]
        if i == 0:
            rep.update(qy_forged=q, qy_honest=qh, d2_forged=d2, term1=t1, term2=t2, a0=ai, lo=lo, hi=hi)
        qys.append(q)
    rep["all_checks_pass_mod_r"] = bool(ok)
    rep["sigma_is_round_sqrt_B"] = sigma_ok
    rep["max_abs_x_log2"] = round(lg(max(abs(v) for v in x)), 2)
    rep["x0"], rep["x1"] = x[0], x[1]
    return rep


def ln_sigma_wrap():
    """A wrapped solution of the sigma sub-system alone (B as input): sigma in [1, 2^64],
    d1 in [0, 2^64), (sigma^2+sigma-B)(B-sigma^2+sigma-1) == d1 (mod r), sigma != round(sqrt B).
    Construction: u = B - sigma^2 - sigma, u(u + 2 sigma - 1) + d1 = k r."""
    for k in range(1, 200):
        N = k * R
        U = isqrt(N)
        rho = N - U * U
        for j in (1, 3, 5):
            W = j * U - rho
            if W < 0:
                continue
            tau = (isqrt(j * j + 4 * W) - j) // 2
            while tau * tau + j * tau < W:
                tau += 1
            d = tau * tau + j * tau - W
            sig = tau + (j + 1) // 2
            if not (0 <= d < (1 << 64) and 1 <= sig <= (1 << 64)):
                continue
            u = U - tau
            B = sig * sig + sig + u
            if B > B_MAX:
                continue
            f1, f2 = sig * sig + sig - B, B - sig * sig + sig - 1
            assert (f1 * f2 - d) % R == 0
            return dict(k=k, sigma=sig, B=B, d1=d, B_log2=round(lg(B), 2),
                        round_sqrt_B=(isqrt(4 * B) + 1) // 2,
                        sigma_is_round_sqrt_B=sig * sig - sig + 1 <= B <= sig * sig + sig)
    return None


# ================================================================== drivers
def run_round():
    rc = CONST["round"]
    print(f"-- round: code constants c={rc['c']}, m={rc['m']} (scale {rc['scale']:.6g})")
    check(round_gadget(rc["c"], rc["m"]))
    fires(round_gadget(3, -2, "closed"))
    fires(round_gadget(rc["c"], rc["m"], "no-s-range"))
    for m in range(-10, 11):
        check(round_gadget_sym(m))


def run_core():
    print("-- rounding core lemma (all rounding gadgets, all constants)")
    check(rounding_core())
    fires(rounding_core("H>=0"))


def check_field(g):
    """Field-level uniqueness/spec: every zero cell == k*r (k free integer), all
    variables integers inside their range checks. UNSAT = PROVED in the field."""
    t = time.time()
    u, um = g.uniqueness(field=True)
    sp, sm = g.matches_spec(field=True)
    print(f"{g.name} [FIELD, eq = k*r]: uniqueness={_fmt(u, um)}, spec={_fmt(sp, sm)}  [{time.time() - t:.1f}s]",
          flush=True)
    return u, sp


def pinned_field_check(g, pins):
    """Field-level satisfiability of g's constraints with some variables pinned
    to the values of a known witness (no new witness is searched for)."""
    s = Solver()
    s.set("timeout", 120000)
    env = {**{k: Int(k) for k in g.inputs}, **g._funcs(), **g._vars("")}
    g._constrain(s, env, field="", with_lemmas=False)
    for k, v in pins.items():
        s.add(env[k] == v)
    return s.check()


def run_ln():
    print(f"-- LayerNorm: constants {LN}  (input scale {CONST['input']})")
    print("   encoding: the ACTUAL gates of ln_checker_layer1/2/3, including the w and e1 cells")
    check(ln_defs())
    check(ln_sigma("actual"))
    check(ln_qy("actual"))
    w, at, _ = ln_qy_sweep("actual")
    print(f"   LN qy (actual) no-wrap, every (e1,e2) in [-10,10]^2, c1,c2 in [1,800]: "
          f"max |eq| < 2^{lg(w + 1):.1f} at (e1,e2)={at} -> {'OK' if w < R else 'FAIL'}")
    check(ln_qy("actual", sym_all=True))
    check_field(ln_sigma("actual"))
    check_field(ln_qy("actual"))
    # The ge1 check on sigma is now implied by the w cell: w = 2^11 (sigma - 1) in U64.
    check(ln_sigma("sigma>=0"))
    print("-- LayerNorm weakened variants (integer level)")
    fires(ln_sigma("no-d1-range"))
    fires(ln_qy("no-hi-range"))
    print("-- LayerNorm pre-fix encoding (integer proofs hold, but no-wrap FAILs; it fires at field level")
    print("   on the old witness, see the 'field' group)")
    check(ln_sigma("pre-fix"))
    check(ln_qy("pre-fix"))
    w, at, _ = ln_qy_sweep("pre-fix")
    print(f"   LN qy (pre-fix) no-wrap over the search() range: max |eq| < 2^{lg(w + 1):.1f} at (e1,e2)={at}"
          f" -> {'OK' if w < R else 'FAIL'}")


def run_gelu():
    print(f"-- GeLU: constants {G}")
    check(gelu())
    # Not a weakening that should fire: with d1 = abs + 1 >= 0 the range check on
    # abs is redundant for y (abs = -1 at q = +-1 gives the same y).
    check(gelu("no-abs-range"))
    fires(gelu("no-abs-gate"))
    fires(gelu("no-d2-range"))


def run_qk():
    print("-- MHA QK")
    check(qk())


def run_softmax():
    print(f"-- softmax: t constants {CONST['sm_t']}, S constants {CONST['sm_S']}")
    for L in range(1, 33):   # every causal row length
        check(sm_pmax(L))
    fires(sm_pmax(3, "no-dt1-range"))
    fires(sm_pmax(3, "no-rowdot"))
    check(sm_t())
    fires(sm_t(variant="no-dt2-range"))
    for e1 in range(-10, 11):
        check(sm_t(e1=e1, sym_c=True))
    check(sm_sumE())
    check(sm_Q())
    check(sm_S())
    fires(sm_S(variant="no-hi-range"))
    for e1 in range(-10, 11):
        check(sm_S(e1=e1, sym_c=True))


def run_field():
    print("-- field-level witnesses for the PRE-FIX LayerNorm (old instances, regenerated deterministically)")
    w = ln_sigma_wrap()
    print(f"   sigma sub-system wrap (pre-fix): {w}")
    t = time.time()
    rep = ln_row_forgery()
    print(f"   full LN row forgery (pre-fix, {time.time() - t:.1f}s): "
          f"{ {k: v for k, v in rep.items() if k not in ('lo', 'hi')} }")
    print("-- the old witnesses against the ACTUAL (fixed) gates")
    # 1. direct evaluation of the new cells
    sig, B = rep["sigma"], rep["B"]
    wv = ((1 << SIG_W) * (sig - 1)) % R             # w is forced by its zero cell
    e1v = (sig * sig + sig - B) % R                 # e1 is forced by its zero cell
    print(f"   row forgery: w = 2^11 (sigma - 1) = 2^{lg(wv):.2f} -> LN.w range check "
          f"{'PASSES' if wv < (1 << 64) else 'VIOLATED'}; e1 = sigma^2 + sigma - B = {e1v} -> LN.e1 range check "
          f"{'PASSES' if e1v < (1 << 64) else 'VIOLATED'}")
    ws, wB = w["sigma"], w["B"]
    wv2 = ((1 << SIG_W) * (ws - 1)) % R
    e1v2 = (ws * ws + ws - wB) % R
    print(f"   sigma-wrap witness: w = 2^{lg(wv2):.2f} -> LN.w {'PASSES' if wv2 < (1 << 64) else 'VIOLATED'}; "
          f"e1 = 2^{lg(e1v2):.2f} -> LN.e1 {'PASSES' if e1v2 < (1 << 64) else 'VIOLATED'}")
    # 2. field-level SMT (every zero cell == k*r), old witness values pinned
    pins_qy = {"a": rep["a0"], "sigma": sig, "qw": 1, "qb": 1, "qy": rep["qy_forged"],
               "d2": rep["d2_forged"], "lo": rep["lo"], "hi": rep["hi"]}
    pins_sig = {"B": B, "sigma": sig, "d1": rep["d1"]}
    for nm, g, pins in (("LN qy", ln_qy, pins_qy), ("LN sigma", ln_sigma, pins_sig)):
        pre = pinned_field_check(g("pre-fix"), pins)
        act = pinned_field_check(g("actual"), pins)
        print(f"   {nm}, row-forgery values pinned: pre-fix gates {pre} (witness valid), "
              f"actual gates {act} {'(infeasible)' if act == unsat else '(!!)'}")
    act = pinned_field_check(ln_qy("no-w-range"), pins_qy)
    print(f"   LN qy, row-forgery values pinned, actual gates without the LN.w range check: {act}"
          f" {'(weakened variant fires: the w range check is what excludes it)' if act == sat else '(!!)'}")
    pins_w = {"B": wB, "sigma": ws, "d1": w["d1"]}
    pre = pinned_field_check(ln_sigma("pre-fix"), pins_w)
    act = pinned_field_check(ln_sigma("actual"), pins_w)
    print(f"   LN sigma, sigma-wrap values pinned: pre-fix gates {pre}, actual gates {act}"
          f" {'(infeasible)' if act == unsat else '(!!)'}")
    # 3. the forgery window in general: sigma >= 2^53.8 is needed for the d2 wrap,
    #    but the actual gates allow sigma <= 2^53 only (w); field-level SMT:
    g = ln_qy("actual")
    s = Solver()
    s.set("timeout", 120000)
    env = {**{k: Int(k) for k in g.inputs}, **g._vars("")}
    g._constrain(s, env, field="", with_lemmas=False)
    s.add(env["sigma"] > SIG_CAP)
    print(f"   actual LN qy gates with sigma > 2^53 (field level): {s.check()} (expected unsat)")


GROUPS = {"round": run_round, "core": run_core, "ln": run_ln, "gelu": run_gelu,
          "qk": run_qk, "softmax": run_softmax, "field": run_field}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        # one process per group: Z3's run time depends on the shared context
        import subprocess
        for name in GROUPS:
            subprocess.run([sys.executable, __file__, name], check=True)
    else:
        GROUPS[which]()
