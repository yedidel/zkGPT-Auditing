# Reproduction manifest

This file pairs the frozen upstream snapshot with the corrected fork, and gives
the exact commands, parameters, and expected outputs for every number this
artifact contributes to the paper. It is written so that a reader can see what
each run produces without executing anything, and execute it if they wish.

Everything below was checked against the source tree in this repository. Where a
value depends on hardware, the machine is stated.

---

## 1. The two trees being compared

| | Upstream baseline | Corrected fork |
|---|---|---|
| Source | Zenodo [`10.5281/zenodo.14727819`](https://doi.org/10.5281/zenodo.14727819) | this repository |
| File | `zktransformer.zip`, 668,493 bytes | — |
| md5 | `e2d0a05dd4e4c5b1a3dfae42436ff698` | — |
| Deposited | 23 January 2025 | — |
| Range enforcement | `FILTER = 65535` mask in `verifier.cpp` | Surge + Unstructured Lasso |
| Lookup commitment | none | Hyrax, opened by the verifier |
| Memory checking | none | Spice |

`src/main_demo_llm.cpp` in this repository is byte-identical to the copy in the
deposit, which fixes the baseline unambiguously. A second upstream distribution
exists on GitHub and is **not** the same code; see the comparison table in
[`README.md`](README.md) before comparing any number against it.

[`zkGPT_repro.ipynb`](zkGPT_repro.ipynb) performs the download, verifies the md5
against the value published by Zenodo, and asserts that the resulting tree is
the deposit rather than the GitHub variant before building.

---

## 2. Build

```bash
./llm.sh
```

`llm.sh` runs `build.sh` (which configures CMake in `cmake-build-release` with
`-DCMAKE_BUILD_TYPE=Release`), builds the `demo_llm_run` target, and launches
it. To build without running:

```bash
./build.sh
cmake --build ./cmake-build-release --target demo_llm_run -- -j6
```

The binary is produced at:

```
./cmake-build-release/src/demo_llm_run
```

Dependency: `mcl` must be present at `3rd/mcl`. The Zenodo deposit does not
vendor it; the notebook fetches it, or clone it manually into `3rd/`.

---

## 3. Headline cost measurements (the paper's zkGPT cost table)

```bash
LASSO_ADV_TEST=HONEST ./cmake-build-release/src/demo_llm_run
```

Default configuration is GPT-2: 12 transformer blocks, 12 attention heads,
hidden dimension 768, sequence length 64. Use `LASSO_ADV_TEST=HONEST` for the
baseline headline run: it exercises the full corrected Lasso pipeline with no
tampering and prints `All verification passed!!`. The bare invocation (no
`LASSO_ADV_TEST`) currently segfaults in a separate default code path after
printing `Verification fail, phase1, circuit 3, current bit 0`; it is not the
headline measurement, and fixing that legacy path is left for a later cleanup.

**Numbers reported in the paper.** The paper's cost table (zkGPT fork against
the release) is a later measurement than the table below, on the GPT-2-shaped
circuit with 12 blocks, 12 heads and a nonzero input of 30 rows of 768 values,
on one machine. The fork column is this branch's commit d323f70. Its release
column carries the one-line completeness fix described in the paper, adds back
the weight commitment that the release's printed total leaves out, and books
the GKR verifier's predicate work as verifier time, as the fork does:

| Metric | Release | Corrected fork | Ratio |
|---|---|---|---|
| Total prover time | 58.0 s | 342.3 s | 5.9x |
| Verifier time | 5.2 s | 12.7 s | 2.4x |
| Total proof size | 743 kB | 2,242 kB | 3.0x |

Three further runs of the same commit on a second A100 instance gave a mean of
334.8 s prover time, 12.4 s verifier time and the same 2,242 kB proof.

The table below is the earlier measurement (2026-11-28), kept for reference.
Use the paper's numbers above. The two tables differ for two reasons. The
earlier fork predates commit d323f70, which added the Fiat-Shamir transcript,
the binding of the lookup and range arguments to the committed witness, the
zero-region constraints, the p_max and sigma bounds and public parameters
rebuilt by the verifier.
The earlier release column used the release's own printed totals, which leave
out the 41 s weight commitment, book the predicate work as prover time, and
count proof bytes at 16 bytes per field element without the input commitment
and the matrix-product sumchecks.

Machine for the earlier numbers: single Lambda Cloud A100-SXM4-40GB instance,
host AMD EPYC CPU, BN254 curve via `mcl-bn254`, 32 OpenMP threads. zkGPT proving
runs on the CPU, so the GPU is not used by this binary.

| Metric | Upstream baseline | Corrected fork | Ratio |
|---|---|---|---|
| Total prover time | 20.7 s | 101.3 s | 4.9x |
| Total verifier time | 0.3 s | 5.2 s | 17x |
| Total proof size | 88.3 kB | 1284.2 kB | 14.5x |

Component split inside the corrected prover total, reported in Appendix A:
Surge prover 49.1 s, Unstructured prover 2.7 s. The overhead is prover-side:
generating the eight grand-product proofs over the 2^23-row memory-checking
tables and committing the witness columns dominates. Verification is cheap
(Surge 4.2 s, Unstructured 0.7 s, plus base GKR), because sum-check
verification is logarithmic and the Hyrax openings are few.

**Most recent reproduction (2026-11-28).** A re-run on the Lambda host
reproduced the proof size exactly (1284.2 kB) and the prover time within a few
percent (~106 s), with verifier time 5.2 s. An earlier version of this
accounting booked the wall-clock of the combined Lasso proving-and-verification
block (dominated by proof GENERATION) as verifier time, reporting ~308 s; that
was a measurement-attribution error, now corrected so that verifier time
reflects verification only.

**Known documentation fault, now corrected.** Earlier revisions of this
repository referred to the binary as `./build/main_zkgpt`. That path never
existed; the target is `demo_llm_run` and it lands under `cmake-build-release`.

**Known fault in the notebook, now corrected.** The notebook previously
retained the upstream 20.7 s figure as its headline output rather than the
corrected measurement, and cloned a repository that has since been removed. It
now fetches the Zenodo deposit and verifies its checksum.

---

## 4. Adversarial validation (paper Appendix C, Table 3)

The corrected pipeline passing on honest input does not by itself show that the
restored checks are evaluated rather than merely wired in. The harness below
tampers with one witness value at a controlled stage and records which
cryptographic guard rejects the run.

```bash
LASSO_ADV_TEST=<SCENARIO> ./cmake-build-release/src/demo_llm_run
```

`LASSO_ADV_SEED` optionally fixes the index of the tampered element; omit it for
a seed drawn from the run.

The binary exits with status 0 whether a proof is accepted or rejected, so the
verdict lives in the log text, not the exit code. An accepted run prints
`All verification passed!!` with `Soundness verdict: SOUND`; a rejected run
prints `PROOF REJECTED: Lasso soundness check failed` with `Soundness verdict:
FAILED` on the failing variant. Parse the log, not `$?`.

| `LASSO_ADV_TEST` | Tamper | Expected outcome |
|---|---|---|
| `HONEST` | none (baseline) | passes, both variants sound |
| `NEG` | inject `-1` into `val[0]` before pre-scan | rejected at Phase A pre-scan (range validation) |
| `WRONG-E` | flip one `E_alpha[k]` after Phase A | rejected by Spice multiset identity |
| `WRONG-DIM` | flip one `dim_alpha[k]` after Phase A | rejected by Spice multiset / discharge |
| `WRONG-CTS` | flip one `read_cts[k]` between memcheck and commit | rejected at Phase E discharge (GKR final claim) |
| `WRONG-FN` | flip one `final_cts[j]` between memcheck and commit | rejected at Phase E discharge (GKR final claim) |
| `WRONG-CTS-POST` | flip one `read_cts[k]` **after** its commitment | rejected at Phase E discharge (GKR final claim) |
| `WRONG-FN-POST` | flip one `final_cts[j]` **after** its commitment | rejected at Phase E discharge (GKR final claim) |
| `WRONG-T-EXP` | flip one `T[j]` before Hyrax commit (Unstructured) | rejected at Unstructured discharge (init multiset) |

The eight tamper scenarios exercise four structurally distinct guard families:
input range validation, Spice multiset identity, GKR final-claim discharge, and
the Unstructured variant's per-multiset leaf reconstruction. A scenario that
passed would indicate a check that is present in the code but never evaluated,
which is the failure mode this harness exists to rule out. The two post-commit
scenarios are rejected at the final-claim discharge rather than at the
commitment: the Hyrax opening that would bind each committed counter is guarded
only by a C++ `assert` that the release build omits and that does not hold on
honest input, so it does not function as a runtime guard. Restoring a working
opening check is left as future work; the top-level verdict now rejects the
proof explicitly whenever any sub-check fails.

### Hyrax generator-initialisation fix (completeness)

The opening guard above is now backed by a working check. `gen_gi` in
`src/hyrax.cpp` previously left its base generator uninitialised (`G1 base;`
with no assignment), so every Pedersen generator `g[i] = base * tmp` and the
blinder were derived from garbage memory. mcl computes `base * tmp` through a
GLV endomorphism decomposition that is used only for larger vectors, which is
why the effect appears at `log_M = 23` and not at the smaller `log_N = 16`
path: on an off-curve garbage point that decomposition returns results that
disagree between code paths, so `Sum R[i]*Tk[i]` and `Sum g[j]*RT[j]` differ
and the binding check rejects even HONEST openings. The result was a
completeness bug: the Surge Hyrax discharge rejected honest input at
`log_M = 23` (all four per-subtable discharges `ok=FALSE`, `PROOF REJECTED`),
while the Section 3 cost numbers were unaffected because they measure the work
of attempting the openings, not the verdict. The one-line fix initialises
`base` to a fixed on-curve generator:

```cpp
mcl::bn::hashAndMapToG1(base, "zkgpt-hyrax-generator-base", 26);
```

On the fixed code the honest run passes (Surge `sound=TRUE`, all four
discharges `ok=TRUE`), and all six `WRONG-*` scenarios still `PROOF REJECTED`,
with `WRONG-CTS-POST` and `WRONG-FN-POST` caught specifically by the Hyrax
opening/binding check, confirming the restored binding enforces rather than
being merely wired in. Rebuild `demo_llm_run` from source after this change; a
stale binary predating the fix masks it.

This harness covers zkGPT end-to-end. The zkLLM fork now carries an
end-to-end adversarial harness for one stage, the skip-connection
(residual-add) proof, built on the corrected 7B fork and mirroring the zkGPT
`LASSO_ADV_TEST` design (env-gated, honest path byte-identical). Under
`ZKLLM_ADV_TEST=FORGE` the prover commits a false residual output
`z' = x + y + e_0` and picks the evaluation point as a root of the error, so the
multilinear-extension linearity check still passes; the forged proof is rejected
by the corrected (binding) verifier at the commit-before-challenge step and
accepted by a verifier that models the released configuration
(`ZKLLM_ADV_TEST=NONBINDING`). This raises the non-binding-transcript finding to
end-to-end evidence, scoped to the skip-connection stage. The fork's other
stages ship no standalone verifier, so the remaining zkLLM findings still rest
on the protocol-to-implementation mapping. The harness, its four-case result
table, and the exact reproduction commands are in the paper's revision notes
(the zkLLM skip-connection forgery write-up) and live in the zkLLM fork
(`netzer-git/zkllm-ccs2024`). The central zkLLM gadget finding (the empty
`zkReLU::prove`) is **additionally confirmed at runtime** by a differential
harness built against the original upstream
(`jvhs0706/zkllm-ccs2024 @ 993311e`), documented in the paper's revision notes
(the zkLLM ReLU proof-of-concept write-up and its CUDA driver `poc_relu.cu`;
available with the paper, not in this repository). That PoC
shows the ReLU gadget emits no proof material and cannot separate an honest from
a forged activation, while a sibling sumcheck in the same codebase rejects a
tampered claim at runtime. A second, self-contained proof of concept
(`zkllm_adaptive_challenge_poc.py`, shipped with the paper's revision notes)
reduces the non-binding-challenge forgery to a four-variable sum-check over the
BLS12-381 scalar field and runs it end-to-end: a prover that fabricates its round
polynomials after the challenge is drawn obtains an accepting transcript for a
false sum under the released configuration (no witness commitment, challenge from
`random_vec()`), and the identical forgery is rejected once the Hyrax commitment
and Fiat-Shamir binding are restored. It demonstrates the mechanism on a
downscaled circuit, not the released GPU pipeline. A *full*-pipeline end-to-end
zkLLM forgery (beyond the single skip-connection stage above) remains out of
scope because the released upstream is prover-only; that residual asymmetry is a
real limitation and is stated as such.

---

## 5. What this manifest does not cover

* The zkLLM measurements (paper Table 1) live in the separate zkLLM fork and
  are reproduced by the executed notebook shipped there.
* The benchmark, the artifact corpus, and the auditor evaluation are separate
  artifacts and are not built from this repository.
* Numbers here are upper bounds from a non-aggregated instantiation. A
  batched or aggregated commitment scheme would reduce the constant factors,
  though not the presence or absence of the enforcement steps themselves.
