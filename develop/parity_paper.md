# Behavioral Parity Verification for Cross-Language Reimplementations of Data-Science Toolkits

*Draft foundation for a scientific article. Builds on the single canonical three-layer parity
standard recorded in [`parity.md`](parity.md) (identical across all five Python ports) and each
repository's execution record [`parity_result.md`](parity_result.md). Case studies are drawn from
the DAL toolkits — `daltoolbox`/`pydaltoolbox`, `tspredit`/`pytspredit`, `harbinger`/`pyharbinger`,
`daltoolboxdp`/`pydaltoolboxdp`, and `heimdall`/`dalheimdall` — and every result is reproducible
from each repository's `develop/parity/`.*

---

## Abstract

Reimplementing a scientific software package in another language (here, porting R toolkits to
Python) raises a sharp instance of the **test-oracle problem**: how do we know the port computes
*the same thing* as the original, when stochasticity, differing library defaults, distinct
numerical backends, and divergent output conventions make two *correct* programs legitimately
disagree? We formalize **parity** as a **three-layer** operational contract — **design/API parity**
(1:1 public API surface mapping, naming conventions, and ownership boundaries), **behavioral
parity** (differential testing against the reference implementation), and **documentation, credit,
and examples parity** (matched scientific citations/DOIs, zero prohibited phrasing, 1:1 executable
examples, and dynamic README badges) — and contribute a reproducible engineering ritual (*frozen
input*, *decision-level invariant*, *disagreement taxonomy*, and *committed guard*) that turns
each verified comparison into a permanent regression test.
We distinguish two relationship profiles — **reimplementation** (independent code) and
**delegation** (a bridge to the same engine) — and show the second admits a far stricter,
bit-exact bar. Applying the method across five toolkit pairs uncovered genuine defects on **both
sides**, including latent bugs in the mature R originals, demonstrating that parity testing is
not only a port-validation technique but a bidirectional quality instrument. We situate the work
in the literatures on differential, metamorphic, and characterization testing, N-version
programming, and floating-point reproducibility, and relate it to large successful cross-language
conformance efforts (Apache Arrow, Protocol Buffers, Unicode/ICU, statsmodels).

---

## 1. Introduction: the oracle problem for ports

A **port** claims to compute "the same thing" as a reference implementation. Validating that
claim is a special case of what Barr et al. call the **test-oracle problem** [Barr2015]: for most
non-trivial computations we lack an independent specification of the correct output, so we cannot
simply assert `output == expected`. For a port, however, a *candidate* oracle already exists — the
reference implementation itself. This reframes validation as **differential testing** [McKeeman1998]:
run both implementations on identical inputs and investigate every disagreement.

The difficulty is that, in data science and machine learning, two *correct* implementations
disagree for at least four benign reasons:

1. **Stochasticity.** Train/test splits, random initialization, cross-validation folds, and
   stochastic optimizers make two correct runs differ.
2. **Default divergence.** Libraries wrapping "the same" method differ in defaults (pre-pruning,
   scaling, penalty strength, number of restarts) that silently change results.
3. **Backend numerics.** Different solvers (IRLS vs. L-BFGS), spline formulations, or
   floating-point evaluation orders produce different-but-valid outputs [Goldberg1991; IEEE754].
4. **Structural conventions.** Two libraries may define the *output object itself* differently
   (e.g., association rules with single- vs. multi-item consequents).

The task is to separate these four benign sources from the fifth, malignant one: **a defect in
the port — or in the original — that makes the two implementations compute genuinely different
things.** The central methodological claim of this work is that this separation can be made
*systematic, evidenced, and permanent*.

---

## 2. Background and related work

**Differential testing** [McKeeman1998] drives two or more programs with the same input and
treats divergence as a signal. It underlies landmark compiler-testing systems: Csmith generates
random C programs and cross-checks compilers [Yang2011], while Equivalence Modulo Inputs (EMI)
mutates programs in ways that must preserve behavior [Le2014]. Our setting is the degenerate but
common case of *two* programs that are meant to be equivalent by construction.

**The oracle problem** [Barr2015] surveys how testing proceeds without a perfect oracle;
differential and metamorphic approaches are its two principal pseudo-oracle families.
**Metamorphic testing** [Chen1998; Segura2016] asserts *relations* between outputs (e.g.,
`transform ∘ inverse_transform = identity`) rather than exact values; we use it for the benign
classes where exact equality is unavailable (round-trips, agreeing regimes).

**Characterization / golden-master testing** [Feathers2004] pins the current behavior of a
system as the contract. Our committed JSON references are golden masters — but golden masters
*produced by the reference implementation*, not merely snapshots of the port, which is what makes
them an oracle rather than a tautology. **Snapshot testing** is the same idea in modern tooling.

**Property-based testing** [Claessen2000] checks invariants over generated inputs; we borrow its
discipline of stating an invariant rather than an example, and of shrinking a failure to a
minimal case (our "bisect to the smallest primitive").

**N-version programming** [Avizienis1985] builds reliability from independent implementations.
Its most important empirical finding for us is Knight and Leveson's demonstration that
independently developed versions exhibit **correlated failures** [Knight1986]: independence does
not guarantee that a majority is right. This is the theoretical root of our rule **"the reference
is not ground truth"** — agreement is necessary but not sufficient, and the original can be the
one that is wrong.

**Floating-point reproducibility.** Exactness across languages is bounded by IEEE-754 semantics
and evaluation order [Goldberg1991; IEEE754]; different BLAS kernels, reductions, or summation
orders legitimately perturb results. We therefore tie each tolerance to the *mechanism* rather
than using one global epsilon.

**Successful large-scale conformance efforts** show the pattern at industrial scale:
- **Apache Arrow** runs cross-language *integration tests* (the `archery` harness) that round-trip
  data through every language binding to guarantee a single in-memory format.
- **Protocol Buffers** ships a **conformance test suite** that every implementation must pass.
- **Unicode/ICU** distribute conformance data files (normalization, collation) against which
  implementations are checked.
- **SQLite** maintains an exceptionally large, portable test harness as the contract for its
  behavior across platforms.
- In statistics specifically, **statsmodels** validates its estimators numerically against **R**,
  **Stata**, and **SAS**; **SciPy** checks special functions against analytic/reference values;
  and R's own `all.equal()` institutionalizes *tolerant* comparison. Our contribution is to make
  this discipline **reproducible and committed per release** for a family of R→Python ports, with
  an explicit taxonomy for adjudicating disagreement.

---

## 3. Principles

We define **behavioral parity** operationally: on *identical inputs*, the two implementations
produce outputs that are either **(a)** numerically equal up to a documented, mechanism-tied
tolerance, or **(b)** different only through an explicitly **characterized, benign mechanism**
(stochastic, default, numeric, or structural) that does not change the method's meaning.

Six principles follow.

- **P1 — Freeze the input.** Comparison is meaningful only on byte-for-byte identical data in
  identical order. Generate the dataset/split/stream once, export it to a neutral format (CSV),
  and have both sides read the same bytes. This removes RNG, ordering, and sampling from the
  comparison; everything downstream is attributable to the implementations.
- **P2 — Compare decisions, not representations.** Choose the *coarsest output that still reflects
  the method's decision*: test metric, selected feature *set*, partition *agreement*, rule *set*
  with measures, or — for deterministic transforms — the full output matrix. This is robust to
  cosmetic differences (column order, label ids, print order) yet sensitive to real behavior.
- **P3 — Classify before fixing.** Every disagreement is labelled: *exact*, *benign-stochastic*,
  *benign-numeric/solver*, *weak-default*, *structural*, or *real defect*.
- **P4 — Evidence every benign verdict.** "Approximate" is a *claim that must be supported* — by an
  agreeing regime, a controlled seed, or a derived formula — never a refuge for an uninvestigated
  gap.
- **P5 — Fix defects on both sides; the reference is not ground truth.** A genuine bug is repaired
  in the port *and* in the original (with the maintainer's consent), because parity means
  *agreement after both are correct* [Knight1986]. A fix to a shared primitive is re-checked
  wherever it is reused (ripple verification).
- **P6 — Lock the outcome.** Each resolved comparison becomes a permanent guard test with a
  tolerance matched to its mechanism — tight for deterministic code, loose for stochastic/backend
  cases — so the parity cannot silently rot.

### The disagreement taxonomy (verdict legend)

`exact` (≤~1e-9, deterministic) · `near-exact` (≤~1e-3, same method/float path) · `backend`
(params match, solver differs) · `stochastic` (algorithm + noise scale faithful, values differ) ·
`quality` (adaptive method → compare the outcome) · `value-wise` (deterministic transform,
element-for-element) · `selected-set` (the decision set, not its order) · `structural` (differing
output definitions; shared sub-structure asserted) · `++` (an algorithmic improvement; gate =
beats the baseline) · `✨` (new interface; no counterpart) · `🐞` (bug fixed on both sides) ·
`bridge-exact` (bit-for-bit over a delegation bridge; Profile D only).

---

## 4. Method: the committed-parity ritual

For each family of components we commit three reproducible artifacts in the port repository,
under `develop/parity/`:

1. a **generator** `<family>.R` that loads the reference R package, reads the frozen input, and
   writes a reference file;
2. a **committed reference** `<family>_ref.json` (so the test suite is **R-free at run time**); and
3. a **guard** `tests/test_quality_<family>.py` that loads the reference and asserts the
   decision-level invariant at a mechanism-tied tolerance.

This makes the comparison *reproducible* (anyone can regenerate the reference directly from the R
generator via `jsonlite::write_json`), *fast and portable* (the committed JSON means CI needs no
R), and *permanent* (every JSON-backed guard follows the uniform `_REF` + `_load()` +
`pytest.mark.skipif(not _REF.exists(), ...)` idiom).

### Three-layer parity and Norm vs. Execution separation

Across all five repositories we separate the **normative standard** (`develop/parity.md`, kept
byte-for-byte identical across all five Python ports and referenced by all five R repositories)
from the **per-package execution record** (`develop/parity_result.md`). The standard covers
**three tightly coupled layers**:

1. **Design/API parity** — the 1:1 public symbol mapping (`snake_case` S3 constructors →
   `PascalCase` classes, S3 generics → instance methods), porting category (wrapper, native
   mirror, canonical `++` back-implementation, new interface), and cross-package ownership
   boundaries.
2. **Behavioral parity** — the frozen-input differential verification, disagreement taxonomy,
   and committed R-free numeric guards (`tests/test_quality_<family>.py`).
3. **Documentation, credit, and examples parity** — enforced by a separate contract guard
   (`tests/test_quality_contract.py`), verifying `__all__` completeness, zero prohibited phrasing
   in docstrings, mandatory `Parameters:`/`References:`/`Porting:` sections, dynamic README badges
   (no hardcoded version strings), and 1:1 rendered example citations.

Separating **norm** (`parity.md`) from **execution** (`parity_result.md`) prevents multi-document
drift while keeping every package's evidence auditable in a single file.

### Two relationship profiles

- **Profile R — reimplementation.** R and Python are independent code (`daltoolbox`, `tspredit`,
  `harbinger`, `heimdall`). The achievable bar is mechanism-tied: `exact` for deterministic code,
  looser for stochastic/backend. Independence makes the comparison a genuine cross-check, but also
  invites correlated-failure caution [Knight1986].
- **Profile D — delegation / bridge.** The R package **delegates to the Python port** over the
  same engine (`daltoolboxdp` calls `pydaltoolboxdp`'s `torch` classes through `reticulate`).
  Because both sides run the *same* code, the bar is *stricter*, not looser: **bit-for-bit
  (`0.0`) or `1e-7`**, with an extra **bridge gate** (call the same published class both directly
  and through the bridge) that isolates conversion/marshalling defects.

### Figure 1 — The parity verification workflow

```mermaid
flowchart TD
    A[Freeze input once -> CSV] --> B[Both sides read identical bytes]
    B --> C[Compute decision-level invariant on each side]
    C --> D{Invariants agree<br/>within mechanism-tied tol?}
    D -- yes --> L[Record EXACT / near-exact<br/>lock with a guard]
    D -- no --> E[Classify the disagreement]
    E --> F{Which class?}
    F -- stochastic --> G[Seed or repeat;<br/>show mean-zero / agreeing regime]
    F -- numeric / backend --> H[Find a regime where they DO agree;<br/>match params, accept solver gap]
    F -- weak default --> I[Fix the weaker side's default]
    F -- structural --> J[Assert shared sub-structure;<br/>characterize the extra]
    F -- real defect --> K[Bisect to smallest primitive;<br/>instrument; fix BOTH sides;<br/>re-check the ripple]
    G --> M{Evidenced?}
    H --> M
    I --> M
    J --> M
    K --> M
    M -- yes --> L
    M -- no --> E
    L --> N[Committed guard + runnable generator<br/>+ frozen input]
```

### Figure 2 — The committed artifact architecture

```mermaid
flowchart LR
    subgraph RT[Reference, R]
      P[R package] --> GEN["develop/parity/&lt;family&gt;.R<br/>(load_all + frozen input)"]
    end
    FI[(frozen input CSV)] --> GEN
    GEN --> REF[("develop/parity/&lt;family&gt;_ref.json<br/>committed, R-free at test time")]
    subgraph PY[Port, Python]
      REF --> G[tests/test_quality_&lt;family&gt;.py]
      MOD[Python module] --> G
      FI --> G
      G --> V{tol by mechanism:<br/>exact / near / backend / stochastic}
    end
```

---

## 5. Cross-project application

The method is applied uniformly across five toolkit pairs; `parity.md` in each repository holds
the authoritative per-family matrix. Representative findings:

- **`daltoolbox` → `pydaltoolbox` (Profile R).** Six families verified (`19/19` parity guards
  green), with `featsel.R`, `patterns_apriori.R`, and `transforms.R` emitting their committed
  `*_ref.json` directly via `jsonlite::write_json`. **Seven fixes**, three of them on the
  **reference**: a GLM prediction *inversion* (`cla_glm`, latent for years because the example
  happened to order classes favorably), a weak `kmeans` `nstart` default, and a one-hot
  output-set convention; plus port-side fixes (decision-tree pre-pruning via `mindev`, a DBSCAN
  k-distance off-by-one and its curvature detector, and a PCA sample-vs-population SD).
- **`tspredit` → `pytspredit` (Profile R).** Nine families committed as JSON-backed guards. A
  silent transform bug in the R `ts_norm_none` x-path — invisible downstream because it only
  shifted every score — was found by writing the reference, and fixed in R; a `ts_arimax` `xreg`
  scoping regression was likewise surfaced by the act of generating a reference. An algorithmic
  improvement (`ARIMA++`, CV-order selection) is held to a **`++` gate**: it must beat the
  baseline on real data, and the horizon-matched-CV finding is its evidence.
- **`harbinger` → `pyharbinger` (Profile R).** Seven event-detection families (anomalies, change
  points, motifs/discords, clustering, online streaming, datasets; 63+ parity guards) committed as
  JSON-referenced guards, including a latent right-closed-bin histogram fix and native `++`
  rereadings (strucchange++, forecast++, ocp++, Matrix Profile Keogh++, GARCH++, DTW+DBA,
  AMOC/BinSeg/PELT) validated against the SoftED-F1 `++` gate (eliminating 9/9 external algorithm
  dependencies in R).
- **`daltoolboxdp` → `pydaltoolboxdp` (Profile D).** Ten deep-learning families (including seven
  post-1.0.0 architectures: GRU, TCN, N-BEATS, PatchTST, Tabular ResNet, FT-Transformer, TranAD)
  verified **bit-for-bit / `1e-7`** (`bridge-exact`) through the three-gate protocol (legacy
  backend → new class; Python-direct → R-via-`reticulate`; scientific invariant), the strictest
  bar in the project — precisely because delegation *must* reproduce identically. JSON references
  live in the Python repo while `daltoolboxdp` bridge gates live in the R repo (`events_reticulate.R`
  lives in Python as it orchestrates `harbinger` R contracts).
- **`heimdall` → `dalheimdall` (Profile R).** The port initially had **no** R-parity harness, only
  mathematical checks against SciPy. Building the ritual committed thirteen detectors as exact or
  characterized guards (error-based DDM/EDDM/HDDM/ECDD/CUSUM; ADWIN; PageHinkley; KL-distance; the
  incremental-KS detector, *exact under a shared seed*; Bayesian online change point; DDE
  feature-drift; LBDD — discovered **exact**; MCDD — characterized **backend**). Writing the first
  reference immediately flushed out a documentation defect (five docstrings advertised a
  `drifter_output` column the implementation does not produce, matching the R behavior) — the
  oracle-building act exercising the port, exactly as the method predicts.

A recurring, important observation: **the act of writing a parity reference exercises the
reference implementation** and repeatedly surfaces *latent bugs in the mature R originals*. Parity
testing is therefore bidirectional quality assurance, not merely port validation.

---

## 6. Threats to validity

- **Dataset difficulty.** Easy datasets saturate every method and hide default/scaling bugs; we
  prefer inputs that *stress* the mechanism (heterogeneous feature scales, injected drift).
- **Single-frozen-input luck.** A frozen input removes variance but may be unrepresentative;
  where cheap, repeat over several frozen inputs.
- **Tolerance choice.** Too tight is flaky across versions; too loose misses regressions. Tying
  tolerance to the mechanism (P6) is a mitigation, not a guarantee.
- **Correlated correctness.** Agreement can be a *shared* mistake [Knight1986]; where stakes are
  high we add an independent check (an analytic value, SciPy, or a second dataset).
- **Cross-language stochasticity.** Some components are irreducibly non-reproducible across
  languages (e.g., a detector that samples with R's RNG vs. NumPy's); for these, exact parity is
  the *wrong* target and an agreeing-regime/distributional check is used instead.
- **Reference drift.** The reference evolves; regenerating committed references is part of release
  hygiene.

---

## 7. Discussion and lessons

1. **Freeze first.** The single most common false alarm is input variance; the first naive
   comparison (each side on its own split) manufactured an illusory "R is better" that dissolved
   on a shared split.
2. **Compare decisions.** Comparing representations manufactures thousands of cosmetic
   "differences" (iteration order, label ids) that bury the real ones.
3. **Benign is a claim, not an excuse.** Every benign verdict carries evidence; this is the
   discipline that keeps "approximate" honest.
4. **The reference is not ground truth.** Three of the port fixes in one toolkit landed in the
   *original*; several latent R bugs were found only by generating references.
5. **Delegation raises the bar.** When the R side merely bridges to the Python engine, "the same
   result" is mandatory and bit-exact — a qualitatively stricter and simpler contract than
   independent reimplementation.
6. **Commit the ritual.** A verified comparison that is not committed rots; the generator + frozen
   input + committed reference + guard make parity a durable, reproducible artifact.
7. **Separate norm from execution across all three parity layers.** Keeping one identical
   three-layer normative standard (`parity.md`) across all ports while recording package-specific
   evidence in `parity_result.md` — and isolating docstring/citation/export checks into
   `test_quality_contract.py` — eliminates multi-document drift and keeps design, behavior, and
   documentation enforceable in CI.

---

## 8. References (draft bibliography)

- [Avizienis1985] Avizienis, A. (1985). *The N-Version Approach to Fault-Tolerant Software.* IEEE
  Transactions on Software Engineering, SE-11(12), 1491–1501.
- [Barr2015] Barr, E. T., Harman, M., McMinn, P., Shahbaz, M., & Yoo, S. (2015). *The Oracle
  Problem in Software Testing: A Survey.* IEEE TSE, 41(5), 507–525.
- [Chen1998] Chen, T. Y., Cheung, S. C., & Yiu, S. M. (1998). *Metamorphic Testing: A New Approach
  for Generating Next Test Cases.* Tech. Report HKUST-CS98-01.
- [Claessen2000] Claessen, K., & Hughes, J. (2000). *QuickCheck: A Lightweight Tool for Random
  Testing of Haskell Programs.* ICFP.
- [Feathers2004] Feathers, M. (2004). *Working Effectively with Legacy Code.* Prentice Hall.
  (Characterization tests.)
- [Goldberg1991] Goldberg, D. (1991). *What Every Computer Scientist Should Know About
  Floating-Point Arithmetic.* ACM Computing Surveys, 23(1), 5–48.
- [IEEE754] IEEE (2019). *IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019).*
- [Knight1986] Knight, J. C., & Leveson, N. G. (1986). *An Experimental Evaluation of the
  Assumption of Independence in Multiversion Programming.* IEEE TSE, 12(1), 96–109.
- [Le2014] Le, V., Afshari, M., & Su, Z. (2014). *Compiler Validation via Equivalence Modulo
  Inputs.* PLDI.
- [McKeeman1998] McKeeman, W. M. (1998). *Differential Testing for Software.* Digital Technical
  Journal, 10(1), 100–107.
- [Segura2016] Segura, S., Fraser, G., Sánchez, A. B., & Ruiz-Cortés, A. (2016). *A Survey on
  Metamorphic Testing.* IEEE TSE, 42(9), 805–824.
- [Yang2011] Yang, X., Chen, Y., Eide, E., & Regehr, J. (2011). *Finding and Understanding Bugs in
  C Compilers (Csmith).* PLDI.

**Software/engineering exemplars cited in §2:** Apache Arrow integration tests; Protocol Buffers
conformance suite; Unicode/ICU conformance data; the SQLite test harness; `statsmodels` validation
against R/Stata/SAS; SciPy special-function reference tests; R `all.equal()` tolerant comparison.

> *Note.* Citations are given in enough detail to be located; verify each against its canonical
> source before submission, and add DOIs/venue pages per the target venue's style.
