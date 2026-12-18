# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for the paper *"A Gaussian-sum Galerkin method for the integral fractional Laplacian on boxes"* (SINUM). It is a reproducibility bundle: driver scripts in `experiments/`, their recorded output in `logs/`, and scripts in `postprocess/` that turn the logs into the paper's tables and TikZ/pgfplots figures. Pure Python/NumPy/SciPy; no build system, package layout, or test suite.

## CRITICAL: the codebase is incomplete and will not run

Every script in `experiments/` imports a four-module solver library that is **not present** in this bundle. Until these files exist in `experiments/`, nothing here can be executed and no result can be regenerated — only the `postprocess/` scripts work, because they parse the committed `logs/`.

| missing module | what the scripts expect from it |
|---|---|
| `gk.py`      | constants `c_heat(s)`, `kappa_tail(s, y0, step)`; `graded_knots(N, mu)` (exact/rational knots); `ygrid_for(s, hmin, step, dig, tail=)`; 1-D helpers `assemble_1d`, `E(t)` |
| `gkp.py`     | `MeshP(knots, p)`: graded P1/P2 (`Q_p`) mesh. Attributes used across scripts: `.x` (rational knots), `.n`, `.nc`, `.ndof`, `.p`, `.hmin`, `.mass`, `.M` (mass), `.K` (stiffness), `.lg`/`.lc` (local-to-global), `.E(t)` (heat-kernel factor matrix) |
| `precond.py` | `eig1d(m)` → `(lam, V)` generalized eigendecomposition of `(K, M)` by one-sided Jacobi (LAPACK `dgejsv`); `pcg(A, F, prec, tol=)` → `(U, iters)`; `Precond` class (`.lam, .V, .dim, .W`) acting as the fractional-power preconditioner `P` |
| `solve3d.py` | matrix-free 3-D operator: module global `step`; `operator(m, Es, ys, s)` → `(matvec, ...)` on `n×n×n` arrays |

If asked to "make it run" or "reproduce results," the first task is reconstructing these four modules from how the scripts call them and from the math in the docstrings — not debugging the existing scripts.

## Running the drivers (once the solver library exists)

Each `experiments/*.py` has a one-line `Usage:` in its module docstring giving positional args; options come from environment variables (`SS`, `TOL`, `DIG`, `STEP`, `ITS`, `RTOL`). Run from inside `experiments/` so the sibling imports resolve. Examples (matching the committed logs):

```bash
cd experiments
python diff2d.py 2 6 8 16 32 64        # Q2, mu=6, nested N; writes to ../logs/diff2d_q2m6.log
python diff2d_lean.py 2 6 128 256      # memory-lean single nested pair for the finest level
python diff3d.py 2 6 8 16 32           # cube version
python eig_p.py 2 2 6 0.5 6 8 16 32 64 # d p mu step nev N...  (LOBPCG eigenvalues)
python cert2d.py 2 6 1e-3 8 16 32      # proved parameter rule vs. production rule
python theta_p2.py 2 32 6 -105 40 5    # factor accuracy vs. multiprecision ref (needs mpmath)
gsum.py                                # run directly: self-check of the prolongation operator
```

The scripts print to stdout; the `logs/*.log` files are captured runs. Naming convention of logs encodes the run: `{experiment}_{q1|q2}{m<mu>}[_<N>|_<variant>].log`.

## Postprocessing (works now, against the committed logs)

```bash
cd postprocess
python table_numbers.py   # errors, rates, Richardson estimates -> the paper's tables
python eig_tab.py         # eigenvalue differences, rates, Richardson limits with uncertainty
python make_figs.py       # writes pgfplots/TikZ sources to ./figs_sinum/*.tex
```

`table_numbers.py` is the shared log parser — `make_figs.py` imports it and falls back to hard-coded tabulated numbers if the logs are absent. Log filenames and the exact `print(...)` line formats in the experiment scripts are a **contract**: the `postprocess/` regexes (`load_diff`, `load_eig`, `load_theta`, `load_cert`) match specific prefixes like `Q{p} mu={mu} N={N} unknowns={n}` and `d={d} Q2 mu=6 N={N} ...`. Changing an experiment's output format silently breaks postprocessing.

## Architecture / the big picture

The method discretizes the integral fractional Laplacian `(-Δ)^s` on a box `(-1,1)^d` and exploits a **tensor-product + Gaussian-sum** structure so that `d`-dimensional work reduces to 1-D objects:

- **Gaussian sum.** `(-Δ)^s` is written as an integral over the heat semigroup and approximated by a trapezoidal sum in `y = log t` with step `eta`: `A_K = c_s · Σ_k w_k E(exp(y_k))`, plus a **tail correction** `kappa_tail · (K⊗M + M⊗K)` that fixes the high-frequency end (see `gsum.Op2`). `E(t)` is the 1-D heat-kernel factor matrix; the node grid `ys` comes from `gk.ygrid_for` / `gsum.grid`.
- **Tensor product.** On the square the operator acts on an `n×n` coefficient array `X` as `SE·X·M + M·X·SE − Σ_k w_k E_k·X·E_k` (`gsum.Op2.__call__`); on the cube `solve3d.operator` does the matrix-free 3-tensor analogue. This never forms the dense `n^d × n^d` matrix.
- **Preconditioner.** `precond.eig1d` diagonalizes the 1-D pencil `(K, M)` once, giving `lam, V`. The fractional-power preconditioner is `P⁻¹` applied in that eigenbasis with weights `W = (lam_i + lam_j + ...)^(−s)` (the `Precond` class / inline `W` in each driver). This makes `P⁻¹A_K` well-conditioned uniformly in mesh and `s`.
- **Meshes.** `gkp.MeshP` on `graded_knots(N, mu)`: `N` cells graded toward the boundary with exponent `mu` (rational knots via `fractions`, so mesh quantities are exact). `Q_1`/`Q_2` = P1/P2 tensor elements. `gsum.prolong(mc, mf)` is the hierarchical prolongation between nested meshes (fine knot `2j` = coarse knot `j`), used to form interlevel differences.

### The two experiment families

1. **Source problem, interlevel differences** (`diff2d`, `diff2d_lean`, `diff3d`). Solve `A_K U = F` (`F = 1`) by preconditioned CG on each level, prolong the coarse solution, and measure `d_N² = a_ref(u_N − I·u_{N/2}, ·)` in three quadrature forms (production step 0.5; reference step 0.25; wide cutoff `DIG+10`). The *difference* `d_N`, not the energy, drives the convergence tables — this sidesteps the unknown exact energy. `_lean` trades memory for storing factors once, for the largest `N`.
2. **Eigenvalues** (`eig_p`, `cert2d`). Smallest eigenvalues of `A_K x = λ M x` via LOBPCG with preconditioner `P` (dense diagonalization in 1-D), with a Rayleigh–Ritz cleanup and residuals measured in both the `M⁻¹`- and `P⁻¹`-dual norms. `cert2d` additionally compares the **proved** parameter rule (two-sided-guaranteed node grid `[t_min, t_max]`, step `eta`) against the looser **production** rule.

`theta_p2.py` is a standalone accuracy check: it builds a multiprecision (mpmath) reference factor matrix from a closed form (jumps of `phi'`, `phi''` and `i^n erfc`) and reports the energy-relative error `theta` of the double-precision `m.E(t)` — validating `gkp.py`'s factor assembly, independent of the rest of the pipeline.

## Conventions worth knowing

- Scripts are terse, dense one-liners with semicolons; the mathematical definitions live in the module docstrings. Read the docstring before the code.
- Parameters are `p` (element degree 1 or 2 → `Q1`/`Q2`), `mu` (grading exponent), `N` (cells per direction, always doubled across a run), `s ∈ {0.25, 0.5, 0.75}` (fractional order), `step`/`eta` (Gaussian-sum node spacing), `DIG` (cutoff parameter, ≈ decimal digits), `K` (number of Gaussian nodes).
- No tests, CI, linter config, or dependencies file. Requirements: Python 3, NumPy, SciPy (needs LAPACK `dgejsv`), and mpmath for `theta_p2.py` only.
- Not included in the bundle (per README): the direct-quadrature assembler used for verification, and the 1-D supplement tests.
