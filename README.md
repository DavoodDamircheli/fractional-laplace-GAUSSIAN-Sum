# Code for "A Gaussian-sum Galerkin method for the integral fractional Laplacian on boxes"

## INCOMPLETE: four core modules are missing

Every script in `experiments/` imports the solver library, which was **not** in the archive this bundle was built from:

| module       | contents (inferred from how the scripts call it)                                   |
|--------------|-------------------------------------------------------------------------------------|
| `gk.py`      | constants (`c_heat`, `kappa_tail`), P1 meshes and one-dimensional factors E(t)       |
| `gkp.py`     | `MeshP`: graded meshes, P1/P2 hierarchical basis, mass/stiffness matrices, factors   |
| `precond.py` | generalized eigendecomposition of (K, M) by one-sided Jacobi; the preconditioner P   |
| `solve3d.py` | matrix-free operator and preconditioned CG on the cube                               |

Put these four files into `experiments/` before running anything. Without them nothing here can be executed, and the
results of the paper cannot be reproduced from this bundle.

## Contents

- `experiments/` drivers that produced the logs
  - `diff2d.py`, `diff2d_lean.py`, `diff3d.py`: source problem, measured differences between nested meshes
  - `cert2d.py`: proved parameter rule against production rule
  - `eig_p.py`: eigenvalues by LOBPCG with the preconditioner
  - `theta_p2.py`: energy-relative error of the factors against multiprecision references (needs mpmath)
  - `gsum.py`: prolongation between nested meshes, memory-lean operators
- `logs/` output of the runs reported in the paper
- `postprocess/`
  - `table_numbers.py`: errors, rates and Richardson estimates from the logs
  - `eig_tab.py`: eigenvalue differences, rates and limits from the logs
  - `make_figs.py`: pgfplots sources of the four figures

## Requirements
Python 3, NumPy, SciPy (LAPACK `dgejsv`), mpmath for `theta_p2.py`. Usage lines are in the docstring of each script.

## Not included
The direct quadrature assembler used for verification and the scripts for the one-dimensional tests of the supplement.
