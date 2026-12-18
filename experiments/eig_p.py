"""Smallest eigenvalues of the integral fractional Laplacian on (-1,1)^d:  A_K x = lambda M x  with the tail-corrected
Gaussian-sum matrix, Q_p on the graded mesh.  d = 1: dense, in the basis that diagonalizes (K, M) and scaled by the
preconditioner (well conditioned).  d = 2, 3: LOBPCG with the fractional-power preconditioner P.
After the iteration a Rayleigh-Ritz step is done on the computed block and the residuals r_j = A x_j - theta_j M x_j are
measured in two norms, with x_j^T M x_j = 1:  res_j = (r_j^T M^-1 r_j)^(1/2) / theta_j  (dual to the mass matrix) and
resP_j = (r_j^T P^-1 r_j / theta_j)^(1/2)  (dual to the preconditioner, hence to the energy norm up to kappa_P).
Usage: eig_p.py d p mu step nev N1 N2 ...      [SS=0.25,0.5,0.75] [ITS=40] [RTOL=1e-8] [DIG=34]"""
import sys, os, time, math, warnings, numpy as np, scipy.linalg as sla, scipy.sparse.linalg as spl, gk, gkp, precond, solve3d, gsum
d, p, mu = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); step = float(sys.argv[4]); nev = int(sys.argv[5]); Ns = [int(v) for v in sys.argv[6:]]
SS = tuple(float(v) for v in os.environ.get("SS", "0.25,0.5,0.75").split(",")); ITS = int(os.environ.get("ITS", "40")); RTOL = float(os.environ.get("RTOL", "1e-8")); DIG = int(os.environ.get("DIG", "34"))
prev = {}
for N in Ns:
    m = gkp.MeshP(gk.graded_knots(N, mu), p); n = m.ndof; t0 = time.time(); lam1, V = precond.eig1d(m)
    grids = {s: gk.ygrid_for(s, m.hmin, step, DIG, tail=True) for s in SS}
    ally = np.unique(np.concatenate(list(grids.values()))); Eall = {y: m.E(math.exp(y)) for y in ally}
    for s in SS:
        ys = grids[s]; ts = time.time()
        if d != 2: Es = np.array([Eall[y] for y in ys])
        if d == 1:
            A = gk.assemble_1d(Es, ys, s, step, K=m.K); sc = lam1**(-s/2); W = (V.T @ A @ V)*np.outer(sc, sc); W = (W + W.T)/2
            ev = sla.eigh(np.diag(lam1**(-s)), W, eigvals_only=True); lam = np.sort(1/ev[-nev:]); info = "dense"
        else:
            if d == 2:
                shape = (n, n); mv = gsum.Op2(m, Eall, ys, s, step); mass = lambda X: m.M @ X @ m.M
                idx = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0)][:nev]; X0 = np.stack([np.outer(V[:, i], V[:, j]).ravel() for i, j in idx], 1)
            else:
                shape = (n, n, n); solve3d.step = step; mv = solve3d.operator(m, Es, ys, s)[0]
                mass = lambda X: np.einsum('ia,jb,kc,abc->ijk', m.M, m.M, m.M, X, optimize=True)
                idx = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)][:nev]; X0 = np.stack([np.einsum('i,j,k->ijk', V[:, i], V[:, j], V[:, k]).ravel() for i, j, k in idx], 1)
            P = precond.Precond.__new__(precond.Precond); P.lam, P.V, P.dim = lam1, V, d
            P.W = ((lam1[:, None] + lam1[None, :])**(-s) if d == 2 else (lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :])**(-s))
            cnt = [0]
            def op(f, count=False):
                def mm(X):
                    X = X.reshape(X.shape[0], -1)
                    if count: cnt[0] += X.shape[1]
                    return np.stack([f(X[:, j].reshape(shape)).ravel() for j in range(X.shape[1])], 1)
                return spl.LinearOperator((n**d, n**d), matvec=lambda x: mm(x)[:, 0], matmat=mm, dtype=float)
            Aop = op(mv, True); Bop = op(mass); AX = Aop.matmat(X0); BX = Bop.matmat(X0); th = np.sum(X0*AX, 0)/np.sum(X0*BX, 0)
            r0 = np.linalg.norm(AX - BX*th, axis=0).max()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lam, X, hist, rh = spl.lobpcg(Aop, X0, B=Bop, M=op(P), tol=RTOL*r0, maxiter=ITS, largest=False, retLambdaHistory=True, retResidualNormsHistory=True)
            AX = Aop.matmat(X); BX = Bop.matmat(X); lam, C = sla.eigh(X.T @ AX, X.T @ BX); R = (AX - BX*lam[None, :] @ np.eye(len(lam))) if False else (AX @ C - (BX @ C)*lam[None, :])
            res = []; resP = []
            for j in range(len(lam)):
                Rj = R[:, j].reshape(shape); Tj = V.T @ Rj @ V if d == 2 else np.einsum('ai,bj,ck,abc->ijk', V, V, V, Rj, optimize=True)
                res.append(float(np.linalg.norm(Tj))/lam[j])
                resP.append(math.sqrt(float(np.sum(P.W*Tj**2))/lam[j]))
            info = f"lobpcg its={len(hist)-1} matvecs={cnt[0]} residual/initial {np.max(rh[-1])/r0:.1e} res=[" + " ".join(f"{v:.1e}" for v in res) + "] resP=[" + " ".join(f"{v:.1e}" for v in resP) + "]"
        line = f"d={d} Q{p} mu={mu} N={N} unknowns={n**d} s={s} K={len(ys)} ({info}, {time.time()-ts:.0f}s): " + " ".join(f"{v:.13f}" for v in lam)
        if s in prev: line += f"   lam1 change {prev[s]-lam[0]:.2e}"
        prev[s] = lam[0]; print(line, flush=True)
