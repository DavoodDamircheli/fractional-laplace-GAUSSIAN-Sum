"""Square, Q_p on the graded mesh: the parameter rule that carries the proved two-sided guarantee against the production rule.
Proved rule (tail-corrected matrix, tolerance tau): step eta = min(1, pi^2/log(1.8/tau)),
  t_min = h_min^2 (tau/(3 d^(1-s) B_{p,s}))^(1/(1-s)),   t_max = (1/4)(3 sqrt(pi)/(Gamma(1/2+s) tau))^(1/s);
then (1 - 2tau/3) a <= a_K^c <= (1 + 2tau/3) a on V_h for exact factors (Proposition "corrected scheme" with varsigma = 0).
Production rule: eta = 0.5, t_min = h_min^2 exp(-34/(3/2-s)), t_max = 4 exp(34/s).
For both: number of nodes, time, energy (f,u_N) of the source problem with f = 1 and the smallest eigenvalue.
Usage: cert2d.py p mu tau N1 N2 ..."""
import sys, time, math, warnings, numpy as np, scipy.sparse.linalg as spl, gk, gkp, precond, gsum
p, mu, tau = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); Ns = [int(v) for v in sys.argv[4:]]; d = 2
C2 = {0.25: 4.9219, 0.5: 2.0, 0.75: 0.5469}
def Bps(s):
    c = (1 - s)*(3 - 2*s) if p == 1 else C2[s]; return 2*math.sqrt(math.pi)*c/((1 - s)*4**s*math.gamma(0.5 + s))
def proved_grid(s, hmin):
    eta = min(1.0, math.pi**2/math.log(1.8/tau)); y0 = math.log(hmin**2) + math.log(tau/(3*d**(1 - s)*Bps(s)))/(1 - s)
    y1 = math.log(3*math.sqrt(math.pi)/(math.gamma(0.5 + s)*tau))/s - math.log(4.0); K = int(math.ceil((y1 - y0)/eta)) + 1
    return y0 + eta*np.arange(K), eta
def run(m, ys, step, s, lam1, V):
    t0 = time.time(); Eall = gsum.factors(m, [ys]); tf = time.time() - t0; A = gsum.Op2(m, Eall, ys, s, step); n = m.ndof
    W = (lam1[:, None] + lam1[None, :])**(-s); prec = lambda R: V @ (W*(V.T @ R @ V)) @ V.T; F = np.outer(m.mass, m.mass)
    t0 = time.time(); U, it = precond.pcg(A, F, prec, tol=1e-12); en = float(np.sum(F*U)); ts = time.time() - t0
    lin = lambda f: spl.LinearOperator((n*n, n*n), matvec=lambda x: f(x.reshape(n, n)).ravel(), matmat=lambda X: np.stack([f(X[:, j].reshape(n, n)).ravel() for j in range(X.shape[1])], 1), dtype=float)
    X0 = np.outer(V[:, 0], V[:, 0]).reshape(-1, 1); Aop = lin(A); Bop = lin(lambda X: m.M @ X @ m.M)
    r0 = np.linalg.norm(Aop.matmat(X0) - Bop.matmat(X0)*float(X0[:, 0] @ Aop.matmat(X0)[:, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); ev, _ = spl.lobpcg(Aop, X0, B=Bop, M=lin(prec), tol=1e-10*r0, maxiter=60, largest=False)
    return dict(K=len(ys), tfac=tf, tsol=ts, its=it, en=en, lam=float(ev[0]), ratio=math.exp(ys[0])/m.hmin**2, tmax=math.exp(ys[-1]))
for N in Ns:
    m = gkp.MeshP(gk.graded_knots(N, mu), p); lam1, V = precond.eig1d(m)
    for s in (0.25, 0.5, 0.75):
        yp, eta = proved_grid(s, m.hmin); a = run(m, yp, eta, s, lam1, V); b = run(m, gsum.grid(s, m.hmin, 0.5, 34), 0.5, s, lam1, V)
        print(f"Q{p} mu={mu} N={N} s={s} tau={tau:g}: proved eta={eta:.4f} K={a['K']} tmin/hmin^2={a['ratio']:.1e} tmax={a['tmax']:.1e} factors={a['tfac']:.1f}s solve={a['tsol']:.1f}s its={a['its']} energy={a['en']:.14f} lam1={a['lam']:.13f}"
              f" | production K={b['K']} tmin/hmin^2={b['ratio']:.1e} tmax={b['tmax']:.1e} factors={b['tfac']:.1f}s solve={b['tsol']:.1f}s its={b['its']} energy={b['en']:.14f} lam1={b['lam']:.13f}"
              f" | rel.diff energy={abs(a['en']-b['en'])/a['en']:.1e} lam1={abs(a['lam']-b['lam'])/a['lam']:.1e}", flush=True)
