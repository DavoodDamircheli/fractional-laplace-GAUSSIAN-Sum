"""Square, f = 1: directly measured interlevel differences.
On each nested pair the coarse solution is prolonged, w_N = u_N - I u_{N/2}, and d_N^2 = a_ref(w_N, w_N) is evaluated
on the fine space with three forms: the production form (step 0.5, cutoff parameter DIG), a reference form (step 0.25,
same cutoffs) and a wide reference form (step 0.25, cutoff parameter DIG+10).  Also printed: the energy (f, u_N) and the
old estimate sqrt((f,u_N) - (f,u_{N/2})).
Usage: diff2d.py p mu N1 N2 ...   (N doubling)    [SS=0.25,0.5,0.75] [TOL=1e-11] [DIG=34] [STEP=0.5]"""
import sys, os, time, math, numpy as np, scipy.linalg as sla, gk, gkp, precond, gsum
p, mu = int(sys.argv[1]), int(sys.argv[2]); Ns = [int(v) for v in sys.argv[3:]]
SS = tuple(float(v) for v in os.environ.get("SS", "0.25,0.5,0.75").split(",")); TOL = float(os.environ.get("TOL", "1e-11"))
DIG = int(os.environ.get("DIG", "34")); STEP = float(os.environ.get("STEP", "0.5"))
prev = {}; mprev = None; dprev = {}
for N in Ns:
    m = gkp.MeshP(gk.graded_knots(N, mu), p); n = m.ndof; t0 = time.time()
    gp = {s: gsum.grid(s, m.hmin, STEP, DIG) for s in SS}; gr = {s: gsum.grid(s, m.hmin, STEP/2, DIG) for s in SS}; gw = {s: gsum.grid(s, m.hmin, STEP/2, DIG + 10) for s in SS}
    Eall = gsum.factors(m, list(gp.values()) + list(gr.values()) + list(gw.values())); tf = time.time() - t0
    lam, V = precond.eig1d(m); F = np.outer(m.mass, m.mass); P = gsum.prolong(mprev, m) if mprev is not None else None
    print(f"Q{p} mu={mu} N={N} unknowns={n*n} hmin={m.hmin:.1e} factors({len(Eall)} nodes) {tf:.0f}s", flush=True)
    for s in SS:
        ts = time.time(); A = gsum.Op2(m, Eall, gp[s], s, STEP); W = (lam[:, None] + lam[None, :])**(-s)
        U, it = precond.pcg(A, F, lambda R: V @ (W*(V.T @ R @ V)) @ V.T, tol=TOL); en = float(np.sum(F*U)); tsolve = time.time() - ts
        line = f"  s={s} K={A.K} its={it} solve={tsolve:.0f}s energy={en:.15f}"
        if P is not None:
            Wd = U - P @ prev[s][0] @ P.T
            d = [math.sqrt(float(np.sum(Wd*(op(Wd))))) for op in (A, gsum.Op2(m, Eall, gr[s], s, STEP/2), gsum.Op2(m, Eall, gw[s], s, STEP/2))]
            dold = math.sqrt(max(en - prev[s][1], 0.0))
            line += f" d_prod={d[0]:.10e} d_ref={d[1]:.10e} d_wide={d[2]:.10e} d_energy={dold:.10e}"
            if s in dprev: line += f" rate={math.log2(dprev[s]/d[1]):.3f}"
            dprev[s] = d[1]
        prev[s] = (U, en); print(line, flush=True)
    mprev = m; del Eall
    print(f"  total {time.time()-t0:.0f}s", flush=True)
