"""Cube, f = 1: directly measured interlevel differences (see diff2d.py).  d_N^2 = a_ref(w_N, w_N), w_N = u_N - I u_{N/2},
with the production form (step 0.5), a reference form (step 0.25) and a wide reference form (step 0.25, cutoff DIG+10).
Usage: diff3d.py p mu N1 N2 ...   [SS=0.25,0.5,0.75] [TOL=1e-10] [DIG=34]"""
import sys, os, time, math, numpy as np, gk, gkp, precond, gsum, solve3d
p, mu = int(sys.argv[1]), int(sys.argv[2]); Ns = [int(v) for v in sys.argv[3:]]
SS = tuple(float(v) for v in os.environ.get("SS", "0.25,0.5,0.75").split(",")); TOL = float(os.environ.get("TOL", "1e-10")); DIG = int(os.environ.get("DIG", "34"))
def op(m, Eall, ys, s, step):
    solve3d.step = step; Es = np.array([Eall[y] for y in ys]); return solve3d.operator(m, Es, ys, s)[0]
prev = {}; mprev = None; dprev = {}
for N in Ns:
    m = gkp.MeshP(gk.graded_knots(N, mu), p); n = m.ndof; t0 = time.time()
    gp = {s: gsum.grid(s, m.hmin, 0.5, DIG) for s in SS}; gr = {s: gsum.grid(s, m.hmin, 0.25, DIG) for s in SS}; gw = {s: gsum.grid(s, m.hmin, 0.25, DIG + 10) for s in SS}
    Eall = gsum.factors(m, list(gp.values()) + list(gr.values()) + list(gw.values())); tf = time.time() - t0
    lam, V = precond.eig1d(m); F = np.einsum('i,j,k->ijk', m.mass, m.mass, m.mass); P = gsum.prolong(mprev, m) if mprev is not None else None
    print(f"Q{p} mu={mu} N={N} unknowns={n**3} hmin={m.hmin:.1e} factors({len(Eall)} nodes) {tf:.0f}s", flush=True)
    for s in SS:
        ts = time.time(); A = op(m, Eall, gp[s], s, 0.5)
        Pc = precond.Precond.__new__(precond.Precond); Pc.lam, Pc.V, Pc.dim = lam, V, 3
        Pc.W = (lam[:, None, None] + lam[None, :, None] + lam[None, None, :])**(-s)
        U, it = precond.pcg(A, F, Pc, tol=TOL); en = float(np.sum(F*U)); tsolve = time.time() - ts
        line = f"  s={s} K={len(gp[s])} its={it} solve={tsolve:.0f}s energy={en:.13f}"
        if P is not None:
            Wd = U - np.einsum('ia,jb,kc,abc->ijk', P, P, P, prev[s][0], optimize=True)
            d = [math.sqrt(float(np.sum(Wd*A(Wd))))]; del A
            for g_ in (gr[s], gw[s]):
                B = op(m, Eall, g_, s, 0.25); d.append(math.sqrt(float(np.sum(Wd*B(Wd))))); del B
            dold = math.sqrt(max(en - prev[s][1], 0.0))
            line += f" d_prod={d[0]:.10e} d_ref={d[1]:.10e} d_wide={d[2]:.10e} d_energy={dold:.10e}"
            if s in dprev: line += f" rate={math.log2(dprev[s]/d[1]):.3f}"
            dprev[s] = d[1]
        prev[s] = (U, en); print(line, flush=True)
    mprev = m; del Eall
    print(f"  total {time.time()-t0:.0f}s", flush=True)
