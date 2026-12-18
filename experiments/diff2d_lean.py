"""Memory-lean version of diff2d.py for one nested pair (used for the finest Q2 pair N = 128, 256): only the production
factors of the current s are stored; the reference forms (step 0.25; cutoff parameters DIG and DIG+10) are accumulated
node by node.  Same output format as diff2d.py for the fine level.
Usage: diff2d_lean.py p mu Ncoarse Nfine   [SS=0.25,0.5,0.75] [TOL=1e-11] [DIG=34]"""
import sys, os, time, math, numpy as np, gk, gkp, precond, gsum
p, mu, Nc, Nf = (int(v) for v in sys.argv[1:5])
SS = tuple(float(v) for v in os.environ.get("SS", "0.25,0.5,0.75").split(",")); TOL = float(os.environ.get("TOL", "1e-11")); DIG = int(os.environ.get("DIG", "34"))
mc = gkp.MeshP(gk.graded_knots(Nc, mu), p); mf = gkp.MeshP(gk.graded_knots(Nf, mu), p); P = gsum.prolong(mc, mf)
def solve(m, s, eig):
    ys = gsum.grid(s, m.hmin, 0.5, DIG); Eall = gsum.factors(m, [ys]); A = gsum.Op2(m, Eall, ys, s, 0.5); lam, V = eig
    W = (lam[:, None] + lam[None, :])**(-s); F = np.outer(m.mass, m.mass)
    U, it = precond.pcg(A, F, lambda R: V @ (W*(V.T @ R @ V)) @ V.T, tol=TOL); return U, float(np.sum(F*U)), it, A, Eall
def refform(m, s, Wd, ys, step, Eall):
    """Wd^T A_ref Wd for the tail-corrected sum on the grid ys, one node at a time"""
    acc = 0.0; MW = m.M @ Wd
    for y in ys:
        E = Eall[y] if y in Eall else m.E(math.exp(y)); EW = E @ Wd
        acc += step*math.exp(-s*y)*(2*float(np.sum(EW*MW.T)) - float(np.sum(EW*(Wd @ E))))   # <W,EWM> + <W,MWE> - <W,EWE>, W arbitrary, E, M symmetric
    KW = m.K @ Wd
    return gk.c_heat(s)*acc + gk.kappa_tail(s, ys[0], step)*2*float(np.sum(KW*MW.T))
eigc = precond.eig1d(mc); eigf = precond.eig1d(mf)
print(f"Q{p} mu={mu} N={Nf} unknowns={mf.ndof**2} hmin={mf.hmin:.1e} (lean; coarse level N={Nc})", flush=True)
for s in SS:
    t0 = time.time(); Uc, enc, itc, _, _ = solve(mc, s, eigc); Uf, enf, itf, A, Eall = solve(mf, s, eigf); Wd = Uf - P @ Uc @ P.T; ts = time.time() - t0
    dp = math.sqrt(float(np.sum(Wd*A(Wd))))
    chk = math.sqrt(refform(mf, s, Wd, gsum.grid(s, mf.hmin, 0.5, DIG), 0.5, Eall))          # must reproduce d_prod
    dr = math.sqrt(refform(mf, s, Wd, gsum.grid(s, mf.hmin, 0.25, DIG), 0.25, Eall)); dw = math.sqrt(refform(mf, s, Wd, gsum.grid(s, mf.hmin, 0.25, DIG + 10), 0.25, Eall))
    print(f"  s={s} K={A.K} its={itf} solve={ts:.0f}s energy={enf:.15f} d_prod={dp:.10e} d_ref={dr:.10e} d_wide={dw:.10e} d_energy={math.sqrt(max(enf-enc, 0.0)):.10e} check={abs(chk-dp)/dp:.1e} coarse_energy={enc:.15f} total={time.time()-t0:.0f}s", flush=True)
    del A, Eall
