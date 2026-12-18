"""Numbers in the tables of the paper, read from the logs in ../logs (written by diff2d.py, diff2d_lean.py,
diff3d.py, eig_p.py, theta_p2.py, cert2d.py in ../experiments).  Imported by make_figs.py."""
import re, math, os, collections
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs") + os.sep
def sci(x, up=True):
    """x as m\\cdot10^{e} with one digit, rounded up (bounds) or to nearest"""
    e = math.floor(math.log10(x)); m = math.ceil(x/10**e - 1e-9) if up else round(x/10**e)
    if m == 10: m, e = 1, e + 1
    return ("%d\\cdot10^{%d}" % (m, e)) if m > 1 else "10^{%d}" % e
def e3(x): return ("%.2e" % x).replace("e-0", "e-").replace("e+0", "e")
def th(n): return f"{n:,}".replace(",", "\\,")
SS = (0.25, 0.5, 0.75)

# ---------------------------------------------------------------- source problem: interlevel differences
def load_diff(fns):
    D = collections.OrderedDict(); N = None
    for fn in fns:
        if not os.path.exists(P + fn): continue
        for l in open(P + fn):
            m = re.match(r"Q(\d) mu=(\d+) N=(\d+) unknowns=(\d+)", l)
            if m: N = int(m.group(3)); D.setdefault(N, dict(n=int(m.group(4)))); continue
            m = re.match(r"\s+s=([\d.]+) (.*)", l)
            if m and N is not None:
                kv = dict(re.findall(r"(\w+)=([-+.\de]+)", m.group(2))); D[N][float(m.group(1))] = {k: float(v) for k, v in kv.items()}
    return D
FAM2 = [("uni", "$Q_1$ uniform", ["diff2d_q1m1.log"], lambda s: 0.5), ("mu2", "$Q_1$, $\\mu=2$", ["diff2d_q1m2.log", "diff2d_q1m2_256.log"], lambda s: 1.0),
        ("mu4", "$Q_1$, $\\mu=4$", ["diff2d_q1m4.log"], lambda s: 2 - s), ("q2", "$Q_2$, $\\mu=6$", ["diff2d_q2m6.log", "diff2d_q2m6_256.log"], lambda s: 3 - s)]
FAM3 = [("uni", "$Q_1$ uniform", ["diff3d_q1m1.log"], lambda s: 0.5), ("mu2", "$Q_1$, $\\mu=2$", ["diff3d_q1m2.log"], lambda s: 1.0),
        ("mu4", "$Q_1$, $\\mu=4$", ["diff3d_q1m4.log"], lambda s: 2 - s), ("q2", "$Q_2$, $\\mu=6$", ["diff3d_q2m6.log"], lambda s: 3 - s)]
def analyse(D, rth):
    """errors from the measured differences: e_N^2 = sum_{k>N} d_k^2 + tail, tail = d_max^2/(4^r - 1), r between observed and asymptotic"""
    Ns = sorted(N for N in D if all(s in D[N] for s in SS)); out = {}
    for s in SS:
        d = {N: D[N][s]["d_ref"] for N in Ns if "d_ref" in D[N][s]}; Nd = sorted(d); Nmax = Nd[-1]
        robs = math.log2(d[Nd[-2]]/d[Nmax]); r1, r2 = sorted((robs, rth(s))); tails = [d[Nmax]**2/(4**r - 1) for r in (r2, 0.5*(r1 + r2), r1)]
        E = D[Nmax][s]["energy"] + tails[1]; err = {}
        for N in Ns:
            S = sum(d[k]**2 for k in Nd if k > N); lo, mid, hi = (math.sqrt((S + t)/E) for t in tails); err[N] = (mid, 0.5*(hi - lo)/mid)
        rates = {Nd[i]: math.log2(d[Nd[i-1]]/d[Nd[i]]) for i in range(1, len(Nd))}
        sens = {N: max(abs(D[N][s]["d_prod"] - d[N]), abs(D[N][s]["d_wide"] - d[N]))/d[N] for N in Nd}
        sene = {N: abs(D[N][s]["d_energy"] - d[N])/d[N] for N in Nd}
        out[s] = dict(d=d, err=err, rates=rates, robs=robs, E=E, sens=sens, sene=sene, its={N: int(D[N][s]["its"]) for N in Ns}, K={N: int(D[N][s]["K"]) for N in Ns})
    return Ns, out
def families(FAM):
    res = collections.OrderedDict()
    for key, name, fns, rth in FAM:
        D = load_diff(fns)
        if len(D) >= 3: Ns, out = analyse(D, rth); res[key] = dict(name=name, Ns=Ns, n={N: D[N]["n"] for N in Ns}, out=out, rth=rth)
    return res

# ---------------------------------------------------------------- eigenvalues
def load_eig(fn):
    D = collections.OrderedDict()
    if not os.path.exists(P + fn): return D
    for l in open(P + fn):
        m = re.match(r"d=(\d) Q2 mu=6 N=(\d+) unknowns=(\d+) s=([\d.]+) K=(\d+) \((.*?), (\d+)s\): (.*)", l)
        if not m: continue
        vals = [float(v) for v in m.group(8).split("   ")[0].split()]; info = m.group(6)
        its = re.search(r"its=(\d+)", info); res = re.search(r"res=\[(.*?)\]", info); resP = re.search(r"resP=\[(.*?)\]", info)
        D[(int(m.group(2)), float(m.group(4)))] = dict(n=int(m.group(3)), K=int(m.group(5)), its=int(its.group(1)) if its else 0, t=int(m.group(7)), lam=vals,
                                                       res=[float(v) for v in res.group(1).split()] if res else [], resP=[float(v) for v in resP.group(1).split()] if resP else [])
    return D
def richardson(seq):
    """(limit, correction, last observed rate) from values on N, 2N, 4N: geometric extrapolation with the observed ratio"""
    d1 = seq[-3] - seq[-2]; d2 = seq[-2] - seq[-1]; r = d1/d2; return seq[-1] - d2/(r - 1), d2/(r - 1), math.log2(r)
def fmt_unc(v, u):
    k = -int(math.floor(math.log10(u))); u1 = int(math.ceil(u*10**k - 1e-9))
    if u1 == 10: k -= 1; u1 = 1
    return f"{v:.{k}f}({u1})"

# ---------------------------------------------------------------- factor error (theta) and parameter rules
def load_theta(fn):
    out = []
    if not os.path.exists(P + fn): return out
    for l in open(P + fn):
        m = re.match(r"y=\s*([-\d.]+) t=([\d.e+-]+) t/hmin\^2=([\d.e+-]+) theta_dp=([\d.e+-]+) theta_floor=([\d.e+-]+)", l)
        if m: out.append(tuple(float(v) for v in m.groups()))
    return out
def load_cert(fn):
    out = []
    if not os.path.exists(P + fn): return out
    for l in open(P + fn):
        m = re.match(r"Q(\d) mu=(\d+) N=(\d+) s=([\d.]+) tau=([\d.e+-]+): proved (.*?) \| production (.*?) \| rel.diff energy=([\d.e+-]+) lam1=([\d.e+-]+)", l)
        if m:
            kv = lambda t: {k: float(v.rstrip("s")) for k, v in re.findall(r"([\w/^]+)=([-+.\de]+s?)", t)}
            out.append(dict(N=int(m.group(3)), s=float(m.group(4)), tau=float(m.group(5)), proved=kv(m.group(6)), prod=kv(m.group(7)), de=float(m.group(8)), dl=float(m.group(9))))
    return out

# ---------------------------------------------------------------- symbol of the Gaussian sum (Figure 2): plateau of the envelope
def _symbol():
    import numpy as np
    s, eta, tmin, tmax = 0.5, 1.0, 1e-16, 1e10; cs = s/math.gamma(1 - s); ys = np.arange(math.log(tmin), math.log(tmax) + 1e-9, eta); tk = np.exp(ys)
    xi = np.exp(np.arange(math.log(3.0), math.log(300.0), eta/80)); mK = cs*eta*np.sum(np.exp(-s*ys)[None, :]*(-np.expm1(-tk[None, :]*xi[:, None]**2)), axis=1)
    return float(np.abs(mK/xi**(2*s) - 1).max()), 0.6*math.exp(-math.pi**2/eta)
symbol_plateau, symbol_bound = _symbol()

if __name__ == "__main__":
    for nm, FAM in (("square", FAM2), ("cube", FAM3)):
        for key, f in families(FAM).items():
            for s in SS:
                o = f["out"][s]; Nm = f["Ns"][-1]
                print(nm, key, "s=%.2f" % s, "errors:", " ".join("%d:%.3e(%.1f%%)" % (N, o["err"][N][0], 100*o["err"][N][1]) for N in f["Ns"]), " rates:", " ".join("%.2f" % o["rates"][N] for N in sorted(o["rates"])),
                      " max sens %.1e  vs energy %.1e  ||u||^2=%.9f" % (max(o["sens"].values()), max(o["sene"].values()), o["E"]))
    print("symbol plateau %.3e bound %.3e" % (symbol_plateau, symbol_bound))
    for fn in ("theta_p2_16.log", "theta_p2_32.log", "theta_p1_32.log", "theta_p2_64.log"):
        t = load_theta(fn)
        if t: print(fn, len(t), "values, y in [%g, %g], worst theta_dp %.2e, floor %.2e" % (t[0][0], t[-1][0], max(v[3] for v in t), max(v[4] for v in t)))
    for c in load_cert("cert2d_q2.log"): print(c["N"], c["s"], "K", c["proved"]["K"], c["prod"]["K"], "tmin/hmin^2", c["proved"]["tmin/hmin^2"], c["prod"]["tmin/hmin^2"], "diff", c["de"], c["dl"], "times", c["proved"]["factors"] + c["proved"]["solve"], c["prod"]["factors"] + c["prod"]["solve"])
