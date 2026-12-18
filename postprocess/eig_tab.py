"""Collect the eigenvalue logs: differences, rates, Richardson limits with uncertainty."""
import re, sys, math, collections
def load(fn):
    D = collections.OrderedDict()
    for l in open(fn):
        m = re.match(r"d=(\d) Q2 mu=6 N=(\d+) unknowns=(\d+) s=([\d.]+) K=(\d+) \((.*?), (\d+)s\): (.*)", l)
        if not m: continue
        vals = [float(v) for v in m.group(8).split("   ")[0].split()]
        its = re.search(r"its=(\d+)", m.group(6)); D[(int(m.group(2)), float(m.group(4)))] = dict(n=int(m.group(3)), K=int(m.group(5)), its=int(its.group(1)) if its else 0, t=int(m.group(7)), lam=vals)
    return D
def limit(seq, s, relq=5e-12):
    """seq: values on N, 2N, 4N,... ; returns (value, uncertainty, last ratio, theoretical ratio)"""
    d1 = seq[-3]-seq[-2]; d2 = seq[-2]-seq[-1]; r = d1/d2; rth = 2**min(2*(3-s), 6); rem = d2/(r-1)
    return seq[-1]-rem, rem + relq*seq[-1], r, rth
def fmt(v, u):
    k = -int(math.floor(math.log10(u))); u1 = int(math.ceil(u*10**k))
    if u1 == 10: k -= 1; u1 = 1
    return f"{v:.{k}f}({u1})"
if __name__ == "__main__":
    for name, fns, idx in (("interval", ["eig1d_q2.log"], [0, 1, 2, 3]), ("square", ["eig2d_q2_small.log", "eig2d_q2_big.log"], [0, 1, 3]), ("cube", ["eig3d_q2.log", "eig3d_q2_n64.log"], [0])):
        D = collections.OrderedDict()
        for fn in fns:
            try: D.update(load(fn))
            except FileNotFoundError: print("missing", fn)
        Ns = sorted({k[0] for k in D}); print("==", name, Ns)
        for s in (0.25, 0.5, 0.75):
            for j in idx:
                seq = [(N, D[(N, s)]["lam"][j]) for N in Ns if (N, s) in D and len(D[(N, s)]["lam"]) > j]
                if len(seq) < 3: continue
                v = [x[1] for x in seq]; diffs = [v[i]-v[i+1] for i in range(len(v)-1)]; rates = [math.log2(diffs[i]/diffs[i+1]) for i in range(len(diffs)-1)]
                val, u, r, rth = limit(v, s)
                print(f"s={s} lam{j+1}: N={[x[0] for x in seq]} last={v[-1]:.13f} diffs=" + " ".join(f"{x:.2e}" for x in diffs) + " rates=" + " ".join(f"{x:.2f}" for x in rates) + f" (theory {math.log2(rth):.1f})  limit={fmt(val, u)}  [{val:.13f} +- {u:.1e}]")
            if name != "interval":
                print("   its:", [(N, D[(N, s)]["its"], D[(N, s)]["t"], D[(N, s)]["K"]) for N in Ns if (N, s) in D])
