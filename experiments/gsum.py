"""Helpers for the revision-3 experiments: prolongation between nested graded meshes in the hierarchical basis of
gkp.MeshP, memory-lean Gaussian-sum operators (factors kept once, in a dictionary), node grids."""
import math, numpy as np, gk, gkp

def prolong(mc, mf):
    """P (ndof_f x ndof_c): coefficients on the fine mesh of the coarse basis functions; fine knots 2j = coarse knots j"""
    xc = [float(v) for v in mc.x]; xf = [float(v) for v in mf.x]; nc, nf = mc.n, mf.n; p = mc.p
    assert mf.p == p and len(xf) == 2*len(xc) - 1 and all(mc.x[j] == mf.x[2*j] for j in range(len(xc)))
    P = np.zeros((mf.ndof, mc.ndof))
    for j in range(1, nc + 1):                                  # coarse hat at coarse node j (dof j-1): values at fine nodes
        P[2*j - 1, j - 1] = 1.0
        P[2*j - 2, j - 1] = float((mf.x[2*j-1] - mc.x[j-1])/(mc.x[j] - mc.x[j-1]))
        P[2*j, j - 1] = float((mc.x[j+1] - mf.x[2*j+1])/(mc.x[j+1] - mc.x[j]))
    if p == 2:
        for c in range(mc.nc):                                  # coarse bubble 4 xi (1 - xi) on the coarse cell c
            H = mc.x[c+1] - mc.x[c]; h1 = mf.x[2*c+1] - mf.x[2*c]; h2 = mf.x[2*c+2] - mf.x[2*c+1]
            P[2*c, nc + c] = float(4*h1*h2/H**2)                # value at the fine node 2c+1 (dof 2c)
            P[nf + 2*c, nc + c] = float(h1**2/H**2); P[nf + 2*c + 1, nc + c] = float(h2**2/H**2)
    return P

class Op2:
    """tail-corrected Gaussian sum on the square, applied to n x n arrays; Eall: dict y -> E(exp(y))"""
    def __init__(self, m, Eall, ys, s, step):
        self.E = [Eall[y] for y in ys]; self.w = step*np.exp(-s*np.asarray(ys)); self.K = len(ys)
        self.SE = np.zeros_like(m.M)
        for w, E in zip(self.w, self.E): self.SE += w*E
        self.cs = gk.c_heat(s); self.kap = gk.kappa_tail(s, ys[0], step); self.M = m.M; self.Km = m.K
    def __call__(self, X):
        Y = self.SE @ X @ self.M + self.M @ X @ self.SE
        for w, E in zip(self.w, self.E): Y -= w*(E @ X @ E)
        Y *= self.cs
        return Y + self.kap*(self.Km @ X @ self.M + self.M @ X @ self.Km)

def grid(s, hmin, step, dig=34):
    return gk.ygrid_for(s, hmin, step, dig, tail=True)

def factors(m, grids, cache=None):
    """dict y -> E(exp(y)) for the union of the node grids"""
    ally = np.unique(np.concatenate([np.asarray(g) for g in grids])); cache = {} if cache is None else cache
    for y in ally:
        if y not in cache: cache[y] = m.E(math.exp(y))
    return cache

if __name__ == "__main__":
    for p, mu in ((1, 4), (2, 6), (1, 1), (2, 1)):
        mc = gkp.MeshP(gk.graded_knots(8, mu), p); mf = gkp.MeshP(gk.graded_knots(16, mu), p); P = prolong(mc, mf)
        eM = np.abs(P.T @ mf.M @ P - mc.M).max()/np.abs(mc.M).max(); eK = np.abs(P.T @ mf.K @ P - mc.K).max()/np.abs(mc.K).max()
        t = 0.01; eE = np.abs(P.T @ mf.E(t) @ P - mc.E(t)).max()/np.abs(mc.E(t)).max()
        print(f"p={p} mu={mu}: prolongation check, relative errors of P^T M P, P^T K P, P^T E(t) P: {eM:.1e} {eK:.1e} {eE:.1e}")
