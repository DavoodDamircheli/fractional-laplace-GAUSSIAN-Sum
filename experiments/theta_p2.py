"""Energy-relative error of the double-precision one-dimensional factors, measured against multiprecision references:

    theta(t) = max |lambda|   over   (E_dp(t) - E_ref(t)) w = lambda E_ref(t) w,

for P1 or P2 on the graded mesh.  The reference comes from a closed formula that is independent of the algorithm in
gkp.py: for continuous piecewise polynomials of degree <= 2 the third distributional derivative is a sum of
J1_j delta'(x - x_j) + J2_j delta(x - x_j)  (jumps of phi' and phi'' at the knots), and with the k-fold antiderivative
G_k(z) = (a^(k-1)/2) i^(k-1)erfc(-z/a), a = 2 sqrt(t), of the heat kernel,

    H_ab = sum_{j,l} [ J1a_j J1b_l G_4(d) - (J2a_j J1b_l - J1a_j J2b_l) G_5(d) - J2a_j J2b_l G_6(d) ],   d = x_j - x_l,

and E = M - H with M exact.  Also printed: theta of the correctly rounded reference matrix ("floor").
Usage: theta_p2.py p N mu ylo yhi dy       (y = log t relative to log(hmin^2):  t = hmin^2 exp(y))"""
import sys, math, numpy as np, mpmath as mp, gk, gkp
p, N, mu = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ylo, yhi, dy = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
kn = gk.graded_knots(N, mu); m = gkp.MeshP(kn, p); n = m.n; nc = m.nc; nd = m.ndof

def setup():
    X = [mp.mpf(v.numerator)/v.denominator for v in kn]
    jumps = []
    for j in range(1, n + 1):
        hL = X[j] - X[j-1]; hR = X[j+1] - X[j]; jumps.append([(j-1, 1/hL, mp.mpf(0)), (j, -1/hL - 1/hR, mp.mpf(0)), (j+1, 1/hR, mp.mpf(0))])
    if p == 2:
        for c in range(nc):
            h = X[c+1] - X[c]; jumps.append([(c, 4/h, -8/h**2), (c+1, 4/h, 8/h**2)])
    M = mp.zeros(nd, nd); loc = [[mp.mpf(1)/3, mp.mpf(1)/6, mp.mpf(1)/3], [mp.mpf(1)/6, mp.mpf(1)/3, mp.mpf(1)/3], [mp.mpf(1)/3, mp.mpf(1)/3, mp.mpf(8)/15]]
    for c in range(nc):
        h = X[c+1] - X[c]; g = [int(v) for v in m.lg[c]]
        for i in range(p + 1):
            for k in range(p + 1):
                if g[i] >= 0 and g[k] >= 0: M[g[i], g[k]] += h*loc[i][k]
    return X, jumps, M

def ierfc_all(w, nmax=5):
    """i^n erfc(w), n = -1..nmax (list index n+1)"""
    if w > 0 and w*w > 2.31*mp.mp.dps + 60: return [mp.mpf(0)]*(nmax + 2)
    with mp.workdps(mp.mp.dps + 40):
        I = [2/mp.sqrt(mp.pi)*mp.exp(-w*w), mp.erfc(w)]
        for k in range(1, nmax + 1): I.append(-(w/k)*I[k] + I[k-1]/(2*k))
    return [+v for v in I]

def E_ref(t, X, jumps, M):
    a = 2*mp.sqrt(t); G = {}
    for j in range(n + 2):
        for l in range(n + 2):
            I = ierfc_all(-(X[j] - X[l])/a); G[(j, l)] = (a**3/2*I[4], a**4/2*I[5], a**5/2*I[6])
    H = mp.zeros(nd, nd)
    for a_ in range(nd):
        for b_ in range(a_, nd):
            v = mp.mpf(0)
            for (j, J1a, J2a) in jumps[a_]:
                for (l, J1b, J2b) in jumps[b_]:
                    G4, G5, G6 = G[(j, l)]; v += J1a*J1b*G4 - (J2a*J1b - J1a*J2b)*G5 - J2a*J2b*G6
            H[a_, b_] = v; H[b_, a_] = v
    return M - H

def tomp(A): return mp.matrix([[mp.mpf(float(A[i, j])) for j in range(nd)] for i in range(nd)])
def maxeig(B):
    Bf = np.array([[float(B[i, j]) for j in range(nd)] for i in range(nd)]); return float(np.abs(np.linalg.eigvalsh((Bf + Bf.T)/2)).max())

print(f"P{p} N={N} mu={mu} ndof={nd} hmin={m.hmin:.2e}", flush=True)
worst = (0.0, 0.0); y = ylo
while y <= yhi + 1e-9:
    t = m.hmin**2*math.exp(y)
    mp.mp.dps = 80 + int(max(0.0, -y)/2.3) + int(1.4*max(0.0, y))      # E ~ t K for small t; H = O(h/a) from terms of size (a/h)^5 for large t
    X, jumps, M = setup(); E = E_ref(mp.mpf(t), X, jumps, M); Li = mp.cholesky(E)**-1
    Ef = np.array([[float(E[i, j]) for j in range(nd)] for i in range(nd)])
    th_dp = maxeig(Li*(tomp(m.E(t)) - E)*Li.T); th_rd = maxeig(Li*(tomp(Ef) - E)*Li.T)
    worst = (max(worst[0], th_dp), max(worst[1], th_rd))
    print(f"y={y:8.2f} t={t:.3e} t/hmin^2={math.exp(y):.1e} theta_dp={th_dp:.2e} theta_floor={th_rd:.2e}", flush=True)
    y += dy
print(f"P{p} N={N} mu={mu}: worst theta_dp={worst[0]:.2e}  worst theta_floor={worst[1]:.2e}", flush=True)
