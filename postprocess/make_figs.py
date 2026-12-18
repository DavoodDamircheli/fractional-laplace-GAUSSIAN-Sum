"""Figures of the SINUM paper as pgfplots/TikZ sources (written to ./figs_sinum/).  Data: mesh knots (computed), symbol
of the Gaussian sum (computed), measured errors, eigenvalues and iteration counts (from the tables of the paper)."""
import os, math, numpy as np
os.makedirs("figs_sinum", exist_ok=True)
def coords(xs, ys): return " ".join("(%.6g,%.6g)" % (x, y) for x, y in zip(xs, ys))

# ---------------- Figure 1: graded tensor mesh, N = 16, mu = 4, and a corner zoom
N, mu = 16, 4; z = [(2*i/N)**mu for i in range(N//2 + 1)]; knots = [-1 + v for v in z] + [1 - v for v in reversed(z[:-1])]
S = 2.35                                                           # cm per unit
L = ["\\begin{tikzpicture}[line cap=round]"]
for x in knots:
    L.append("\\draw[line width=0.25pt] (%.5f,%.5f)--(%.5f,%.5f); \\draw[line width=0.25pt] (%.5f,%.5f)--(%.5f,%.5f);" % (S*x, -S, S*x, S, -S, S*x, S, S*x))
zb = z[4]                                                           # zoom box [-1, -1+zeta_4]^2
L.append("\\draw[vizorange,line width=0.9pt] (%.4f,%.4f) rectangle (%.4f,%.4f);" % (-S, -S, S*(-1+zb), S*(-1+zb)))
L.append("\\node[below] at (0,%.3f) {\\small (a) $N=16$, $\\mu=4$};" % (-S-0.05))
X0 = S + 1.3; W = 2*S                                               # zoom panel origin and width
L.append("\\draw[vizorange,line width=0.9pt] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (X0, -S, X0+W, -S+W))
for v in z[:5]:
    p = v/zb*W
    L.append("\\draw[line width=0.25pt] (%.5f,%.5f)--(%.5f,%.5f); \\draw[line width=0.25pt] (%.5f,%.5f)--(%.5f,%.5f);" % (X0+p, -S, X0+p, -S+W, X0, -S+p, X0+W, -S+p))
L.append("\\fill[vizblue,opacity=0.35] (%.5f,%.5f) rectangle (%.5f,%.5f);" % (X0+z[1]/zb*W, -S+z[3]/zb*W, X0+z[2]/zb*W, -S+W))
L.append("\\draw[vizorange,line width=0.5pt,densely dashed] (%.4f,%.4f)--(%.3f,%.3f) (%.4f,%.4f)--(%.3f,%.3f);" % (S*(-1+zb), S*(-1+zb), X0, -S+W, S*(-1+zb), -S, X0, -S))
L.append("\\node[below] at (%.3f,%.3f) {\\small (b) corner region, magnified $16$ times};" % (X0+W/2, -S-0.05))
L.append("\\end{tikzpicture}")
open("figs_sinum/fig_mesh.tex", "w").write("\n".join(L) + "\n")

# ---------------- Figure 2: relative error of the symbol of the Gaussian sum
s, eta, tmin, tmax = 0.5, 1.0, 1e-16, 1e10
cs = s/math.gamma(1 - s); ys = np.arange(math.log(tmin), math.log(tmax) + 1e-9, eta); tk = np.exp(ys)
per = 40; lx = np.arange(math.log(1e-7), math.log(1e10), eta/2/per); xi = np.exp(lx)
mK = cs*eta*np.sum(np.exp(-s*ys)[None, :]*(-np.expm1(-tk[None, :]*xi[:, None]**2)), axis=1)
kap = cs*eta*tk[0]**(1 - s)/math.expm1((1 - s)*eta)
def env(e): return np.array([e[i:i+per].max() for i in range(0, len(e) - per, per//4)])
xe = np.array([xi[i + per//2] for i in range(0, len(xi) - per, per//4)])
e1 = env(np.abs(mK/xi**(2*s) - 1)); e2 = env(np.abs((mK + kap*xi**2)/xi**(2*s) - 1))
keep = (xe > 2e-6) & (xe < 3e8)
F = r"""\begin{tikzpicture}
\begin{loglogaxis}[width=0.82\linewidth,height=5.6cm,xlabel={frequency $|\xi|$},ylabel={relative error of the symbol},
  xmin=2e-6,xmax=3e8,ymin=1e-7,ymax=3,xtick={1e-4,1e-2,1,1e2,1e4,1e6,1e8},grid=major,grid style={gray!25},tick label style={font=\small},label style={font=\small},
  legend style={font=\small,draw=none,fill=white,fill opacity=0.85,text opacity=1,at={(0.5,0.97)},anchor=north},legend cell align=left]
\addplot[vizblue,line width=1pt] coordinates {%s};
\addlegendentry{Gaussian sum $A_K$}
\addplot[vizorange,line width=1pt,densely dashed] coordinates {%s};
\addlegendentry{with tail correction $A_K^{\mathrm c}$}
\draw[gray,densely dotted,line width=0.6pt] (axis cs:1e-5,1e-7)--(axis cs:1e-5,3) (axis cs:1e8,1e-7)--(axis cs:1e8,3);
\node[font=\small,anchor=south west,rotate=90] at (axis cs:1e-5,2e-7) {$t_{\max}^{-1/2}$};
\node[font=\small,anchor=south west,rotate=90] at (axis cs:1e8,2e-7) {$t_{\min}^{-1/2}$};
\node[font=\small] at (axis cs:30,6e-7) {trapezoid error $\varepsilon_\eta$};
\end{loglogaxis}
\end{tikzpicture}
""" % (coords(xe[keep], np.maximum(e1[keep], 1e-9)), coords(xe[keep], np.maximum(e2[keep], 1e-9)))
open("figs_sinum/fig_symbol.tex", "w").write(F)
print("symbol: plateau", e1[(xe > 3) & (xe < 300)].max(), " eps bound", 0.6*math.exp(-math.pi**2/eta))

# ---------------- Figure 3: relative energy error against the number of unknowns (square)
d5 = [225, 961, 3969, 16129, 65025]; dq = [961, 3969, 16129, 65025, 261121]
E = {"uni": (d5[:4], [[2.501e-1, 1.768e-1, 1.250e-1, 8.837e-2], [2.135e-1, 1.491e-1, 1.047e-1, 7.373e-2], [1.514e-1, 1.011e-1, 6.916e-2, 4.803e-2]]),
     "mu2": (d5, [[8.907e-2, 4.453e-2, 2.226e-2, 1.113e-2, 5.566e-3], [7.664e-2, 3.817e-2, 1.905e-2, 9.516e-3, 4.756e-3], [6.637e-2, 3.218e-2, 1.572e-2, 7.725e-3, 3.814e-3]]),
     "mu4": (d5, [[1.707e-2, 5.066e-3, 1.504e-3, 4.466e-4, 1.327e-4], [3.844e-2, 1.384e-2, 4.933e-3, 1.751e-3, 6.203e-4], [7.665e-2, 3.246e-2, 1.368e-2, 5.755e-3, 2.420e-3]]),
     "q2": (dq, [[5.031e-3, 9.004e-4, 1.488e-4, 2.359e-5, 3.733e-6], [1.041e-2, 2.072e-3, 3.877e-4, 7.046e-5, 1.281e-5], [1.275e-2, 2.837e-3, 6.118e-4, 1.299e-4, 2.749e-5]])}
try:                                                             # revision 3: errors from the directly measured differences
    import table_numbers as R; F_ = R.families(R.FAM2)
    for k_ in E:
        f_ = F_[k_]; Ns_ = [N_ for N_ in f_["Ns"] if N_ >= 16]; E[k_] = ([f_["n"][N_] for N_ in Ns_], [[f_["out"][s_]["err"][N_][0] for N_ in Ns_] for s_ in R.SS])
    print("figure 3: data from the logs of diff2d.py")
except Exception as ex_: print("figure 3: tabulated data (", ex_, ")")
sty = {"uni": ("vizpurple", "mark=triangle*,densely dotted", "$Q_1$, uniform"), "mu2": ("vizgreen", "mark=diamond*,densely dashed", "$Q_1$, $\\mu=2$"),
       "mu4": ("vizblue", "mark=*", "$Q_1$, $\\mu=4$"), "q2": ("vizorange", "mark=square*", "$Q_2$, $\\mu=6$")}
G = [r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1,horizontal sep=0.35cm,yticklabels at=edge left},width=0.385\linewidth,height=6.0cm,
  xmode=log,ymode=log,xmin=120,xmax=6e5,ymin=2e-6,ymax=0.5,grid=major,grid style={gray!25},tick label style={font=\footnotesize},
  label style={font=\small},title style={font=\small,yshift=-1ex},xlabel={unknowns},every axis plot/.append style={mark size=1.6pt},
  xtick={1e3,1e4,1e5}]"""]
for j, sv in enumerate(("1/4", "1/2", "3/4")):
    opt = "title={$s=%s$}" % sv + (",ylabel={relative energy error}" if j == 0 else "") + (",legend to name=convlegend,legend columns=4,legend style={font=\\small,draw=none,/tikz/every even column/.append style={column sep=0.8em}}" if j == 0 else "")
    G.append("\\nextgroupplot[%s]" % opt)
    for k in ("uni", "mu2", "mu4", "q2"):
        c, m, lab = sty[k]; G.append("\\addplot[%s,%s,line width=0.9pt,mark options={solid,fill=%s}] coordinates {%s};" % (c, m, c, coords(E[k][0], E[k][1][j])))
        if j == 0: G.append("\\addlegendentry{%s}" % lab)
G.append("\\end{groupplot}\n\\node[anchor=north] at ($(group c2r1.south)+(0,-1.0cm)$) {\\pgfplotslegendfromname{convlegend}};\n\\end{tikzpicture}\n")
open("figs_sinum/fig_convergence.tex", "w").write("\n".join(G))

# ---------------- Figure 4: preconditioner: smallest eigenvalue of P^-1 A_K against s; CG iterations
sv = [0.05, 0.25, 0.5, 0.75, 0.95]; c1 = 2.864
lmin = {"uni": [0.928, 0.754, 0.693, 0.757, 0.929], "mu4": [0.873, 0.590, 0.491, 0.580, 0.867], "q2": [0.862, 0.553, 0.446, 0.545, 0.857]}
sb = np.linspace(0.02, 0.98, 25); bound = 1/(2*c1**(2*sb))
P = r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.7cm},width=0.48\linewidth,height=5.4cm,grid=major,grid style={gray!25},
  tick label style={font=\footnotesize},label style={font=\small},title style={font=\small,yshift=-1ex},every axis plot/.append style={mark size=1.6pt},
  legend style={font=\footnotesize,draw=none,at={(0.5,-0.36)},anchor=north,legend columns=2,/tikz/every even column/.append style={column sep=0.6em}},legend cell align=left]
\nextgroupplot[title={(a) spectrum of $P^{-1}A_K^{\mathrm c}$},xlabel={$s$},ylabel={smallest eigenvalue},xmin=0,xmax=1,ymin=0,ymax=1.08,
  xtick={0,0.25,0.5,0.75,1}]
\addplot[vizpurple,mark=triangle*,densely dotted,line width=0.9pt,mark options={solid,fill=vizpurple}] coordinates {%s};
\addlegendentry{$Q_1$, uniform}
\addplot[vizblue,mark=*,line width=0.9pt,mark options={solid,fill=vizblue}] coordinates {%s};
\addlegendentry{$Q_1$, $\mu=4$}
\addplot[vizorange,mark=square*,line width=0.9pt,mark options={solid,fill=vizorange}] coordinates {%s};
\addlegendentry{$Q_2$, $\mu=6$}
\addplot[gray,densely dashed,line width=0.8pt] coordinates {%s};
\addlegendentry{proved bound, $\mu=4$}
\addplot[black,line width=0.6pt,forget plot] coordinates {(0,1) (1,1)};
\nextgroupplot[title={(b) CG iterations, $s=\frac12$},xlabel={unknowns},ylabel={iterations},xmode=log,ymode=log,xmin=8e3,xmax=5e5,ymin=5,ymax=400,
  ytick={10,20,50,100,200},yticklabels={10,20,50,100,200},legend style={legend columns=1}]
\addplot[vizblue,mark=o,densely dashed,line width=0.9pt,mark options={solid}] coordinates {(16129,40) (65025,56)};
\addlegendentry{$Q_1$, $\mu=4$, diagonal scaling}
\addplot[vizorange,mark=square,densely dashed,line width=0.9pt,mark options={solid}] coordinates {(16129,129) (65025,199)};
\addlegendentry{$Q_2$, $\mu=6$, diagonal scaling}
\addplot[black,mark=*,line width=0.9pt,mark options={solid,fill=black}] coordinates {(16129,13) (65025,13) (261121,13)};
\addlegendentry{$Q_1$ and $Q_2$, preconditioner $P$}
\end{groupplot}
\end{tikzpicture}
""" % (coords(sv, lmin["uni"]), coords(sv, lmin["mu4"]), coords(sv, lmin["q2"]), coords(sb, bound))
open("figs_sinum/fig_precond.tex", "w").write(P)
print("figures written")
