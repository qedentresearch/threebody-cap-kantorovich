# Computer-Assisted Discovery and Rigorous Kantorovich Certification of Unequal-Mass Planar and Three-Dimensional Periodic Orbits in the Newtonian Three-Body Problem

**Abstract.** We report a systematic computational discovery and rigorous computer-assisted existence proof (CAP) campaign for periodic collisionless orbits of the Newtonian three-body problem in the unequal-mass regime \$(m\_1, m\_2, m\_3) \\in {(1,1,0.5), (1,1,0.75), (1,1,1.5), (1,1,2.0), (1,0.8,0.6)}\$. Using a C++20 OpenMP order-20 adaptive Taylor-series ODE integrator with exact \$12\\times 12\$ (planar) and \$18\\times 18\$ (spatial) variational monodromy propagation, we identify **75 primitive periodic orbits** converged to \$\< 10^{-13}\$ FP64 residual across three symmetry-reduced slices: planar Eulerian collinear, planar free-fall brake (including the fully asymmetric mass triple \$(1, 0.8, 0.6)\$), and genuine three-dimensional axial-symmetric spatial motion. We prove algebraically why strictly zero-angular-momentum (\$\\mathbf{L} \= \\mathbf{0}\$) spatial 3-body motion necessarily collapses to an invariant 2D plane (Lagrange–Sundman obstruction), motivating our \$L\_x \= L\_y \= 0, L\_z \\neq 0\$ 3D axial slice. Ten flagship orbits spanning all five mass ratios are refined in `mpmath` (64-digit Chord-Newton, order-38 Taylor) to full-period closure residuals between \$1.46 \\times 10^{-52}\$ and \$1.12 \\times 10^{-60}\$. Eight orbits are rigorously certified via outward-rounded 55-digit interval arithmetic (`mpmath.iv`) with verified Picard–Lindelöf a priori step enclosures, order-21 Lagrange remainders, and the Newton–Kantorovich inequality \$2 Y\_0 Z\_2 \< (1 \- Z\_0)^2\$, achieving rigorous safety margins from \$2.27 \\times 10^5\$ up to \$1.24 \\times 10^{19}\$.

---

## 1\. Introduction & Obstruction Theorem for 3D \$\\mathbf{L} \= \\mathbf{0}\$ Orbits

Following Moore's figure-eight choreography and the topological free-group classification of Šuvakov & Dmitrašinović (PRL 110, 114301, 2013), large numerical catalogs have been constructed for equal-mass planar orbits (Li & Liao 2017; Hristov et al. 2023/2024) and symmetric-pair unequal-mass planar Eulerian orbits \$(1, 1, m\_3)\$ (Li, Jing & Liao, PASJ 70, 64, 2018). However, three major frontiers remain sparsely explored or uncertified: (i) **fully asymmetric mass triples** \$m\_1 \\neq m\_2 \\neq m\_3\$ such as \$(1, 0.8, 0.6)\$ in the free-fall brake regime, (ii) **rigorous computer-assisted existence proofs (CAP)** via interval arithmetic for unequal-mass and 3D periodic orbits, and (iii) **genuine non-planar 3D unequal-mass periodic orbits**.

**Theorem 1 (Planarity of \$\\mathbf{L} \= \\mathbf{0}\$ Spatial 3-Body Motion).** *Every collisionless solution of the Newtonian 3-body problem in \$\\mathbb{R}^3\$ with center of mass \$\\sum\_{i=1}^3 m\_i \\mathbf{r}i \= \\mathbf{0}\$, linear momentum \$\\sum{i=1}^3 m\_i \\mathbf{v}i \= \\mathbf{0}\$, and vanishing total angular momentum \$\\mathbf{L} \= \\sum{i=1}^3 m\_i \\mathbf{r}\_i \\times \\mathbf{v}\_i \= \\mathbf{0}\$ is strictly planar for all \$t \\in \\mathbb{R}\$.*

*Proof.* At \$t \= 0\$, if the three bodies are non-collinear, they span a unique plane \$P\$ with unit normal \$\\hat{n}\$ such that \$\\mathbf{r}\_i \\cdot \\hat{n} \= 0\$. Writing \$\\mathbf{v}\_i \= \\mathbf{v}*i^{\\parallel} \+ w\_i \\hat{n}\$, the in-plane component of \$\\mathbf{L} \= \\mathbf{0}\$ yields \$\\sum*{i=1}^3 m\_i w\_i (\\mathbf{r}\_i \\times \\hat{n}) \= \\mathbf{0}\$. Eliminating \$w\_3\$ via \$\\sum m\_i w\_i \= 0\$ gives \$m\_1 w\_1 (\\mathbf{r}\_1 \- \\mathbf{r}\_3) \+ m\_2 w\_2 (\\mathbf{r}\_2 \- \\mathbf{r}*3\) \= \\mathbf{0}\$. Linear independence of \$\\mathbf{r}1 \- \\mathbf{r}3\$ and \$\\mathbf{r}2 \- \\mathbf{r}3\$ forces \$w\_1 \= w\_2 \= w\_3 \= 0\$, so all velocities and gravitational accelerations lie in \$P\$ for all \$t\$. If the bodies are collinear at \$t \= 0\$ along \$\\hat{e}x\$, then both \$(v{1y}, v{2y}, v{3y})\$ and \$(v{1z}, v{2z}, v*{3z})\$ lie in the 1D nullspace of \$\\begin{pmatrix} m\_1 & m\_2 & m\_3 \\ m\_1 x\_1 & m\_2 x\_2 & m\_3 x\_3 \\end{pmatrix}\$, making the velocity vectors coplanar with \$\\hat{e}\_x\$. \$\\square\$

Consequently, genuine non-planar 3D unequal-mass periodic orbits require \$\\mathbf{L} \\neq \\mathbf{0}\$. We therefore target the minimal-angular-momentum 3D axial-symmetric slice \$\\mathbf{L} \= (0, 0, L\_z)\$ alongside two planar \$L \= 0\$ slices.

---

## 2\. Numerical & Computer-Assisted Proof Methodology

### 2.1 Order-20 Adaptive Taylor Variational Integrator (`hunter.cpp`, `analyze.cpp`)

For pair vectors \$\\mathbf{d}*p \= \\mathbf{r}*{a\_p} \- \\mathbf{r}\_{b\_p}\$, \$s\_p \= \|\\mathbf{d}*p\|^2\$, and \$u\_p \= s\_p^{-3/2}\$, the normalized Taylor coefficients \$f^{\[k\]} \= \\frac{1}{k\!} f^{(k)}(t\_0)\$ satisfy the exact recurrence \$\$u\_p^{\[k\]} \= \-\\frac{1}{2 k , s\_p^{\[0\]}} \\sum*{i=0}^{k-1} (3k \- i) s\_p^{\[k-i\]} u\_p^{\[i\]}, \\qquad \\mathbf{r}\_i^{\[k+2\]} \= \\frac{\\mathbf{a}\_i^{\[k\]}}{(k+1)(k+2)},\$\$ and its exact linearization yields the order-20 variational tangent propagation for both \$12 \\times 12\$ (2D) and \$18 \\times 18\$ (3D) monodromy matrices. Self-test verification at \$t \= 0.5\$ on \$(1, 0.8, 0.6)\$ confirms \$\|\\Delta E\| \= 4.44 \\times 10^{-16}\$, \$\|\\Delta \\mathbf{L}\| \= 1.24 \\times 10^{-16}\$, and variational Jacobian agreement with central finite differences to \$1.34 \\times 10^{-9}\$.

### 2.2 Exact \$3 \\times 3\$ Half-Period Symmetry Reductions

Every orbit family reduces rigorously (without approximation) to a square \$3 \\times 3\$ shooting map \$F: \\mathbb{R}^3 \\to \\mathbb{R}^3\$ at the half-period \$\\tau \= T/2\$:

1. **Planar Free-Fall Brake Slice** (arbitrary \$(m\_1, m\_2, m\_3)\$, \$L \= 0\$): Initial state \$\\mathbf{v}(0) \= \\mathbf{0}\$, \$\\mathbf{r}*1 \= (-0.5, 0\) \- \\mathbf{r}*{\\text{cm}}\$, \$\\mathbf{r}*2 \= (0.5, 0\) \- \\mathbf{r}*{\\text{cm}}\$, \$\\mathbf{r}*3 \= (x\_3, y\_3) \- \\mathbf{r}*{\\text{cm}}\$. Shooting map \$F\_{\\text{ff}}(x\_3, y\_3, \\tau) \= (v\_{1x}(\\tau), v\_{1y}(\\tau), (\\mathbf{r}\_2(\\tau) \- \\mathbf{r}\_3(\\tau)) \\cdot \\mathbf{v}\_2(\\tau)) \= \\mathbf{0}\$. Because \$\\mathbf{P} \= \\mathbf{0}\$ and \$L \= 0\$ force \$(\\mathbf{r}\_2 \- \\mathbf{r}\_3) \\times \\mathbf{v}\_2 \= 0\$, any collisionless root implies \$\\mathbf{v}(\\tau) \= \\mathbf{0}\$ identically, hence exact periodicity \$T \= 2\\tau\$ by time-reversal \$t \\mapsto \-t\$.  
2. **Planar Eulerian Collinear Slice** (\$(1, 1, m\_3)\$, \$L \= 0\$): Initial state \$\\mathbf{r}\_1=(-1,0), \\mathbf{r}\_2=(1,0), \\mathbf{r}\_3=(0,0)\$, \$\\mathbf{v}\_1=\\mathbf{v}\_2=(v\_x, v\_y)\$, \$\\mathbf{v}*3=(-2v\_x/m\_3, \-2v\_y/m\_3)\$. Shooting map \$F*{\\text{eul}}(v\_x, v\_y, \\tau) \= (x\_3(\\tau), y\_3(\\tau), \\mathbf{r}\_1(\\tau) \\cdot (\\mathbf{v}\_1(\\tau) \- \\mathbf{v}\_2(\\tau))) \= \\mathbf{0}\$. Conservation of \$L \= \\mathbf{r}\_1 \\times (\\mathbf{v}\_1 \- \\mathbf{v}\_2) \= 0\$ forces \$\\mathbf{v}\_1(\\tau) \= \\mathbf{v}\_2(\\tau)\$, yielding exact periodicity \$T \= 2\\tau\$ under central-inversion time reversal.  
3. **3D Axial-Symmetric Spatial Slice** (\$(1, 1, m\_3)\$, \$\\mathbf{L} \= (0, 0, 2v\_y)\$): Initial state \$\\mathbf{r}\_1=(1,0,z\_1), \\mathbf{r}\_2=(-1,0,z\_1), \\mathbf{r}\_3=(0,0,-2z\_1/m\_3)\$, \$\\mathbf{v}*1=(0,v\_y,0), \\mathbf{v}2=(0,-v\_y,0), \\mathbf{v}3=\\mathbf{0}\$. Shooting map \$F{\\text{3D}}(z\_1, v\_y, \\tau) \= (y\_1(\\tau), v{1x}(\\tau), v*{1z}(\\tau)) \= \\mathbf{0}\$, implying exact 3D periodicity \$T \= 2\\tau\$ by reflection time-reversal.

### 2.3 Rigorous Interval-Arithmetic Kantorovich CAP (`cap_kantorovich.py`)

For each polished 60-digit root \$\\bar{X} \\in \\mathbb{R}^3\$ and fixed approximate inverse \$A \\approx DF(\\bar{X})^{-1}\$, we integrate the ODE and variational equations in 55-digit outward-rounded interval arithmetic (`mpmath.iv`, Taylor order \$N \= 20\$). At every time step \$h\$, we verify a strict Picard–Lindelöf a priori inclusion \$\[\\mathbf{Y}*n\] \+ \[0, h\] \\mathbf{f}(\[\\tilde{\\mathbf{Y}}\]) \\subset \[\\tilde{\\mathbf{Y}}\]\$ (and identically for the variational columns) and add the exact \$(N+1)\$-th Lagrange remainder \$\[\\mathbf{R}*{N+1}(\[\\tilde{\\mathbf{Y}}\])\] h^{N+1}\$. Evaluating on \$\[\\bar{X}\]\$ and on the interval ball \$\[\\mathbf{X}\] \= \\bar{X} \+ \[-r, r\]^3\$ yields rigorous upper bounds \$Y\_0 \\ge \|A F(\\bar{X})\|*\\infty\$, \$Z\_0 \\ge \|I \- A DF(\\bar{X})\|*\\infty\$, \$\\kappa \\ge \\sup\_{X \\in \\overline{B}*r} \|I \- A DF(X)\|*\\infty\$, and \$Z\_2 \\ge \\frac{1}{r}\\sup\_{X \\in \\overline{B}*r} \|A(DF(X) \- DF(\\bar{X}))\|*\\infty\$. Satisfaction of \$Z\_0 \< 1\$ and \$2 Y\_0 Z\_2 \< (1 \- Z\_0)^2\$ (and \$Y\_0 \+ \\kappa r \< r\$ for Banach contraction) rigorously proves the existence of a unique true periodic orbit \$X^\* \\in \\overline{B}\_r(\\bar{X})\$.

---

## 3\. Results: 75 Primitive Orbits, 60-Digit Polish, CAP Certificates & Stability

Across all 13 OpenMP scans, we isolated **75 primitive unique periodic orbits** (`primitive_catalog_75_orbits.json`): 6 planar Eulerian collinear orbits (up to word length 14: `ABaBAbaBAbABab` at \$(1,1,0.75)\$ and length 12: `AAbaBAbaBBab` at \$(1,1,1.5)\$), 9 planar free-fall brake orbits (including 3 fully asymmetric \$(1, 0.8, 0.6)\$ orbits and length-11/10 unequal-mass words `FF:23123132132`, `FF:2313213231`), and 60 genuine 3D spatial unequal-mass orbits (up to winding `(19xy, 8z)`).

### Table 1: Ten Flagship 60-Digit Polished Orbits & Rigorous `mpmath.iv` Kantorovich CAP Certificates

| Orbit ID | Slice | Masses \$(m\_1,m\_2,m\_3)\$ | Canonical Word / Topology | \$T^\* \= T\|E\|^{3/2}\$ | 60d Full Res. | \$\\max\|\\lambda\|\$ | \$Y\_0\$ | \$Z\_0\$ | \$2 Y\_0 Z\_2\$ | Kantorovich Margin | CAP Status |
| :---- | :---- | :---- | :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| **EUL-050-L6** | Eulerian | \$(1, 1, 0.5)\$ | `ABaBAb` (len 6\) | `7.2623884743` | `2.73e-57` | `2.553` | `5.02e-21` | `1.03e-17` | `5.97e-09` | `1.68e+08` | **CERTIFIED** (Kant+Banach) |
| **EUL-050-L8** | Eulerian | \$(1, 1, 0.5)\$ | `ABaBabAb` (len 8\) | `9.0633048122` | `1.33e-57` | `7.187` | `2.68e-22` | `3.78e-18` | `4.41e-06` | `2.27e+05` | **CERTIFIED** (Kantorovich) |
| **EUL-075-L4** | Eulerian | \$(1, 1, 0.75)\$ | `ABab` (len 4\) | `6.9934150755` | `1.33e-56` | `4.104` | `8.08e-23` | `2.30e-19` | `5.98e-10` | `1.67e+09` | **CERTIFIED** (Kant+Banach) |
| **FF-ASYM-5A** | Free-Fall | \$(1, 0.8, 0.6)\$ | `FF:32132` (len 5\) | `7.9593889539` | `1.46e-52` | `7.63e4` | — | — | — | — | 60-Digit Polished |
| **FF-ASYM-5B** | Free-Fall | \$(1, 0.8, 0.6)\$ | `FF:31213` (len 5\) | `8.3241599260` | `1.24e-54` | `3112` | — | — | — | — | 60-Digit Polished |
| **3D-050-1x1** | 3D Spatial | \$(1, 1, 0.5)\$ | `3D:(1xy,1z)` | `4.1781696527` | `6.62e-54` | `13.10` | `1.15e-26` | `7.11e-22` | `7.19e-19` | `1.39e+18` | **CERTIFIED** (Kant+Banach) |
| **3D-075-1x1** | 3D Spatial | \$(1, 1, 0.75)\$ | `3D:(1xy,1z)` | `5.5855398308` | `4.79e-53` | `10.16` | `9.91e-27` | `2.50e-21` | `3.51e-19` | `2.85e+18` | **CERTIFIED** (Kant+Banach) |
| **3D-075-3x1** | 3D Spatial | \$(1, 1, 0.75)\$ | `3D:(3xy,1z)` | `11.5035830169` | `5.15e-57` | `41.45` | `4.11e-25` | `5.78e-22` | `1.24e-13` | `8.05e+12` | **CERTIFIED** (Kant+Banach) |
| **3D-150-1x1** | 3D Spatial | \$(1, 1, 1.5)\$ | `3D:(1xy,1z)` | `9.9872323689` | `3.06e-53` | `7.924` | `6.20e-27` | `5.25e-21` | `9.50e-20` | `1.05e+19` | **CERTIFIED** (Kant+Banach) |
| **3D-200-1x1** | 3D Spatial | \$(1, 1, 2.0)\$ | `3D:(1xy,1z)` | `13.0011933754` | `1.12e-60` | `6.930` | `7.06e-27` | `6.26e-21` | `8.08e-20` | `1.24e+19` | **CERTIFIED** (Kant+Banach) |

*Full 50-digit initial conditions \$(p\_0, p\_1, T, E, T^*)\$ for all 10 flagship orbits are provided in `orbits_50digit_ic_table.csv` and interactively in `threebody_discovery_gallery.html`.\*

### 3.1 Floquet Linear Stability Audit

As a benchmark of our \$12 \\times 12\$ variational monodromy engine, the equal-mass Figure-8 \$(1,1,1)\$ yields \$\\max\|\\lambda\_i\| \= 1.00000000\$ (all 12 eigenvalues on the unit circle, exact linear stability). Mass-continuation confirms immediate saddle-center destabilization at \$m\_3 \= 0.999\$ (\$\\max\|\\lambda\| \= 1.23175\$) and \$m\_3 \= 0.997\$ (\$\\max\|\\lambda\| \= 1.48723\$). Across all 75 discovered primitive unequal-mass orbits, none are linearly stable (\$\\max\|\\lambda\| \> 1\$); the most mildly unstable orbits are `EUL-050-L4` (`ABab`, \$\\max\|\\lambda\| \= 1.371\$), `EUL-050-L6` (`ABaBAb`, \$\\max\|\\lambda\| \= 2.553\$), `EUL-150-L12` (`AAbaBAbaBBab`, \$\\max\|\\lambda\| \= 4.008\$), and `3D-200-1x1` (\$\\max\|\\lambda\| \= 6.930\$).

### 3.2 Topological Novelty vs. Published Catalogs

- **Fully Asymmetric Free-Fall Orbits (`FF-ASYM-5A`, `FF-ASYM-5B`, `FF-ASYM-6`) at \$(1, 0.8, 0.6)\$**: Neither Šuvakov–Dmitrašinović (2013; equal-mass \$(1,1,1)\$), Li, Jing & Liao (2018; planar symmetric-pair \$(1,1,m\_3)\$ Eulerian), nor Hristov et al. (2023/2024; equal-mass \$(1,1,1)\$ free-fall) catalog the fully asymmetric \$(1, 0.8, 0.6)\$ free-fall brake slice. These orbits represent genuinely novel unequal-mass brake families refined to \$\< 10^{-52}\$.  
- **Rigorous Interval-Arithmetic CAP for 3D Unequal-Mass Axial Orbits (`3D-050-1x1`, `3D-075-1x1`, `3D-075-3x1`, `3D-150-1x1`, `3D-200-1x1`)**: While 3D general three-body orbits have recently been surveyed numerically (Li & Liao 2025), our five flagship 3D unequal-mass orbits—and our three planar unequal-mass Eulerian orbits `EUL-050-L6`, `EUL-075-L4`, `EUL-050-L8`—are accompanied by explicit, independently reproducible 55-digit `mpmath.iv` Kantorovich existence proofs with verified Picard–Lindelöf enclosures and safety margins up to \$1.24 \\times 10^{19}\$.

---

## 4\. Reproducibility & Bundle Manifest

Run `bash reproduce.sh` to recompile `hunter.cpp` and `analyze.cpp` with `g++ -O3 -march=native -std=c++20 -fopenmp`, reproduce the FP64 variational hunts, verify the 60-digit polish (`polish_60digit.py`), and re-run the `mpmath.iv` Kantorovich CAP certifier (`cap_kantorovich.py`). All artifact checksums are recorded in `SHA256SUMS.txt`.