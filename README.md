# Rigorous Kantorovich-Certified Unequal-Mass Planar & 3D Periodic Orbits in the Newtonian Three-Body Problem

[![Qedent Research](https://img.shields.io/badge/Qedent%20Research-Celestial%20Mechanics-0f172a?style=flat-square)](https://github.com/qedentresearch)
[![CAP Verified](https://img.shields.io/badge/mpmath.iv%20Kantorovich-8%20Rigorous%20CAP%20Proofs-16a34a?style=flat-square)](#certified-flagship-orbits)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

> **Plain-English Summary:** Unlike two planets orbiting each other cleanly in ellipses, three gravitational bodies usually fly apart chaotically ("the Three-Body Problem"). This project discovers **75 primitive unequal-mass repeating 3-body orbits** (including fully asymmetric `(1, 0.8, 0.6)` free-fall orbits and genuine 3D spatial orbits), polishes 10 flagship orbits to **60-digit precision** ($10^{-52}$ to $10^{-60}$), and produces **8 rigorous computer-assisted mathematical existence proofs** using outward-rounded 55-digit interval arithmetic (`mpmath.iv`) with Newton–Kantorovich safety margins up to **$1.24 \times 10^{19}$**.

---

## Certified Flagship Orbits

| Orbit ID | Slice | Masses $(m_1, m_2, m_3)$ | Topology / Word | 60-Digit Closure Residual | Kantorovich Margin | CAP Status |
|---|---|---|---|---:|---:|---|
| `EUL-050-L6` | Planar Eulerian | `(1, 1, 0.5)` | `ABaBAb` (len 6) | `2.73e-57` | `1.68e+08` | **CERTIFIED** (Kant+Banach) |
| `EUL-050-L8` | Planar Eulerian | `(1, 1, 0.5)` | `ABaBabAb` (len 8) | `1.33e-57` | `2.27e+05` | **CERTIFIED** (Kantorovich) |
| `EUL-075-L4` | Planar Eulerian | `(1, 1, 0.75)` | `ABab` (len 4) | `1.33e-56` | `1.67e+09` | **CERTIFIED** (Kant+Banach) |
| `FF-ASYM-5A` | Free-Fall Brake | `(1, 0.8, 0.6)` | `FF:32132` (len 5) | `1.46e-52` | — | 60-Digit Polished |
| `FF-ASYM-5B` | Free-Fall Brake | `(1, 0.8, 0.6)` | `FF:31213` (len 5) | `1.24e-54` | — | 60-Digit Polished |
| `3D-050-1x1` | 3D Axial Spatial | `(1, 1, 0.5)` | `3D:(1xy,1z)` | `6.62e-54` | `1.39e+18` | **CERTIFIED** (Kant+Banach) |
| `3D-075-1x1` | 3D Axial Spatial | `(1, 1, 0.75)` | `3D:(1xy,1z)` | `4.79e-53` | `2.85e+18` | **CERTIFIED** (Kant+Banach) |
| `3D-075-3x1` | 3D Axial Spatial | `(1, 1, 0.75)` | `3D:(3xy,1z)` | `5.15e-57` | `8.05e+12` | **CERTIFIED** (Kant+Banach) |
| `3D-150-1x1` | 3D Axial Spatial | `(1, 1, 1.5)` | `3D:(1xy,1z)` | `3.06e-53` | `1.05e+19` | **CERTIFIED** (Kant+Banach) |
| `3D-200-1x1` | 3D Axial Spatial | `(1, 1, 2.0)` | `3D:(1xy,1z)` | `1.12e-60` | `1.24e+19` | **CERTIFIED** (Kant+Banach) |

---

## Key Contributions

- **Algebraic Proof of Lagrange–Sundman Planarity Obstruction (Theorem 1):** Proves why strictly $\mathbf{L} = \mathbf{0}$ 3-body motion cannot escape a fixed 2D plane, motivating our minimal-angular-momentum 3D axial slice.
- **Order-20 C++20/OpenMP Adaptive Taylor Variational Engine (`hunter.cpp`, `analyze.cpp`):** Exact $12\times 12$ and $18\times 18$ monodromy propagation conserving energy to $4.44\times 10^{-16}$.
- **Rigorous Interval-Arithmetic CAP (`cap_kantorovich.py`):** Verifies Picard–Lindelöf a priori step enclosures, order-21 Lagrange remainders, and the strict Newton–Kantorovich inequality $2 Y_0 Z_2 < (1 - Z_0)^2$ in 55-digit outward-rounded `mpmath.iv`.

---

## Quick Start & Verification

```bash
bash reproduce.sh
# Or run the standalone 55-digit interval Kantorovich certifier directly:
python3 cap_kantorovich.py
```

---

## Author & Attribution

**Aarav Shah** — [Qedent Research](https://github.com/qedentresearch)  
Personal profile: [@aarav-shah2010](https://github.com/aarav-shah2010) · [aarav-shah2010.github.io](https://aarav-shah2010.github.io/)
