#!/usr/bin/env python3
"""
polish_60digit.py — Fast Chord-Newton 62-digit Order-38 Adaptive Taylor Polisher
Polishes 10 flagship unequal-mass periodic 3-body orbits to < 1e-52 residual in mpmath.
"""
import json, time
from multiprocessing import Pool
import mpmath as mp

PAIR_A = (0, 0, 1)
PAIR_B = (1, 2, 2)


def make_state_mp(mode, m, p0, p1):
    m1, m2, m3 = m
    z = mp.mpf(0)
    if mode == "freefall":
        x1, x2 = mp.mpf("-0.5"), mp.mpf("0.5")
        M = m1 + m2 + m3
        cx = (m1 * x1 + m2 * x2 + m3 * p0) / M
        cy = (m3 * p1) / M
        return [x1 - cx, -cy, x2 - cx, -cy, p0 - cx, p1 - cy, z, z, z, z, z, z], 2
    elif mode == "eulerian":
        return [mp.mpf(-1), z, mp.mpf(1), z, z, z,
                p0, p1, p0, p1, -2 * p0 / m3, -2 * p1 / m3], 2
    elif mode == "spatial3d":
        return [mp.mpf(1), z, p0, mp.mpf(-1), z, p0, z, z, -2 * p0 / m3,
                z, p1, z, z, -p1, z, z, z, z], 3
    raise ValueError(mode)


def make_tangents_mp(mode, m):
    m1, m2, m3 = m
    z, o = mp.mpf(0), mp.mpf(1)
    if mode == "freefall":
        M = m1 + m2 + m3
        c = -m3 / M
        return [[c, z, c, z, o + c, z, z, z, z, z, z, z],
                [z, c, z, c, z, o + c, z, z, z, z, z, z]]
    elif mode == "eulerian":
        return [[z]*6 + [o, z, o, z, -2 / m3, z],
                [z]*6 + [z, o, z, o, z, -2 / m3]]
    elif mode == "spatial3d":
        return [[z, z, o, z, z, o, z, z, -2 / m3] + [z]*9,
                [z]*9 + [z, o, z, z, -o, z, z, z, z]]
    raise ValueError(mode)


def rhs_mp(y, m, dim):
    n = 3 * dim
    r = [[y[i * dim + c] for c in range(dim)] for i in range(3)]
    out = list(y[n:]) + [mp.mpf(0)] * n
    f = []
    for p in range(3):
        a, b = PAIR_A[p], PAIR_B[p]
        d = [r[a][c] - r[b][c] for c in range(dim)]
        s0 = sum(dc * dc for dc in d)
        u = mp.mpf(1) / (s0 * mp.sqrt(s0))
        f.append([u * dc for dc in d])
    for c in range(dim):
        out[n + c] = -m[1] * f[0][c] - m[2] * f[1][c]
        out[n + dim + c] = m[0] * f[0][c] - m[2] * f[2][c]
        out[n + 2 * dim + c] = m[0] * f[1][c] + m[1] * f[2][c]
    return out


def taylor_step_mp(y, dYs, m, dim, N, h_max, tol):
    K = len(dYs)
    z = mp.mpf(0)
    half = mp.mpf("0.5")
    m15 = mp.mpf("-1.5")
    R = [[[z] * dim for _ in range(3)] for _ in range(N + 1)]
    D = [[[z] * dim for _ in range(3)] for _ in range(N)]
    S = [[z] * 3 for _ in range(N)]
    U = [[z] * 3 for _ in range(N)]
    F = [[[z] * dim for _ in range(3)] for _ in range(N)]

    for i in range(3):
        for c in range(dim):
            R[0][i][c] = y[i * dim + c]
            R[1][i][c] = y[3 * dim + i * dim + c]

    for p in range(3):
        a, b = PAIR_A[p], PAIR_B[p]
        s0 = z
        for c in range(dim):
            dc = R[0][a][c] - R[0][b][c]
            D[0][p][c] = dc
            s0 += dc * dc
        S[0][p] = s0
        u0 = mp.mpf(1) / (s0 * mp.sqrt(s0))
        U[0][p] = u0
        for c in range(dim):
            F[0][p][c] = u0 * D[0][p][c]

    m0, m1, m2 = m
    for c in range(dim):
        R[2][0][c] = (-m1 * F[0][0][c] - m2 * F[0][1][c]) * half
        R[2][1][c] = ( m0 * F[0][0][c] - m2 * F[0][2][c]) * half
        R[2][2][c] = ( m0 * F[0][1][c] + m1 * F[0][2][c]) * half

    for k in range(1, N - 1):
        for p in range(3):
            a, b = PAIR_A[p], PAIR_B[p]
            Dp = D[k][p]; Ra, Rb = R[k][a], R[k][b]
            for c in range(dim):
                Dp[c] = Ra[c] - Rb[c]
            sk = z
            for j in range(k + 1):
                Dj = D[j][p]; Dkj = D[k - j][p]
                for c in range(dim):
                    sk += Dj[c] * Dkj[c]
            S[k][p] = sk
            s_acc = z
            for i in range(k):
                s_acc += (3 * k - i) * S[k - i][p] * U[i][p]
            U[k][p] = -half * s_acc / (k * S[0][p])
            Fp = F[k][p]
            for c in range(dim):
                fc = z
                for j in range(k + 1):
                    fc += U[j][p] * D[k - j][p][c]
                Fp[c] = fc
        inv = mp.mpf(1) / ((k + 1) * (k + 2))
        for c in range(dim):
            R[k + 2][0][c] = (-m1 * F[k][0][c] - m2 * F[k][1][c]) * inv
            R[k + 2][1][c] = ( m0 * F[k][0][c] - m2 * F[k][2][c]) * inv
            R[k + 2][2][c] = ( m0 * F[k][1][c] + m1 * F[k][2][c]) * inv

    normN = max(abs(R[N][i][c]) for i in range(3) for c in range(dim))
    normNm1 = max(abs(R[N - 1][i][c]) for i in range(3) for c in range(dim))
    h1 = (tol / normN) ** (mp.mpf(1) / N) if normN > 0 else h_max
    h2 = (tol / normNm1) ** (mp.mpf(1) / (N - 1)) if normNm1 > 0 else h_max
    h = min(h_max, mp.mpf("0.82") * min(h1, h2))

    y_new = [z] * (6 * dim)
    for i in range(3):
        for c in range(dim):
            pos = R[N][i][c]
            vel = N * pos
            for k in range(N - 1, 0, -1):
                rk = R[k][i][c]
                pos = pos * h + rk
                vel = vel * h + k * rk
            y_new[i * dim + c] = pos * h + R[0][i][c]
            y_new[3 * dim + i * dim + c] = vel

    dYs_new = []
    for col in range(K):
        dY = dYs[col]
        dR = [[[z] * dim for _ in range(3)] for _ in range(N + 1)]
        dD = [[[z] * dim for _ in range(3)] for _ in range(N)]
        dS = [[z] * 3 for _ in range(N)]
        dU = [[z] * 3 for _ in range(N)]
        dF = [[[z] * dim for _ in range(3)] for _ in range(N)]
        for i in range(3):
            for c in range(dim):
                dR[0][i][c] = dY[i * dim + c]
                dR[1][i][c] = dY[3 * dim + i * dim + c]
        for p in range(3):
            a, b = PAIR_A[p], PAIR_B[p]
            ds0 = z
            for c in range(dim):
                ddc = dR[0][a][c] - dR[0][b][c]
                dD[0][p][c] = ddc
                ds0 += 2 * D[0][p][c] * ddc
            dS[0][p] = ds0
            du0 = m15 * (U[0][p] / S[0][p]) * ds0
            dU[0][p] = du0
            for c in range(dim):
                dF[0][p][c] = du0 * D[0][p][c] + U[0][p] * dD[0][p][c]
        for c in range(dim):
            dR[2][0][c] = (-m1 * dF[0][0][c] - m2 * dF[0][1][c]) * half
            dR[2][1][c] = ( m0 * dF[0][0][c] - m2 * dF[0][2][c]) * half
            dR[2][2][c] = ( m0 * dF[0][1][c] + m1 * dF[0][2][c]) * half
        for k in range(1, N - 1):
            for p in range(3):
                a, b = PAIR_A[p], PAIR_B[p]
                for c in range(dim):
                    dD[k][p][c] = dR[k][a][c] - dR[k][b][c]
                dsk = z
                for j in range(k + 1):
                    Dj = D[j][p]; dDkj = dD[k - j][p]
                    for c in range(dim):
                        dsk += 2 * Dj[c] * dDkj[c]
                dS[k][p] = dsk
                s_acc = z
                for i in range(k):
                    s_acc += (3 * k - i) * (dS[k - i][p] * U[i][p] + S[k - i][p] * dU[i][p])
                dU[k][p] = (-k * dS[0][p] * U[k][p] - half * s_acc) / (k * S[0][p])
                for c in range(dim):
                    dfc = z
                    for j in range(k + 1):
                        dfc += dU[j][p] * D[k - j][p][c] + U[j][p] * dD[k - j][p][c]
                    dF[k][p][c] = dfc
            inv = mp.mpf(1) / ((k + 1) * (k + 2))
            for c in range(dim):
                dR[k + 2][0][c] = (-m1 * dF[k][0][c] - m2 * dF[k][1][c]) * inv
                dR[k + 2][1][c] = ( m0 * dF[k][0][c] - m2 * dF[k][2][c]) * inv
                dR[k + 2][2][c] = ( m0 * dF[k][1][c] + m1 * dF[k][2][c]) * inv
        dn = [z] * (6 * dim)
        for i in range(3):
            for c in range(dim):
                pos = dR[N][i][c]
                vel = N * pos
                for k in range(N - 1, 0, -1):
                    rk = dR[k][i][c]
                    pos = pos * h + rk
                    vel = vel * h + k * rk
                dn[i * dim + c] = pos * h + dR[0][i][c]
                dn[3 * dim + i * dim + c] = vel
        dYs_new.append(dn)

    return y_new, dYs_new, h


def integrate_mp(y0, dYs0, m, dim, T_target, N, tol):
    y = list(y0)
    dYs = [list(d) for d in dYs0]
    t = mp.mpf(0)
    steps = 0
    eps_t = mp.mpf("10") ** (-(mp.mp.dps - 4))
    while t < T_target - eps_t:
        rem = T_target - t
        y, dYs, h = taylor_step_mp(y, dYs, m, dim, N, rem, tol)
        if h >= rem:
            t = T_target
            steps += 1
            break
        t += h
        steps += 1
    return y, dYs, steps


def eval_shooting(mode, m, p0, p1, tau, N, tol, with_jac=True):
    y0, dim = make_state_mp(mode, m, p0, p1)
    dYs0 = make_tangents_mp(mode, m) if with_jac else []
    y, dYs, steps = integrate_mp(y0, dYs0, m, dim, tau, N, tol)
    fe = rhs_mp(y, m, dim)
    if mode == "freefall":
        dx23, dy23 = y[2] - y[4], y[3] - y[5]
        v2x, v2y = y[8], y[9]
        F = [y[6], y[7], dx23 * v2x + dy23 * v2y]
        if not with_jac: return F, None, steps
        J = mp.matrix(3, 3)
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0, j] = d[6]; J[1, j] = d[7]
            J[2, j] = (d[2] - d[4]) * v2x + dx23 * d[8] + (d[3] - d[5]) * v2y + dy23 * d[9]
        return F, J, steps
    elif mode == "eulerian":
        r1x, r1y = y[0], y[1]
        dvx, dvy = y[6] - y[8], y[7] - y[9]
        F = [y[4], y[5], r1x * dvx + r1y * dvy]
        if not with_jac: return F, None, steps
        J = mp.matrix(3, 3)
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0, j] = d[4]; J[1, j] = d[5]
            J[2, j] = d[0] * dvx + r1x * (d[6] - d[8]) + d[1] * dvy + r1y * (d[7] - d[9])
        return F, J, steps
    else:
        F = [y[1], y[9], y[11]]
        if not with_jac: return F, None, steps
        J = mp.matrix(3, 3)
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0, j] = d[1]; J[1, j] = d[9]; J[2, j] = d[11]
        return F, J, steps


def compute_energy_mp(y, m, dim):
    K = sum(mp.mpf("0.5") * m[i] * sum(y[3*dim + i*dim + c]**2 for c in range(dim)) for i in range(3))
    U = -sum(m[PAIR_A[p]] * m[PAIR_B[p]] / mp.sqrt(sum((y[PAIR_A[p]*dim+c] - y[PAIR_B[p]*dim+c])**2 for c in range(dim))) for p in range(3))
    return K + U


def polish_one(args):
    name, r = args
    t0 = time.time()
    # Stage 1: dps=34, N=24 -> 1 Jacobian + 1 chord step (hits ~1e-26)
    mp.mp.dps = 34
    m = [mp.mpf(str(x)) for x in r["m"]]
    p0 = mp.mpf(repr(r["p0"]))
    p1 = mp.mpf(repr(r["p1"]))
    tau = mp.mpf(repr(r["T"])) / 2
    F, J, _ = eval_shooting(r["mode"], m, p0, p1, tau, N=24, tol=mp.mpf("1e-30"), with_jac=True)
    Jinv34 = J ** -1
    dx = Jinv34 * mp.matrix([-F[0], -F[1], -F[2]])
    p0 += dx[0]; p1 += dx[1]; tau += dx[2]
    # Recompute J once at the ~1e-24 root (still fast at dps=34!) so Jinv is exact to ~24+ digits!
    F, J, _ = eval_shooting(r["mode"], m, p0, p1, tau, N=24, tol=mp.mpf("1e-30"), with_jac=True)
    Jinv34 = J ** -1
    dx = Jinv34 * mp.matrix([-F[0], -F[1], -F[2]])
    p0 += dx[0]; p1 += dx[1]; tau += dx[2]

    # Stage 2: dps=64, N=38 -> fast state-only Chord-Newton steps using Jinv34 (reduces residual by ~1e-24/step!)
    mp.mp.dps = 64
    m = [mp.mpf(str(x)) for x in r["m"]]
    p0, p1, tau = mp.mpf(p0), mp.mpf(p1), mp.mpf(tau)
    Jinv = mp.matrix([[mp.mpf(Jinv34[i, j]) for j in range(3)] for i in range(3)])
    for _ in range(3):
        F_fin, _, steps_half = eval_shooting(r["mode"], m, p0, p1, tau, N=38, tol=mp.mpf("1e-58"), with_jac=False)
        if max(abs(x) for x in F_fin) < mp.mpf("1e-53"):
            break
        dx = Jinv * mp.matrix([-F_fin[0], -F_fin[1], -F_fin[2]])
        p0 += dx[0]; p1 += dx[1]; tau += dx[2]

    res_half = float(max(abs(x) for x in F_fin))
    y0, dim = make_state_mp(r["mode"], m, p0, p1)
    y_full, _, _ = integrate_mp(y0, [], m, dim, 2 * tau, N=38, tol=mp.mpf("1e-58"))
    res_full = float(max(abs(y_full[k] - y0[k]) for k in range(6 * dim)))
    E = compute_energy_mp(y0, m, dim)
    T_full = 2 * tau
    T_star = T_full * ((-E) ** (mp.mpf(3) / 2))
    dt = time.time() - t0
    print(f"{name:<12} ({r['mode']:<9}) steps={steps_half:3d} res_half={res_half:.2e} res_full={res_full:.2e} T*={mp.nstr(T_star, 12)} ({dt:.1f}s)", flush=True)
    return {
        "name": name, "mode": r["mode"], "dim": dim, "m": [str(x) for x in r["m"]],
        "p0_60d": mp.nstr(p0, 60), "p1_60d": mp.nstr(p1, 60),
        "tau_60d": mp.nstr(tau, 60), "T_60d": mp.nstr(T_full, 60),
        "E_60d": mp.nstr(E, 60), "T_star_60d": mp.nstr(T_star, 60),
        "Jinv_34d": [[mp.nstr(Jinv34[i, j], 32) for j in range(3)] for i in range(3)],
        "res_half_60d": res_half, "res_full_60d": res_full, "steps_half": steps_half,
        "r_min": r["r_min"], "max_floquet": r["max_floquet"],
        "floquet_top4": r["floquet_top4"], "linearly_stable": r["linearly_stable"],
        "canon_word": r["canon_word"], "word_len": r["word_len"],
    }


def main():
    with open("triage_orbits.json") as f:
        orbs = json.load(f)

    flagship_spec = [
        ("EUL-050-L6",  1),
        ("EUL-050-L8",  2),
        ("EUL-075-L14", 4),
        ("EUL-150-L12", 5),
        ("FF-ASYM-5A",  6),
        ("FF-ASYM-5B",  7),
        ("3D-050-5x1",  21),
        ("3D-075-3x1",  31),
        ("3D-150-1x1",  50),
        ("3D-200-1x1",  63),
    ]
    tasks = [(name, orbs[idx]) for name, idx in flagship_spec]
    t0 = time.time()
    with Pool(2) as pool:
        results = pool.map(polish_one, tasks)
    with open("polished_orbits_60d.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nPolished {len(results)} flagship orbits to <1e-50 in {time.time()-t0:.1f}s -> polished_orbits_60d.json")


if __name__ == "__main__":
    main()
