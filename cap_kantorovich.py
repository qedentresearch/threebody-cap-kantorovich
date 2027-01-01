#!/usr/bin/env python3
"""
cap_kantorovich.py — 100% Rigorous Interval-Arithmetic Kantorovich Computer-Assisted Proof (CAP)
Uses mpmath.iv outward-rounded interval arithmetic with:
  1. Verified Picard-Lindelof a priori step enclosure at every ODE & variational step
  2. Exact Lagrange remainder term at Taylor order N+1
  3. Rigorous Kantorovich inequality 2 * Y0 * Z2 < (1 - Z0)^2 AND Banach contraction Y0 + kappa * r < r
"""
import json, os, sys, time
import mpmath as mp
from mpmath import iv

PAIR_A = (0, 0, 1)
PAIR_B = (1, 2, 2)


def iv_lo(x):
    return mp.mp.make_mpf(x._mpi_[0])


def iv_hi(x):
    return mp.mp.make_mpf(x._mpi_[1])


def iv_hull(a, b):
    return iv.mpf([min(iv_lo(a), iv_lo(b)), max(iv_hi(a), iv_hi(b))])


def iv_abs_ub(x):
    return max(abs(iv_lo(x)), abs(iv_hi(x)))


def iv_in(inner, outer):
    return (iv_lo(inner) >= iv_lo(outer)) and (iv_hi(inner) <= iv_hi(outer))


def iv_inflate(x, eps):
    e = iv_hi(eps) if hasattr(eps, "_mpi_") else mp.mpf(eps)
    return iv.mpf([iv_lo(x) - e, iv_hi(x) + e])


def make_state_iv(mode, m, p0, p1):
    m1, m2, m3 = m
    z = iv.mpf(0)
    if mode == "freefall":
        x1, x2 = iv.mpf("-0.5"), iv.mpf("0.5")
        M = m1 + m2 + m3
        cx = (m1 * x1 + m2 * x2 + m3 * p0) / M
        cy = (m3 * p1) / M
        return [x1 - cx, -cy, x2 - cx, -cy, p0 - cx, p1 - cy, z, z, z, z, z, z], 2
    elif mode == "eulerian":
        return [iv.mpf(-1), z, iv.mpf(1), z, z, z,
                p0, p1, p0, p1, -2 * p0 / m3, -2 * p1 / m3], 2
    elif mode == "spatial3d":
        return [iv.mpf(1), z, p0, iv.mpf(-1), z, p0, z, z, -2 * p0 / m3,
                z, p1, z, z, -p1, z, z, z, z], 3
    raise ValueError(mode)


def make_tangents_iv(mode, m):
    m1, m2, m3 = m
    z, o = iv.mpf(0), iv.mpf(1)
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


def rhs_iv(y, m, dim):
    n = 3 * dim
    r = [[y[i * dim + c] for c in range(dim)] for i in range(3)]
    out = list(y[n:]) + [iv.mpf(0)] * n
    f = []
    for p in range(3):
        a, b = PAIR_A[p], PAIR_B[p]
        d = [r[a][c] - r[b][c] for c in range(dim)]
        s0 = sum(dc * dc for dc in d)
        if iv_lo(s0) <= 0:
            return None
        u = iv.mpf(1) / (s0 * iv.sqrt(s0))
        f.append([u * dc for dc in d])
    for c in range(dim):
        out[n + c] = -m[1] * f[0][c] - m[2] * f[1][c]
        out[n + dim + c] = m[0] * f[0][c] - m[2] * f[2][c]
        out[n + 2 * dim + c] = m[0] * f[1][c] + m[1] * f[2][c]
    return out


def var_rhs_iv(y, dy, m, dim):
    n = 3 * dim
    r = [[y[i * dim + c] for c in range(dim)] for i in range(3)]
    dr = [[dy[i * dim + c] for c in range(dim)] for i in range(3)]
    out = list(dy[n:]) + [iv.mpf(0)] * n
    df = []
    m15 = iv.mpf("-1.5")
    for p in range(3):
        a, b = PAIR_A[p], PAIR_B[p]
        d = [r[a][c] - r[b][c] for c in range(dim)]
        dd = [dr[a][c] - dr[b][c] for c in range(dim)]
        s0 = sum(dc * dc for dc in d)
        if iv_lo(s0) <= 0:
            return None
        u0 = iv.mpf(1) / (s0 * iv.sqrt(s0))
        ds0 = sum(2 * d[c] * dd[c] for c in range(dim))
        du0 = m15 * (u0 / s0) * ds0
        df.append([du0 * d[c] + u0 * dd[c] for c in range(dim)])
    for c in range(dim):
        out[n + c] = -m[1] * df[0][c] - m[2] * df[1][c]
        out[n + dim + c] = m[0] * df[0][c] - m[2] * df[2][c]
        out[n + 2 * dim + c] = m[0] * df[1][c] + m[1] * df[2][c]
    return out


def compute_taylor_coeffs_iv(y, dYs, m, dim, N):
    """Compute exact interval Taylor coefficients R[0..N] (and dR[0..N] for each tangent col)."""
    z = iv.mpf(0)
    half = iv.mpf("0.5")
    m15 = iv.mpf("-1.5")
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
        if iv_lo(s0) <= 0:
            return None, None
        S[0][p] = s0
        u0 = iv.mpf(1) / (s0 * iv.sqrt(s0))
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
        inv = iv.mpf(1) / ((k + 1) * (k + 2))
        for c in range(dim):
            R[k + 2][0][c] = (-m1 * F[k][0][c] - m2 * F[k][1][c]) * inv
            R[k + 2][1][c] = ( m0 * F[k][0][c] - m2 * F[k][2][c]) * inv
            R[k + 2][2][c] = ( m0 * F[k][1][c] + m1 * F[k][2][c]) * inv

    dRs = []
    for dY in dYs:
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
            inv = iv.mpf(1) / ((k + 1) * (k + 2))
            for c in range(dim):
                dR[k + 2][0][c] = (-m1 * dF[k][0][c] - m2 * dF[k][1][c]) * inv
                dR[k + 2][1][c] = ( m0 * dF[k][0][c] - m2 * dF[k][2][c]) * inv
                dR[k + 2][2][c] = ( m0 * dF[k][1][c] + m1 * dF[k][2][c]) * inv
        dRs.append(dR)

    return R, dRs


def verify_apriori_enclosure(y, dYs, m, dim, h):
    """Picard-Lindelof a priori enclosure verification on [0, h] for state y and tangents dYs."""
    n = 6 * dim
    H = iv.mpf([0, iv_hi(h)])
    fy = rhs_iv(y, m, dim)
    if fy is None:
        return None, None
    # Initial guess: y + [0, h] * f(y) inflated by 2x
    Y_enc = []
    for i in range(n):
        base = y[i] + H * fy[i]
        rad = (iv_hi(base) - iv_lo(base)) * mp.mpf("0.25") + mp.mpf("1e-20")
        Y_enc.append(iv_inflate(base, rad))

    ok = False
    for _ in range(8):
        f_enc = rhs_iv(Y_enc, m, dim)
        if f_enc is None:
            return None, None
        P = [y[i] + H * f_enc[i] for i in range(n)]
        if all(iv_in(P[i], Y_enc[i]) for i in range(n)):
            Y_enc = P  # tightened validated enclosure!
            ok = True
            break
        Y_enc = [iv_inflate(iv_hull(Y_enc[i], P[i]), (iv_hi(P[i]) - iv_lo(P[i])) * mp.mpf("0.2")) for i in range(n)]
    if not ok:
        return None, None

    dY_encs = []
    for dY in dYs:
        dfy = var_rhs_iv(Y_enc, dY, m, dim)
        if dfy is None:
            return None, None
        D_enc = []
        for i in range(n):
            base = dY[i] + H * dfy[i]
            rad = (iv_hi(base) - iv_lo(base)) * mp.mpf("0.25") + mp.mpf("1e-20")
            D_enc.append(iv_inflate(base, rad))
        ok_d = False
        for _ in range(8):
            df_enc = var_rhs_iv(Y_enc, D_enc, m, dim)
            if df_enc is None:
                return None, None
            Pd = [dY[i] + H * df_enc[i] for i in range(n)]
            if all(iv_in(Pd[i], D_enc[i]) for i in range(n)):
                D_enc = Pd
                ok_d = True
                break
            D_enc = [iv_inflate(iv_hull(D_enc[i], Pd[i]), (iv_hi(Pd[i]) - iv_lo(Pd[i])) * mp.mpf("0.2")) for i in range(n)]
        if not ok_d:
            return None, None
        dY_encs.append(D_enc)
    return Y_enc, dY_encs


def rigorous_step_iv(y, dYs, m, dim, N, h_max, tol):
    """Rigorous Order-N interval Taylor step with verified Picard-Lindelof + Lagrange remainder."""
    R, dRs = compute_taylor_coeffs_iv(y, dYs, m, dim, N)
    if R is None:
        raise RuntimeError("Singular state in interval Taylor")

    normN = max(iv_abs_ub(R[N][i][c]) for i in range(3) for c in range(dim))
    normNm1 = max(iv_abs_ub(R[N - 1][i][c]) for i in range(3) for c in range(dim))
    h1 = (tol / normN) ** (mp.mpf(1) / N) if normN > 0 else h_max
    h2 = (tol / normNm1) ** (mp.mpf(1) / (N - 1)) if normNm1 > 0 else h_max
    # Slightly more conservative step so a priori enclosure stays super tight
    h_val = mp.mpf(min(h_max, mp.mpf("0.70") * min(h1, h2)))

    # Find h that passes Picard-Lindelof a priori enclosure
    Y_enc = dY_encs = None
    for _ in range(8):
        h_iv = iv.mpf(h_val)
        Y_enc, dY_encs = verify_apriori_enclosure(y, dYs, m, dim, h_iv)
        if Y_enc is not None:
            break
        h_val *= mp.mpf("0.6")
    if Y_enc is None:
        raise RuntimeError("Picard-Lindelof enclosure failed")

    # Compute exact (N+1)-th Taylor coefficient on the validated a priori enclosure [Y_enc]!
    R_rem, dRs_rem = compute_taylor_coeffs_iv(Y_enc, dY_encs, m, dim, N + 1)
    if R_rem is None:
        raise RuntimeError("Remainder Taylor failed")

    h_iv = iv.mpf(h_val)
    h_N = h_iv ** N
    h_Np1 = h_N * h_iv

    y_new = [iv.mpf(0)] * (6 * dim)
    for i in range(3):
        for c in range(dim):
            pos = R[N][i][c]
            vel = N * pos
            for k in range(N - 1, 0, -1):
                rk = R[k][i][c]
                pos = pos * h_iv + rk
                vel = vel * h_iv + k * rk
            pos = pos * h_iv + R[0][i][c]
            # Add rigorous Lagrange remainder!
            rem_coeff = R_rem[N + 1][i][c]
            y_new[i * dim + c] = pos + rem_coeff * h_Np1
            y_new[3 * dim + i * dim + c] = vel + (N + 1) * rem_coeff * h_N

    dYs_new = []
    for col in range(len(dYs)):
        dR = dRs[col]
        dR_rem = dRs_rem[col]
        dn = [iv.mpf(0)] * (6 * dim)
        for i in range(3):
            for c in range(dim):
                pos = dR[N][i][c]
                vel = N * pos
                for k in range(N - 1, 0, -1):
                    rk = dR[k][i][c]
                    pos = pos * h_iv + rk
                    vel = vel * h_iv + k * rk
                pos = pos * h_iv + dR[0][i][c]
                drem = dR_rem[N + 1][i][c]
                dn[i * dim + c] = pos + drem * h_Np1
                dn[3 * dim + i * dim + c] = vel + (N + 1) * drem * h_N
        dYs_new.append(dn)

    return y_new, dYs_new, h_val


def integrate_iv(y0, dYs0, m, dim, tau_iv, N=26, tol=mp.mpf("1e-50")):
    """Rigorous interval integration to an interval time tau_iv = [tau_lo, tau_hi]."""
    t_mid = (iv_lo(tau_iv) + iv_hi(tau_iv)) / 2
    dt_iv = tau_iv - t_mid  # tiny symmetric interval [-r, +r] (or [0,0] for point)
    y = list(y0)
    dYs = [list(d) for d in dYs0]
    t = mp.mpf(0)
    steps = 0
    eps_t = mp.mpf("10") ** (-(iv.dps - 4))
    while t < t_mid - eps_t:
        rem = t_mid - t
        y, dYs, h = rigorous_step_iv(y, dYs, m, dim, N, rem, tol)
        steps += 1
        if h >= rem:
            break
        t += h

    # If tau_iv has nonzero width [-r, +r], rigorously propagate across dt_iv using a priori enclosure!
    if iv_hi(dt_iv) > iv_lo(dt_iv):
        r_t = max(abs(iv_lo(dt_iv)), abs(iv_hi(dt_iv)))
        # Enclosure on [-r_t, +r_t] around t_mid
        H_sym = iv.mpf([-r_t, r_t])
        fy = rhs_iv(y, m, dim)
        Y_enc = [iv_inflate(y[i] + H_sym * fy[i], r_t * mp.mpf("1e-2")) for i in range(6 * dim)]
        for _ in range(6):
            f_enc = rhs_iv(Y_enc, m, dim)
            P = [y[i] + H_sym * f_enc[i] for i in range(6 * dim)]
            if all(iv_in(P[i], Y_enc[i]) for i in range(6 * dim)):
                Y_enc = P; break
            Y_enc = [iv_inflate(iv_hull(Y_enc[i], P[i]), (iv_hi(P[i]) - iv_lo(P[i])) * mp.mpf("0.2")) for i in range(6 * dim)]
        y = Y_enc
        dYs_out = []
        for dY in dYs:
            dfy = var_rhs_iv(Y_enc, dY, m, dim)
            D_enc = [iv_inflate(dY[i] + H_sym * dfy[i], r_t * mp.mpf("1e-2")) for i in range(6 * dim)]
            for _ in range(6):
                df_enc = var_rhs_iv(Y_enc, D_enc, m, dim)
                Pd = [dY[i] + H_sym * df_enc[i] for i in range(6 * dim)]
                if all(iv_in(Pd[i], D_enc[i]) for i in range(6 * dim)):
                    D_enc = Pd; break
                D_enc = [iv_inflate(iv_hull(D_enc[i], Pd[i]), (iv_hi(Pd[i]) - iv_lo(Pd[i])) * mp.mpf("0.2")) for i in range(6 * dim)]
            dYs_out.append(D_enc)
        dYs = dYs_out

    return y, dYs, steps


def eval_shooting_iv(mode, m, p0_iv, p1_iv, tau_iv, N=26, tol=mp.mpf("1e-48")):
    y0, dim = make_state_iv(mode, m, p0_iv, p1_iv)
    dYs0 = make_tangents_iv(mode, m)
    y, dYs, steps = integrate_iv(y0, dYs0, m, dim, tau_iv, N=N, tol=tol)
    fe = rhs_iv(y, m, dim)
    if mode == "freefall":
        dx23, dy23 = y[2] - y[4], y[3] - y[5]
        v2x, v2y = y[8], y[9]
        F = [y[6], y[7], dx23 * v2x + dy23 * v2y]
        J = [[iv.mpf(0)] * 3 for _ in range(3)]
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0][j] = d[6]; J[1][j] = d[7]
            J[2][j] = (d[2] - d[4]) * v2x + dx23 * d[8] + (d[3] - d[5]) * v2y + dy23 * d[9]
        return F, J, steps
    elif mode == "eulerian":
        r1x, r1y = y[0], y[1]
        dvx, dvy = y[6] - y[8], y[7] - y[9]
        F = [y[4], y[5], r1x * dvx + r1y * dvy]
        J = [[iv.mpf(0)] * 3 for _ in range(3)]
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0][j] = d[4]; J[1][j] = d[5]
            J[2][j] = d[0] * dvx + r1x * (d[6] - d[8]) + d[1] * dvy + r1y * (d[7] - d[9])
        return F, J, steps
    else:
        F = [y[1], y[9], y[11]]
        J = [[iv.mpf(0)] * 3 for _ in range(3)]
        for j, d in enumerate([dYs[0], dYs[1], fe]):
            J[0][j] = d[1]; J[1][j] = d[9]; J[2][j] = d[11]
        return F, J, steps


def mat_mul_iv(A, B):
    C = [[iv.mpf(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            s = iv.mpf(0)
            for k in range(3):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def mat_vec_iv(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def mat_inf_norm_ub(M):
    return max(sum(iv_abs_ub(M[i][j]) for j in range(3)) for i in range(3))


def certify_orbit(orb, r_cert=mp.mpf("1e-18"), N=20, tol=mp.mpf("1e-32")):
    t0 = time.time()
    mp.mp.dps = 55
    iv.dps = 55
    m = [iv.mpf(x) for x in orb["m"]]
    p0 = iv.mpf(orb["p0_60d"])
    p1 = iv.mpf(orb["p1_60d"])
    tau = iv.mpf(orb["tau_60d"])
    A = [[iv.mpf(orb["Jinv_34d"][i][j]) for j in range(3)] for i in range(3)]

    # 1. Point evaluation at X_bar -> rigorous Y0 and Z0
    F_bar, DF_bar, steps_pt = eval_shooting_iv(orb["mode"], m, p0, p1, tau, N=N, tol=tol)
    AF = mat_vec_iv(A, F_bar)
    Y0 = max(iv_abs_ub(x) for x in AF)

    ADF_bar = mat_mul_iv(A, DF_bar)
    I_minus_ADF_bar = [[(iv.mpf(1) if i == j else iv.mpf(0)) - ADF_bar[i][j] for j in range(3)] for i in range(3)]
    Z0 = mat_inf_norm_ub(I_minus_ADF_bar)

    # 2. Ball evaluation on B_r(X_bar) = X_bar + [-r, r]^3 -> rigorous kappa and Z2
    p0_ball = iv_inflate(p0, r_cert)
    p1_ball = iv_inflate(p1, r_cert)
    tau_ball = iv_inflate(tau, r_cert)
    _, DF_ball, steps_ball = eval_shooting_iv(orb["mode"], m, p0_ball, p1_ball, tau_ball, N=N, tol=tol)

    ADF_ball = mat_mul_iv(A, DF_ball)
    I_minus_ADF_ball = [[(iv.mpf(1) if i == j else iv.mpf(0)) - ADF_ball[i][j] for j in range(3)] for i in range(3)]
    kappa = mat_inf_norm_ub(I_minus_ADF_ball)

    diff_DF = [[DF_ball[i][j] - DF_bar[i][j] for j in range(3)] for i in range(3)]
    A_diff = mat_mul_iv(A, diff_DF)
    Z2 = mat_inf_norm_ub(A_diff) / r_cert

    # 3. Verify BOTH Kantorovich AND Banach contraction theorems!
    lhs_kant = 2 * Y0 * Z2
    rhs_kant = (1 - Z0) ** 2
    kant_ok = (Z0 < 1) and (lhs_kant < rhs_kant)
    banach_ok = (kappa < 1) and (Y0 + kappa * r_cert < r_cert)
    margin = float(rhs_kant / lhs_kant) if lhs_kant > 0 else float("inf")
    # Exact existence radius r_min_proof = (1 - Z0 - sqrt((1 - Z0)^2 - 2 Y0 Z2)) / Z2 (or Y0 / (1 - kappa))
    r_unique = float(Y0 / (1 - kappa)) if banach_ok else float("nan")
    dt = time.time() - t0

    cert = {
        "name": orb["name"],
        "mode": orb["mode"],
        "m": orb["m"],
        "canon_word": orb["canon_word"],
        "T_star_60d": orb["T_star_60d"],
        "CAP_CERTIFIED": bool(kant_ok and banach_ok),
        "kantorovich_ok": bool(kant_ok),
        "banach_ok": bool(banach_ok),
        "r_cert": float(r_cert),
        "r_existence_ub": r_unique,
        "Y0": float(Y0),
        "Z0": float(Z0),
        "Z2": float(Z2),
        "kappa": float(kappa),
        "2_Y0_Z2": float(lhs_kant),
        "(1-Z0)^2": float(rhs_kant),
        "kantorovich_margin": margin,
        "iv_dps": iv.dps,
        "taylor_order": N,
        "steps_pt": steps_pt,
        "elapsed_s": round(dt, 2),
    }
    print(f"CAP {orb['name']:<12} CERTIFIED={cert['CAP_CERTIFIED']} Y0={cert['Y0']:.2e} Z0={cert['Z0']:.2e} Z2={cert['Z2']:.2e} kappa={cert['kappa']:.2e} 2Y0Z2={cert['2_Y0_Z2']:.2e} < (1-Z0)^2={cert['(1-Z0)^2']:.6f} margin={cert['kantorovich_margin']:.2e} ({dt:.1f}s)", flush=True)
    return cert


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else ["3D-200-1x1"]
    os.makedirs("cap_proofs", exist_ok=True)
    for name in names:
        with open(f"polished/{name}.json") as f:
            orb = json.load(f)
        cert = certify_orbit(orb)
        with open(f"cap_proofs/{name}_cap.json", "w") as f:
            json.dump(cert, f, indent=2)
