// hunter.cpp — Order-20 Adaptive Taylor Variational Shooting Hunter (Two-Stage OpenMP)
// Compile: g++ -O3 -march=native -std=c++20 -fopenmp hunter.cpp -o hunter -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

constexpr int ORDER = 20;
constexpr int PAIR_A[3] = {0, 0, 1};
constexpr int PAIR_B[3] = {1, 2, 2};

template <int DIM>
struct State {
    static constexpr int N = 6 * DIM;
    std::array<double, N> y{};
    double& r(int i, int c) { return y[i * DIM + c]; }
    double r(int i, int c) const { return y[i * DIM + c]; }
    double& v(int i, int c) { return y[3 * DIM + i * DIM + c]; }
    double v(int i, int c) const { return y[3 * DIM + i * DIM + c]; }
};

template <int DIM>
struct IntegratorResult {
    bool ok = true;
    double t = 0.0;
    double r_min = 1e9;
    int steps = 0;
    State<DIM> y;
};

template <int DIM>
double compute_energy(const State<DIM>& s, const std::array<double, 3>& m) {
    double K = 0.0;
    for (int i = 0; i < 3; ++i) {
        double v2 = 0.0;
        for (int c = 0; c < DIM; ++c) v2 += s.v(i, c) * s.v(i, c);
        K += 0.5 * m[i] * v2;
    }
    double U = 0.0;
    for (int p = 0; p < 3; ++p) {
        int a = PAIR_A[p], b = PAIR_B[p];
        double d2 = 0.0;
        for (int c = 0; c < DIM; ++c) {
            double dc = s.r(a, c) - s.r(b, c);
            d2 += dc * dc;
        }
        U -= m[a] * m[b] / std::sqrt(d2);
    }
    return K + U;
}

template <int DIM>
std::array<double, 3> compute_angmom(const State<DIM>& s, const std::array<double, 3>& m) {
    std::array<double, 3> L{0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) {
        if constexpr (DIM == 2) {
            L[2] += m[i] * (s.r(i, 0) * s.v(i, 1) - s.r(i, 1) * s.v(i, 0));
        } else {
            L[0] += m[i] * (s.r(i, 1) * s.v(i, 2) - s.r(i, 2) * s.v(i, 1));
            L[1] += m[i] * (s.r(i, 2) * s.v(i, 0) - s.r(i, 0) * s.v(i, 2));
            L[2] += m[i] * (s.r(i, 0) * s.v(i, 1) - s.r(i, 1) * s.v(i, 0));
        }
    }
    return L;
}

template <int DIM, int MAX_K>
bool taylor_step(State<DIM>& st,
                 std::array<State<DIM>, MAX_K>& dY,
                 int K,
                 const std::array<double, 3>& m,
                 double& h_out,
                 double h_max,
                 double tol,
                 double& r_min_step,
                 double r_abort = 1e-3) {
    double R[ORDER + 1][3][DIM];
    double D[ORDER][3][DIM];
    double S[ORDER][3];
    double U[ORDER][3];
    double F[ORDER][3][DIM];

    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < DIM; ++c) {
            R[0][i][c] = st.r(i, c);
            R[1][i][c] = st.v(i, c);
        }
    }

    r_min_step = 1e9;
    for (int p = 0; p < 3; ++p) {
        int a = PAIR_A[p], b = PAIR_B[p];
        double s0 = 0.0;
        for (int c = 0; c < DIM; ++c) {
            D[0][p][c] = R[0][a][c] - R[0][b][c];
            s0 += D[0][p][c] * D[0][p][c];
        }
        double dist = std::sqrt(s0);
        if (dist < r_min_step) r_min_step = dist;
        if (dist < r_abort || !std::isfinite(dist)) return false;
        S[0][p] = s0;
        U[0][p] = 1.0 / (s0 * dist);
        for (int c = 0; c < DIM; ++c) F[0][p][c] = U[0][p] * D[0][p][c];
    }

    auto set_accel = [&](int k) {
        double inv = 1.0 / double((k + 1) * (k + 2));
        for (int c = 0; c < DIM; ++c) {
            double a0 = -m[1] * F[k][0][c] - m[2] * F[k][1][c];
            double a1 =  m[0] * F[k][0][c] - m[2] * F[k][2][c];
            double a2 =  m[0] * F[k][1][c] + m[1] * F[k][2][c];
            R[k + 2][0][c] = a0 * inv;
            R[k + 2][1][c] = a1 * inv;
            R[k + 2][2][c] = a2 * inv;
        }
    };
    set_accel(0);

    for (int k = 1; k <= ORDER - 2; ++k) {
        for (int p = 0; p < 3; ++p) {
            int a = PAIR_A[p], b = PAIR_B[p];
            for (int c = 0; c < DIM; ++c) D[k][p][c] = R[k][a][c] - R[k][b][c];
            double sk = 0.0;
            for (int j = 0; j <= k; ++j) {
                double dot = 0.0;
                for (int c = 0; c < DIM; ++c) dot += D[j][p][c] * D[k - j][p][c];
                sk += dot;
            }
            S[k][p] = sk;

            double sum = 0.0;
            for (int i = 0; i < k; ++i) sum += double(3 * k - i) * S[k - i][p] * U[i][p];
            U[k][p] = -0.5 * sum / (double(k) * S[0][p]);

            for (int c = 0; c < DIM; ++c) {
                double fc = 0.0;
                for (int j = 0; j <= k; ++j) fc += U[j][p] * D[k - j][p][c];
                F[k][p][c] = fc;
            }
        }
        set_accel(k);
    }

    double normN = 0.0, normNm1 = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < DIM; ++c) {
            normN = std::max(normN, std::abs(R[ORDER][i][c]));
            normNm1 = std::max(normNm1, std::abs(R[ORDER - 1][i][c]));
        }
    }
    double h1 = (normN > 1e-300) ? std::pow(tol / normN, 1.0 / double(ORDER)) : h_max;
    double h2 = (normNm1 > 1e-300) ? std::pow(tol / normNm1, 1.0 / double(ORDER - 1)) : h_max;
    double h = 0.8 * std::min(h1, h2);
    if (h > h_max) h = h_max;
    if (h < 1e-7 || !std::isfinite(h)) return false;
    h_out = h;

    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < DIM; ++c) {
            double pos = R[ORDER][i][c];
            double vel = double(ORDER) * R[ORDER][i][c];
            for (int k = ORDER - 1; k >= 1; --k) {
                pos = pos * h + R[k][i][c];
                vel = vel * h + double(k) * R[k][i][c];
            }
            pos = pos * h + R[0][i][c];
            st.r(i, c) = pos;
            st.v(i, c) = vel;
        }
    }

    if (K > 0) {
        double dR[ORDER + 1][3][DIM];
        double dD[ORDER][3][DIM];
        double dS[ORDER][3];
        double dU[ORDER][3];
        double dF[ORDER][3][DIM];

        for (int col = 0; col < K; ++col) {
            for (int i = 0; i < 3; ++i) {
                for (int c = 0; c < DIM; ++c) {
                    dR[0][i][c] = dY[col].r(i, c);
                    dR[1][i][c] = dY[col].v(i, c);
                }
            }
            for (int p = 0; p < 3; ++p) {
                int a = PAIR_A[p], b = PAIR_B[p];
                double ds0 = 0.0;
                for (int c = 0; c < DIM; ++c) {
                    dD[0][p][c] = dR[0][a][c] - dR[0][b][c];
                    ds0 += 2.0 * D[0][p][c] * dD[0][p][c];
                }
                dS[0][p] = ds0;
                dU[0][p] = -1.5 * (U[0][p] / S[0][p]) * ds0;
                for (int c = 0; c < DIM; ++c) {
                    dF[0][p][c] = dU[0][p] * D[0][p][c] + U[0][p] * dD[0][p][c];
                }
            }
            auto set_daccel = [&](int k) {
                double inv = 1.0 / double((k + 1) * (k + 2));
                for (int c = 0; c < DIM; ++c) {
                    double a0 = -m[1] * dF[k][0][c] - m[2] * dF[k][1][c];
                    double a1 =  m[0] * dF[k][0][c] - m[2] * dF[k][2][c];
                    double a2 =  m[0] * dF[k][1][c] + m[1] * dF[k][2][c];
                    dR[k + 2][0][c] = a0 * inv;
                    dR[k + 2][1][c] = a1 * inv;
                    dR[k + 2][2][c] = a2 * inv;
                }
            };
            set_daccel(0);

            for (int k = 1; k <= ORDER - 2; ++k) {
                for (int p = 0; p < 3; ++p) {
                    int a = PAIR_A[p], b = PAIR_B[p];
                    for (int c = 0; c < DIM; ++c) dD[k][p][c] = dR[k][a][c] - dR[k][b][c];
                    double dsk = 0.0;
                    for (int j = 0; j <= k; ++j) {
                        double dot = 0.0;
                        for (int c = 0; c < DIM; ++c) dot += D[j][p][c] * dD[k - j][p][c];
                        dsk += 2.0 * dot;
                    }
                    dS[k][p] = dsk;

                    double sum = 0.0;
                    for (int i = 0; i < k; ++i)
                        sum += double(3 * k - i) * (dS[k - i][p] * U[i][p] + S[k - i][p] * dU[i][p]);
                    dU[k][p] = (-double(k) * dS[0][p] * U[k][p] - 0.5 * sum) / (double(k) * S[0][p]);

                    for (int c = 0; c < DIM; ++c) {
                        double dfc = 0.0;
                        for (int j = 0; j <= k; ++j)
                            dfc += dU[j][p] * D[k - j][p][c] + U[j][p] * dD[k - j][p][c];
                        dF[k][p][c] = dfc;
                    }
                }
                set_daccel(k);
            }

            for (int i = 0; i < 3; ++i) {
                for (int c = 0; c < DIM; ++c) {
                    double pos = dR[ORDER][i][c];
                    double vel = double(ORDER) * dR[ORDER][i][c];
                    for (int k = ORDER - 1; k >= 1; --k) {
                        pos = pos * h + dR[k][i][c];
                        vel = vel * h + double(k) * dR[k][i][c];
                    }
                    pos = pos * h + dR[0][i][c];
                    dY[col].r(i, c) = pos;
                    dY[col].v(i, c) = vel;
                }
            }
        }
    }
    return true;
}

template <int DIM>
State<DIM> rhs_vector(const State<DIM>& st, const std::array<double, 3>& m) {
    State<DIM> out;
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < DIM; ++c) out.r(i, c) = st.v(i, c);

    double f[3][DIM];
    for (int p = 0; p < 3; ++p) {
        int a = PAIR_A[p], b = PAIR_B[p];
        double d[DIM], s0 = 0.0;
        for (int c = 0; c < DIM; ++c) {
            d[c] = st.r(a, c) - st.r(b, c);
            s0 += d[c] * d[c];
        }
        double u = 1.0 / (s0 * std::sqrt(s0));
        for (int c = 0; c < DIM; ++c) f[p][c] = u * d[c];
    }
    for (int c = 0; c < DIM; ++c) {
        out.v(0, c) = -m[1] * f[0][c] - m[2] * f[1][c];
        out.v(1, c) =  m[0] * f[0][c] - m[2] * f[2][c];
        out.v(2, c) =  m[0] * f[1][c] + m[1] * f[2][c];
    }
    return out;
}

template <int DIM, int MAX_K>
IntegratorResult<DIM> integrate_to(State<DIM> st,
                                   std::array<State<DIM>, MAX_K>& dY,
                                   int K,
                                   const std::array<double, 3>& m,
                                   double T_target,
                                   double tol = 1e-16,
                                   int max_steps = 8000,
                                   double r_abort = 5e-4) {
    IntegratorResult<DIM> res;
    double t = 0.0;
    double r_min = 1e9;
    int steps = 0;
    while (t < T_target - 1e-15 && steps < max_steps) {
        double h_max = T_target - t;
        double h = 0.0, r_step = 1e9;
        if (!taylor_step<DIM, MAX_K>(st, dY, K, m, h, h_max, tol, r_step, r_abort)) {
            res.ok = false;
            return res;
        }
        t += h;
        if (r_step < r_min) r_min = r_step;
        ++steps;
    }
    if (std::abs(t - T_target) > 1e-11) {
        res.ok = false;
        return res;
    }
    res.ok = true;
    res.t = t;
    res.r_min = r_min;
    res.steps = steps;
    res.y = st;
    return res;
}

bool solve_linear(int n, std::array<std::array<double, 4>, 4> A,
                  std::array<double, 4> b, std::array<double, 4>& x) {
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double maxv = std::abs(A[i][i]);
        for (int r = i + 1; r < n; ++r) {
            if (std::abs(A[r][i]) > maxv) { maxv = std::abs(A[r][i]); piv = r; }
        }
        if (maxv < 1e-15 || !std::isfinite(maxv)) return false;
        if (piv != i) {
            std::swap(A[i], A[piv]);
            std::swap(b[i], b[piv]);
        }
        for (int r = i + 1; r < n; ++r) {
            double f = A[r][i] / A[i][i];
            for (int c = i; c < n; ++c) A[r][c] -= f * A[i][c];
            b[r] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int c = i + 1; c < n; ++c) sum -= A[i][c] * x[c];
        x[i] = sum / A[i][i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

bool solve_normal(int rows, int cols,
                  const std::vector<std::array<double, 3>>& J,
                  const std::vector<double>& r,
                  double lambda,
                  std::array<double, 3>& dx) {
    std::array<std::array<double, 4>, 4> A{};
    std::array<double, 4> b{};
    for (int c1 = 0; c1 < cols; ++c1) {
        for (int c2 = 0; c2 < cols; ++c2) {
            double sum = 0.0;
            for (int i = 0; i < rows; ++i) sum += J[i][c1] * J[i][c2];
            A[c1][c2] = sum + ((c1 == c2) ? lambda : 0.0);
        }
        double sum = 0.0;
        for (int i = 0; i < rows; ++i) sum -= J[i][c1] * r[i];
        b[c1] = sum;
    }
    std::array<double, 4> x{};
    if (!solve_linear(cols, A, b, x)) return false;
    for (int c = 0; c < cols; ++c) dx[c] = x[c];
    return true;
}

struct Candidate {
    double p0, p1, t_guess, score;
};

struct OrbitRecord {
    std::string mode;
    std::array<double, 3> m;
    double p0, p1, T;
    double res_half, res_full, E, T_star, r_min;
};

// ============================================================================
// MODE 1: Planar Free-Fall Brake Slice
// ============================================================================
State<2> make_freefall_state(double x3, double y3, const std::array<double, 3>& m) {
    State<2> s;
    double x1 = -0.5, y1 = 0.0, x2 = 0.5, y2 = 0.0;
    double M = m[0] + m[1] + m[2];
    double cx = (m[0]*x1 + m[1]*x2 + m[2]*x3) / M;
    double cy = (m[0]*y1 + m[1]*y2 + m[2]*y3) / M;
    s.r(0, 0) = x1 - cx; s.r(0, 1) = y1 - cy;
    s.r(1, 0) = x2 - cx; s.r(1, 1) = y2 - cy;
    s.r(2, 0) = x3 - cx; s.r(2, 1) = y3 - cy;
    return s;
}

bool refine_freefall(double& x3, double& y3, double& tau,
                     const std::array<double, 3>& m,
                     double& out_res_half, double& out_res_full, double& out_rmin) {
    double M = m[0] + m[1] + m[2];
    double lambda = 1e-6;
    for (int iter = 0; iter < 25; ++iter) {
        if (tau <= 0.3 || tau > 30.0 || !std::isfinite(x3) || !std::isfinite(y3)) return false;
        State<2> s0 = make_freefall_state(x3, y3, m);
        std::array<State<2>, 2> dY;
        for (int i = 0; i < 3; ++i) {
            dY[0].r(i, 0) = ((i == 2) ? 1.0 : 0.0) - m[2] / M;
            dY[1].r(i, 1) = ((i == 2) ? 1.0 : 0.0) - m[2] / M;
        }
        auto res = integrate_to<2, 2>(s0, dY, 2, m, tau, 1e-16, 8000);
        if (!res.ok) return false;
        out_rmin = res.r_min;

        State<2> f_end = rhs_vector<2>(res.y, m);
        std::vector<double> r(6);
        std::vector<std::array<double, 3>> J(6);
        double norm2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int c = 0; c < 2; ++c) {
                int idx = i * 2 + c;
                r[idx] = res.y.v(i, c);
                norm2 += r[idx] * r[idx];
                J[idx][0] = dY[0].v(i, c);
                J[idx][1] = dY[1].v(i, c);
                J[idx][2] = f_end.v(i, c);
            }
        }
        double norm = std::sqrt(norm2);
        out_res_half = norm;
        if (norm < 1e-13) {
            std::array<State<2>, 1> dummy;
            auto rf = integrate_to<2, 1>(s0, dummy, 0, m, 2.0 * tau, 1e-16, 16000);
            if (!rf.ok) return false;
            double fnorm = 0.0;
            for (int k = 0; k < 12; ++k) fnorm = std::max(fnorm, std::abs(rf.y.y[k] - s0.y[k]));
            out_res_full = fnorm;
            return (fnorm < 1e-11);
        }

        std::array<double, 3> dx{};
        if (!solve_normal(6, 3, J, r, lambda, dx)) return false;
        double step_norm = std::sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        if (step_norm > 0.12) {
            double sc = 0.12 / step_norm;
            dx[0] *= sc; dx[1] *= sc; dx[2] *= sc;
        }
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < 6; ++ls) {
            double nx3 = x3 + alpha * dx[0];
            double ny3 = y3 + alpha * dx[1];
            double ntau = tau + alpha * dx[2];
            if (ntau > 0.3) {
                State<2> ns0 = make_freefall_state(nx3, ny3, m);
                std::array<State<2>, 1> dummy;
                auto nres = integrate_to<2, 1>(ns0, dummy, 0, m, ntau, 1e-16, 8000);
                if (nres.ok) {
                    double n2 = 0.0;
                    for (int i = 0; i < 3; ++i)
                        for (int c = 0; c < 2; ++c) n2 += nres.y.v(i, c) * nres.y.v(i, c);
                    if (std::sqrt(n2) < norm) {
                        x3 = nx3; y3 = ny3; tau = ntau;
                        lambda = std::max(1e-14, lambda * 0.2);
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            lambda *= 10.0;
            if (lambda > 1e1) return false;
        }
    }
    return false;
}

// ============================================================================
// MODE 2: Planar Eulerian Collinear Slice for (1, 1, m3)
// ============================================================================
State<2> make_eulerian_state(double vx, double vy, double m3) {
    State<2> s;
    s.r(0, 0) = -1.0; s.r(0, 1) = 0.0;
    s.r(1, 0) =  1.0; s.r(1, 1) = 0.0;
    s.r(2, 0) =  0.0; s.r(2, 1) = 0.0;
    s.v(0, 0) = vx; s.v(0, 1) = vy;
    s.v(1, 0) = vx; s.v(1, 1) = vy;
    s.v(2, 0) = -2.0 * vx / m3;
    s.v(2, 1) = -2.0 * vy / m3;
    return s;
}

bool refine_eulerian(double& vx, double& vy, double& T, double m3,
                     double& out_res_full, double& out_rmin) {
    std::array<double, 3> m = {1.0, 1.0, m3};
    double lambda = 1e-6;
    for (int iter = 0; iter < 25; ++iter) {
        if (T <= 0.5 || T > 45.0 || !std::isfinite(vx) || !std::isfinite(vy)) return false;
        State<2> s0 = make_eulerian_state(vx, vy, m3);
        std::array<State<2>, 2> dY;
        dY[0].v(0, 0) = 1.0; dY[0].v(1, 0) = 1.0; dY[0].v(2, 0) = -2.0 / m3;
        dY[1].v(0, 1) = 1.0; dY[1].v(1, 1) = 1.0; dY[1].v(2, 1) = -2.0 / m3;

        auto res = integrate_to<2, 2>(s0, dY, 2, m, T, 1e-16, 12000);
        if (!res.ok) return false;
        out_rmin = res.r_min;

        State<2> f_end = rhs_vector<2>(res.y, m);
        std::vector<double> r(12);
        std::vector<std::array<double, 3>> J(12);
        double norm2 = 0.0, maxr = 0.0;
        State<2> d0_vx, d0_vy;
        d0_vx.v(0, 0) = 1.0; d0_vx.v(1, 0) = 1.0; d0_vx.v(2, 0) = -2.0 / m3;
        d0_vy.v(0, 1) = 1.0; d0_vy.v(1, 1) = 1.0; d0_vy.v(2, 1) = -2.0 / m3;
        for (int k = 0; k < 12; ++k) {
            r[k] = res.y.y[k] - s0.y[k];
            norm2 += r[k] * r[k];
            maxr = std::max(maxr, std::abs(r[k]));
            J[k][0] = dY[0].y[k] - d0_vx.y[k];
            J[k][1] = dY[1].y[k] - d0_vy.y[k];
            J[k][2] = f_end.y[k];
        }
        double norm = std::sqrt(norm2);
        out_res_full = maxr;
        if (maxr < 1e-13) return true;

        std::array<double, 3> dx{};
        if (!solve_normal(12, 3, J, r, lambda, dx)) return false;
        double step_norm = std::sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        if (step_norm > 0.1) {
            double sc = 0.1 / step_norm;
            dx[0] *= sc; dx[1] *= sc; dx[2] *= sc;
        }
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < 6; ++ls) {
            double nvx = vx + alpha * dx[0];
            double nvy = vy + alpha * dx[1];
            double nT  = T  + alpha * dx[2];
            if (nT > 0.5) {
                State<2> ns0 = make_eulerian_state(nvx, nvy, m3);
                std::array<State<2>, 1> dummy;
                auto nres = integrate_to<2, 1>(ns0, dummy, 0, m, nT, 1e-16, 12000);
                if (nres.ok) {
                    double n2 = 0.0;
                    for (int k = 0; k < 12; ++k) {
                        double dk = nres.y.y[k] - ns0.y[k];
                        n2 += dk * dk;
                    }
                    if (std::sqrt(n2) < norm) {
                        vx = nvx; vy = nvy; T = nT;
                        lambda = std::max(1e-14, lambda * 0.2);
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            lambda *= 10.0;
            if (lambda > 1e1) return false;
        }
    }
    return false;
}

// ============================================================================
// MODE 3: Genuine 3D Spatial Axial-Symmetric Slice for (1, 1, m3)
// ============================================================================
State<3> make_spatial3d_state(double z1, double vy, double m3) {
    State<3> s;
    s.r(0, 0) =  1.0; s.r(0, 1) = 0.0; s.r(0, 2) = z1;
    s.r(1, 0) = -1.0; s.r(1, 1) = 0.0; s.r(1, 2) = z1;
    s.r(2, 0) =  0.0; s.r(2, 1) = 0.0; s.r(2, 2) = -2.0 * z1 / m3;
    s.v(0, 0) = 0.0; s.v(0, 1) =  vy; s.v(0, 2) = 0.0;
    s.v(1, 0) = 0.0; s.v(1, 1) = -vy; s.v(1, 2) = 0.0;
    s.v(2, 0) = 0.0; s.v(2, 1) = 0.0; s.v(2, 2) = 0.0;
    return s;
}

bool refine_spatial3d(double& z1, double& vy, double& tau, double m3,
                      double& out_res_half, double& out_res_full, double& out_rmin) {
    std::array<double, 3> m = {1.0, 1.0, m3};
    double lambda = 1e-6;
    for (int iter = 0; iter < 25; ++iter) {
        if (tau <= 0.3 || tau > 25.0 || std::abs(z1) < 0.05 || std::abs(vy) < 0.05) return false;
        State<3> s0 = make_spatial3d_state(z1, vy, m3);
        std::array<State<3>, 2> dY;
        dY[0].r(0, 2) = 1.0; dY[0].r(1, 2) = 1.0; dY[0].r(2, 2) = -2.0 / m3;
        dY[1].v(0, 1) = 1.0; dY[1].v(1, 1) = -1.0;

        auto res = integrate_to<3, 2>(s0, dY, 2, m, tau, 1e-16, 8000);
        if (!res.ok) return false;
        out_rmin = res.r_min;

        State<3> f_end = rhs_vector<3>(res.y, m);
        std::vector<double> r = {res.y.r(0, 1), res.y.v(0, 0), res.y.v(0, 2)};
        std::vector<std::array<double, 3>> J(3);
        J[0] = {dY[0].r(0, 1), dY[1].r(0, 1), f_end.r(0, 1)};
        J[1] = {dY[0].v(0, 0), dY[1].v(0, 0), f_end.v(0, 0)};
        J[2] = {dY[0].v(0, 2), dY[1].v(0, 2), f_end.v(0, 2)};

        double norm = std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
        out_res_half = norm;
        if (norm < 1e-13) {
            std::array<State<3>, 1> dummy;
            auto rf = integrate_to<3, 1>(s0, dummy, 0, m, 2.0 * tau, 1e-16, 16000);
            if (!rf.ok) return false;
            double fnorm = 0.0;
            for (int k = 0; k < 18; ++k) fnorm = std::max(fnorm, std::abs(rf.y.y[k] - s0.y[k]));
            out_res_full = fnorm;
            return (fnorm < 1e-11 && std::abs(z1) > 0.05);
        }

        std::array<double, 3> dx{};
        if (!solve_normal(3, 3, J, r, lambda, dx)) return false;
        double step_norm = std::sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        if (step_norm > 0.12) {
            double sc = 0.12 / step_norm;
            dx[0] *= sc; dx[1] *= sc; dx[2] *= sc;
        }
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < 6; ++ls) {
            double nz1 = z1 + alpha * dx[0];
            double nvy = vy + alpha * dx[1];
            double ntau = tau + alpha * dx[2];
            if (ntau > 0.3 && std::abs(nz1) > 0.05) {
                State<3> ns0 = make_spatial3d_state(nz1, nvy, m3);
                std::array<State<3>, 1> dummy;
                auto nres = integrate_to<3, 1>(ns0, dummy, 0, m, ntau, 1e-16, 8000);
                if (nres.ok) {
                    double nr = std::hypot(nres.y.r(0, 1), std::hypot(nres.y.v(0, 0), nres.y.v(0, 2)));
                    if (nr < norm) {
                        z1 = nz1; vy = nvy; tau = ntau;
                        lambda = std::max(1e-14, lambda * 0.2);
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            lambda *= 10.0;
            if (lambda > 1e1) return false;
        }
    }
    return false;
}

void write_unique_csv(std::vector<OrbitRecord>& found, const std::string& out_csv, const char* tag) {
    std::sort(found.begin(), found.end(), [](const OrbitRecord& a, const OrbitRecord& b) {
        return a.T_star < b.T_star;
    });
    std::vector<OrbitRecord> uniq;
    for (const auto& r : found) {
        bool dup = false;
        for (const auto& u : uniq) {
            if (std::abs(r.T_star - u.T_star) < 1e-3 && std::abs(r.r_min - u.r_min) < 2e-3) {
                dup = true; break;
            }
        }
        if (!dup) uniq.push_back(r);
    }
    std::ofstream ofs(out_csv);
    ofs << "mode,m1,m2,m3,p0,p1,T,res_half,res_full,E,T_star,r_min\n";
    ofs << std::setprecision(17);
    for (const auto& u : uniq) {
        ofs << u.mode << "," << u.m[0] << "," << u.m[1] << "," << u.m[2] << ","
            << u.p0 << "," << u.p1 << "," << u.T << "," << u.res_half << ","
            << u.res_full << "," << u.E << "," << u.T_star << "," << u.r_min << "\n";
    }
    std::printf("%s raw=%zu unique=%zu -> %s\n", tag, found.size(), uniq.size(), out_csv.c_str());
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "freefall") {
        double m1 = std::stod(argv[2]), m2 = std::stod(argv[3]), m3 = std::stod(argv[4]);
        int nx = std::stoi(argv[5]), ny = std::stoi(argv[6]);
        double Tmax = std::stod(argv[7]);
        int max_cands = std::stoi(argv[8]);
        std::string out_csv = argv[9];
        std::array<double, 3> m = {m1, m2, m3};

        double xmin = (std::abs(m1 - m2) < 1e-9) ? 0.0 : -0.55;
        double xmax = 0.55, ymin = 0.08, ymax = 0.90;

        // Stage A: Fast coarse grid search
        std::vector<Candidate> cands;
        #pragma omp parallel for schedule(dynamic)
        for (int ix = 0; ix < nx; ++ix) {
            double x3_0 = xmin + (xmax - xmin) * double(ix) / double(std::max(1, nx - 1));
            std::vector<Candidate> lc;
            for (int iy = 0; iy < ny; ++iy) {
                double y3_0 = ymin + (ymax - ymin) * double(iy) / double(std::max(1, ny - 1));
                if (std::hypot(x3_0 + 0.5, y3_0) < 0.2 || std::hypot(x3_0 - 0.5, y3_0) < 0.2) continue;

                State<2> st = make_freefall_state(x3_0, y3_0, m);
                std::array<State<2>, 1> dummy;
                double t = 0.0, prev_v = 1e9, prev2_v = 1e9, prev_t = 0.0;
                int steps = 0;
                while (t < Tmax && steps < 2000) {
                    double h = 0.0, r_step = 1e9;
                    if (!taylor_step<2, 1>(st, dummy, 0, m, h, 0.12, 1e-10, r_step, 3e-3)) break;
                    t += h;
                    ++steps;
                    double vn = 0.0;
                    for (int i = 0; i < 3; ++i)
                        for (int c = 0; c < 2; ++c) vn += st.v(i, c) * st.v(i, c);
                    vn = std::sqrt(vn);
                    if (t > 0.6 && prev_v < prev2_v && prev_v < vn && prev_v < 0.25) {
                        lc.push_back({x3_0, y3_0, prev_t, prev_v});
                    }
                    prev2_v = prev_v; prev_v = vn; prev_t = t;
                }
            }
            #pragma omp critical
            { cands.insert(cands.end(), lc.begin(), lc.end()); }
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            return a.score < b.score;
        });
        if ((int)cands.size() > max_cands) cands.resize(max_cands);

        // Stage B: Parallel exact variational Newton-Raphson refinement
        std::vector<OrbitRecord> found;
        #pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            double cx = cands[idx].p0, cy = cands[idx].p1, ctau = cands[idx].t_guess;
            double rh = 1.0, rf = 1.0, rmin = 0.0;
            if (refine_freefall(cx, cy, ctau, m, rh, rf, rmin)) {
                State<2> sc = make_freefall_state(cx, cy, m);
                double E = compute_energy(sc, m);
                if (E < 0.0 && rmin > 2e-3) {
                    double T = 2.0 * ctau;
                    double Tstar = T * std::pow(-E, 1.5);
                    #pragma omp critical
                    found.push_back({"freefall", m, cx, cy, T, rh, rf, E, Tstar, rmin});
                }
            }
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "FREEFALL m=(%.2f,%.2f,%.2f) cands=%zu", m1, m2, m3, cands.size());
        write_unique_csv(found, out_csv, tag);
        return 0;
    }

    if (mode == "eulerian") {
        double m3 = std::stod(argv[2]);
        int nvx = std::stoi(argv[3]), nvy = std::stoi(argv[4]);
        double Tmax = std::stod(argv[5]);
        int max_cands = std::stoi(argv[6]);
        std::string out_csv = argv[7];
        std::array<double, 3> m = {1.0, 1.0, m3};

        double vxmin = 0.05, vxmax = 0.85, vymin = 0.05, vymax = 0.85;
        std::vector<Candidate> cands;
        #pragma omp parallel for schedule(dynamic)
        for (int ix = 0; ix < nvx; ++ix) {
            double vx0 = vxmin + (vxmax - vxmin) * double(ix) / double(std::max(1, nvx - 1));
            std::vector<Candidate> lc;
            for (int iy = 0; iy < nvy; ++iy) {
                double vy0 = vymin + (vymax - vymin) * double(iy) / double(std::max(1, nvy - 1));
                State<2> s0 = make_eulerian_state(vx0, vy0, m3);
                if (compute_energy(s0, m) >= -0.05) continue;

                State<2> st = s0;
                std::array<State<2>, 1> dummy;
                double t = 0.0, prev_d = 1e9, prev2_d = 1e9, prev_t = 0.0;
                int steps = 0;
                while (t < Tmax && steps < 2500) {
                    double h = 0.0, r_step = 1e9;
                    if (!taylor_step<2, 1>(st, dummy, 0, m, h, 0.12, 1e-10, r_step, 3e-3)) break;
                    t += h;
                    ++steps;
                    double d2 = 0.0;
                    for (int k = 0; k < 12; ++k) {
                        double dk = st.y[k] - s0.y[k];
                        d2 += dk * dk;
                    }
                    double dn = std::sqrt(d2);
                    if (t > 1.5 && prev_d < prev2_d && prev_d < dn && prev_d < 0.30) {
                        lc.push_back({vx0, vy0, prev_t, prev_d});
                    }
                    prev2_d = prev_d; prev_d = dn; prev_t = t;
                }
            }
            #pragma omp critical
            { cands.insert(cands.end(), lc.begin(), lc.end()); }
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            return a.score < b.score;
        });
        if ((int)cands.size() > max_cands) cands.resize(max_cands);

        std::vector<OrbitRecord> found;
        #pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            double cvx = cands[idx].p0, cvy = cands[idx].p1, cT = cands[idx].t_guess;
            double rf = 1.0, rmin = 0.0;
            if (refine_eulerian(cvx, cvy, cT, m3, rf, rmin)) {
                State<2> sc = make_eulerian_state(cvx, cvy, m3);
                double E = compute_energy(sc, m);
                if (E < 0.0 && rmin > 2e-3) {
                    double Tstar = cT * std::pow(-E, 1.5);
                    #pragma omp critical
                    found.push_back({"eulerian", m, cvx, cvy, cT, rf, rf, E, Tstar, rmin});
                }
            }
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "EULERIAN m=(1,1,%.2f) cands=%zu", m3, cands.size());
        write_unique_csv(found, out_csv, tag);
        return 0;
    }

    if (mode == "spatial3d") {
        double m3 = std::stod(argv[2]);
        int nz = std::stoi(argv[3]), nvy = std::stoi(argv[4]);
        double Tmax = std::stod(argv[5]);
        int max_cands = std::stoi(argv[6]);
        std::string out_csv = argv[7];
        std::array<double, 3> m = {1.0, 1.0, m3};

        double zmin = 0.15, zmax = 1.6, vymin = 0.20, vymax = 1.35;
        std::vector<Candidate> cands;
        #pragma omp parallel for schedule(dynamic)
        for (int iz = 0; iz < nz; ++iz) {
            double z0 = zmin + (zmax - zmin) * double(iz) / double(std::max(1, nz - 1));
            std::vector<Candidate> lc;
            for (int ivy = 0; ivy < nvy; ++ivy) {
                double vy0 = vymin + (vymax - vymin) * double(ivy) / double(std::max(1, nvy - 1));
                State<3> s0 = make_spatial3d_state(z0, vy0, m3);
                if (compute_energy(s0, m) >= -0.05) continue;

                State<3> st = s0;
                std::array<State<3>, 1> dummy;
                double t = 0.0, prev_d = 1e9, prev2_d = 1e9, prev_t = 0.0;
                int steps = 0;
                while (t < Tmax && steps < 2000) {
                    double h = 0.0, r_step = 1e9;
                    if (!taylor_step<3, 1>(st, dummy, 0, m, h, 0.12, 1e-10, r_step, 3e-3)) break;
                    t += h;
                    ++steps;
                    double dn = std::hypot(st.r(0, 1), std::hypot(st.v(0, 0), st.v(0, 2)));
                    if (t > 1.0 && prev_d < prev2_d && prev_d < dn && prev_d < 0.22) {
                        lc.push_back({z0, vy0, prev_t, prev_d});
                    }
                    prev2_d = prev_d; prev_d = dn; prev_t = t;
                }
            }
            #pragma omp critical
            { cands.insert(cands.end(), lc.begin(), lc.end()); }
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            return a.score < b.score;
        });
        if ((int)cands.size() > max_cands) cands.resize(max_cands);

        std::vector<OrbitRecord> found;
        #pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            double cz = cands[idx].p0, cvy = cands[idx].p1, ctau = cands[idx].t_guess;
            double rh = 1.0, rf = 1.0, rmin = 0.0;
            if (refine_spatial3d(cz, cvy, ctau, m3, rh, rf, rmin)) {
                State<3> sc = make_spatial3d_state(cz, cvy, m3);
                double E = compute_energy(sc, m);
                if (E < 0.0 && rmin > 2e-3 && std::abs(cz) > 0.08) {
                    double T = 2.0 * ctau;
                    double Tstar = T * std::pow(-E, 1.5);
                    #pragma omp critical
                    found.push_back({"spatial3d", m, cz, cvy, T, rh, rf, E, Tstar, rmin});
                }
            }
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "SPATIAL3D m=(1,1,%.2f) cands=%zu", m3, cands.size());
        write_unique_csv(found, out_csv, tag);
        return 0;
    }

    return 1;
}
