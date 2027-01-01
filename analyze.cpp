// analyze.cpp — Fast C++20 Order-20 Taylor Full Monodromy (12x12 / 18x18) + Montgomery Syzygy Extractor
// Compile: g++ -O3 -march=native -std=c++20 -fopenmp analyze.cpp -o analyze -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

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

template <int DIM, int K>
bool taylor_step(State<DIM>& st, std::array<State<DIM>, K>& dY,
                 const std::array<double, 3>& m, double& h_out, double h_max, double tol) {
    double R[ORDER + 1][3][DIM], D[ORDER][3][DIM], S[ORDER][3], U[ORDER][3], F[ORDER][3][DIM];
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < DIM; ++c) { R[0][i][c] = st.r(i, c); R[1][i][c] = st.v(i, c); }

    for (int p = 0; p < 3; ++p) {
        int a = PAIR_A[p], b = PAIR_B[p];
        double s0 = 0.0;
        for (int c = 0; c < DIM; ++c) { D[0][p][c] = R[0][a][c] - R[0][b][c]; s0 += D[0][p][c]*D[0][p][c]; }
        double dist = std::sqrt(s0);
        if (dist < 1e-6 || !std::isfinite(dist)) return false;
        S[0][p] = s0; U[0][p] = 1.0 / (s0 * dist);
        for (int c = 0; c < DIM; ++c) F[0][p][c] = U[0][p] * D[0][p][c];
    }
    auto set_acc = [&](int k) {
        double inv = 1.0 / double((k + 1) * (k + 2));
        for (int c = 0; c < DIM; ++c) {
            R[k+2][0][c] = (-m[1]*F[k][0][c] - m[2]*F[k][1][c]) * inv;
            R[k+2][1][c] = ( m[0]*F[k][0][c] - m[2]*F[k][2][c]) * inv;
            R[k+2][2][c] = ( m[0]*F[k][1][c] + m[1]*F[k][2][c]) * inv;
        }
    };
    set_acc(0);
    for (int k = 1; k <= ORDER - 2; ++k) {
        for (int p = 0; p < 3; ++p) {
            int a = PAIR_A[p], b = PAIR_B[p];
            for (int c = 0; c < DIM; ++c) D[k][p][c] = R[k][a][c] - R[k][b][c];
            double sk = 0.0;
            for (int j = 0; j <= k; ++j)
                for (int c = 0; c < DIM; ++c) sk += D[j][p][c] * D[k-j][p][c];
            S[k][p] = sk;
            double sum = 0.0;
            for (int i = 0; i < k; ++i) sum += double(3*k - i) * S[k-i][p] * U[i][p];
            U[k][p] = -0.5 * sum / (double(k) * S[0][p]);
            for (int c = 0; c < DIM; ++c) {
                double fc = 0.0;
                for (int j = 0; j <= k; ++j) fc += U[j][p] * D[k-j][p][c];
                F[k][p][c] = fc;
            }
        }
        set_acc(k);
    }

    double normN = 0.0, normNm1 = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < DIM; ++c) {
            normN = std::max(normN, std::abs(R[ORDER][i][c]));
            normNm1 = std::max(normNm1, std::abs(R[ORDER-1][i][c]));
        }
    double h1 = (normN > 1e-300) ? std::pow(tol / normN, 1.0 / double(ORDER)) : h_max;
    double h2 = (normNm1 > 1e-300) ? std::pow(tol / normNm1, 1.0 / double(ORDER-1)) : h_max;
    double h = std::min(h_max, 0.8 * std::min(h1, h2));
    h_out = h;

    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < DIM; ++c) {
            double pos = R[ORDER][i][c], vel = double(ORDER) * R[ORDER][i][c];
            for (int k = ORDER - 1; k >= 1; --k) { pos = pos*h + R[k][i][c]; vel = vel*h + double(k)*R[k][i][c]; }
            st.r(i, c) = pos*h + R[0][i][c];
            st.v(i, c) = vel;
        }

    double dR[ORDER + 1][3][DIM], dD[ORDER][3][DIM], dS[ORDER][3], dU[ORDER][3], dF[ORDER][3][DIM];
    for (int col = 0; col < K; ++col) {
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < DIM; ++c) { dR[0][i][c] = dY[col].r(i, c); dR[1][i][c] = dY[col].v(i, c); }
        for (int p = 0; p < 3; ++p) {
            int a = PAIR_A[p], b = PAIR_B[p];
            double ds0 = 0.0;
            for (int c = 0; c < DIM; ++c) { dD[0][p][c] = dR[0][a][c] - dR[0][b][c]; ds0 += 2.0*D[0][p][c]*dD[0][p][c]; }
            dS[0][p] = ds0;
            dU[0][p] = -1.5 * (U[0][p] / S[0][p]) * ds0;
            for (int c = 0; c < DIM; ++c) dF[0][p][c] = dU[0][p]*D[0][p][c] + U[0][p]*dD[0][p][c];
        }
        auto set_dacc = [&](int k) {
            double inv = 1.0 / double((k + 1) * (k + 2));
            for (int c = 0; c < DIM; ++c) {
                dR[k+2][0][c] = (-m[1]*dF[k][0][c] - m[2]*dF[k][1][c]) * inv;
                dR[k+2][1][c] = ( m[0]*dF[k][0][c] - m[2]*dF[k][2][c]) * inv;
                dR[k+2][2][c] = ( m[0]*dF[k][1][c] + m[1]*dF[k][2][c]) * inv;
            }
        };
        set_dacc(0);
        for (int k = 1; k <= ORDER - 2; ++k) {
            for (int p = 0; p < 3; ++p) {
                int a = PAIR_A[p], b = PAIR_B[p];
                for (int c = 0; c < DIM; ++c) dD[k][p][c] = dR[k][a][c] - dR[k][b][c];
                double dsk = 0.0;
                for (int j = 0; j <= k; ++j)
                    for (int c = 0; c < DIM; ++c) dsk += 2.0 * D[j][p][c] * dD[k-j][p][c];
                dS[k][p] = dsk;
                double sum = 0.0;
                for (int i = 0; i < k; ++i)
                    sum += double(3*k - i) * (dS[k-i][p]*U[i][p] + S[k-i][p]*dU[i][p]);
                dU[k][p] = (-double(k)*dS[0][p]*U[k][p] - 0.5*sum) / (double(k)*S[0][p]);
                for (int c = 0; c < DIM; ++c) {
                    double dfc = 0.0;
                    for (int j = 0; j <= k; ++j) dfc += dU[j][p]*D[k-j][p][c] + U[j][p]*dD[k-j][p][c];
                    dF[k][p][c] = dfc;
                }
            }
            set_dacc(k);
        }
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < DIM; ++c) {
                double pos = dR[ORDER][i][c], vel = double(ORDER) * dR[ORDER][i][c];
                for (int k = ORDER - 1; k >= 1; --k) { pos = pos*h + dR[k][i][c]; vel = vel*h + double(k)*dR[k][i][c]; }
                dY[col].r(i, c) = pos*h + dR[0][i][c];
                dY[col].v(i, c) = vel;
            }
    }
    return true;
}

double tri_area(const State<2>& s) {
    return (s.r(1,0) - s.r(0,0))*(s.r(2,1) - s.r(0,1)) - (s.r(1,1) - s.r(0,1))*(s.r(2,0) - s.r(0,0));
}

int middle_body(const State<2>& s) {
    double d01 = std::hypot(s.r(0,0)-s.r(1,0), s.r(0,1)-s.r(1,1));
    double d02 = std::hypot(s.r(0,0)-s.r(2,0), s.r(0,1)-s.r(2,1));
    double d12 = std::hypot(s.r(1,0)-s.r(2,0), s.r(1,1)-s.r(2,1));
    if (d01 >= d02 && d01 >= d12) return 3;
    if (d02 >= d01 && d02 >= d12) return 2;
    return 1;
}

int main(int argc, char** argv) {
    // Reads mode,m1,m2,m3,p0,p1,T from stdin (one line per orbit), outputs JSON lines with syzygies + full monodromy matrix
    std::string line;
    std::cout << std::setprecision(16);
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string mode;
        double m1, m2, m3, p0, p1, T;
        if (!(iss >> mode >> m1 >> m2 >> m3 >> p0 >> p1 >> T)) continue;
        std::array<double, 3> m = {m1, m2, m3};

        if (mode == "freefall" || mode == "eulerian") {
            State<2> s0;
            if (mode == "freefall") {
                double M = m1 + m2 + m3;
                double cx = (m1*(-0.5) + m2*(0.5) + m3*p0) / M;
                double cy = (m3*p1) / M;
                s0.r(0,0) = -0.5 - cx; s0.r(0,1) = -cy;
                s0.r(1,0) =  0.5 - cx; s0.r(1,1) = -cy;
                s0.r(2,0) = p0 - cx;   s0.r(2,1) = p1 - cy;
            } else {
                s0.r(0,0) = -1.0; s0.r(1,0) = 1.0; s0.r(2,0) = 0.0;
                s0.v(0,0) = p0; s0.v(0,1) = p1;
                s0.v(1,0) = p0; s0.v(1,1) = p1;
                s0.v(2,0) = -2.0*p0/m3; s0.v(2,1) = -2.0*p1/m3;
            }
            State<2> st = s0;
            std::array<State<2>, 12> dY;
            for (int c = 0; c < 12; ++c) dY[c].y[c] = 1.0;

            double t = 0.0, prev_a = tri_area(st);
            std::string raw_word, full_seq, half_seq;
            while (t < T - 1e-14) {
                State<2> prev_st = st;
                double h = 0.0;
                if (!taylor_step<2, 12>(st, dY, m, h, std::min(T - t, 0.03), 1e-16)) break;
                double cur_a = tri_area(st);
                if (prev_a != 0.0 && cur_a * prev_a < 0.0) {
                    double frac = std::abs(prev_a) / (std::abs(prev_a) + std::abs(cur_a));
                    State<2> mid;
                    for (int k = 0; k < 12; ++k) mid.y[k] = (1.0 - frac)*prev_st.y[k] + frac*st.y[k];
                    int mb = middle_body(mid);
                    int sgn = (cur_a > 0.0) ? 1 : -1;
                    double ts = t + frac * h;
                    full_seq.push_back(char('0' + mb));
                    if (ts <= 0.5 * T + 1e-5) half_seq.push_back(char('0' + mb));
                    if (mb == 1) raw_word.push_back(sgn > 0 ? 'a' : 'A');
                    else if (mb == 2) raw_word.push_back(sgn > 0 ? 'b' : 'B');
                }
                prev_a = cur_a;
                t += h;
            }
            double res_full = 0.0;
            for (int k = 0; k < 12; ++k) res_full = std::max(res_full, std::abs(st.y[k] - s0.y[k]));
            std::cout << "{\"dim\":2,\"res_full\":" << res_full
                      << ",\"raw_word\":\"" << raw_word << "\",\"full_seq\":\"" << full_seq
                      << "\",\"half_seq\":\"" << half_seq << "\",\"M\":[";
            for (int r = 0; r < 12; ++r) {
                if (r) std::cout << ",";
                std::cout << "[";
                for (int c = 0; c < 12; ++c) {
                    if (c) std::cout << ",";
                    std::cout << dY[c].y[r];
                }
                std::cout << "]";
            }
            std::cout << "]}\n";
        } else {
            State<3> s0;
            s0.r(0,0) =  1.0; s0.r(0,2) = p0;
            s0.r(1,0) = -1.0; s0.r(1,2) = p0;
            s0.r(2,2) = -2.0 * p0 / m3;
            s0.v(0,1) = p1; s0.v(1,1) = -p1;

            State<3> st = s0;
            std::array<State<3>, 18> dY;
            for (int c = 0; c < 18; ++c) dY[c].y[c] = 1.0;

            double t = 0.0, xy_ang = 0.0, prev_ang = std::atan2(st.r(0,1), st.r(0,0));
            int z_cross = 0;
            while (t < T - 1e-14) {
                double prev_z = st.r(0, 2);
                double h = 0.0;
                if (!taylor_step<3, 18>(st, dY, m, h, std::min(T - t, 0.04), 1e-16)) break;
                if (prev_z * st.r(0, 2) < 0.0) ++z_cross;
                double cur_ang = std::atan2(st.r(0,1), st.r(0,0));
                double da = cur_ang - prev_ang;
                if (da > M_PI) da -= 2.0 * M_PI;
                else if (da < -M_PI) da += 2.0 * M_PI;
                xy_ang += da;
                prev_ang = cur_ang;
                t += h;
            }
            double res_full = 0.0;
            for (int k = 0; k < 18; ++k) res_full = std::max(res_full, std::abs(st.y[k] - s0.y[k]));
            int n_xy = int(std::round(std::abs(xy_ang) / (2.0 * M_PI)));
            int n_z = z_cross / 2;
            std::cout << "{\"dim\":3,\"res_full\":" << res_full
                      << ",\"n_xy\":" << n_xy << ",\"n_z\":" << n_z
                      << ",\"z_cross\":" << z_cross << ",\"M\":[";
            for (int r = 0; r < 18; ++r) {
                if (r) std::cout << ",";
                std::cout << "[";
                for (int c = 0; c < 18; ++c) {
                    if (c) std::cout << ",";
                    std::cout << dY[c].y[r];
                }
                std::cout << "]";
            }
            std::cout << "]}\n";
        }
    }
    return 0;
}
