// Zero-dependency ISO C++17 cross-check for PC-155 (Theorems 1-5).
// Compiled with: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHbarC_eVkm = 1.973269804e-10;
constexpr double kRhoToVCC = 7.63247e-14;

using C = std::complex<double>;
using Mat3 = std::array<std::array<C, 3>, 3>;

Mat3 matmul(const Mat3& A, const Mat3& B) {
    Mat3 R{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C s(0.0, 0.0);
            for (int k = 0; k < 3; ++k) s += A[i][k] * B[k][j];
            R[i][j] = s;
        }
    }
    return R;
}

Mat3 matsub_id(const Mat3& A, double lam) {
    Mat3 R = A;
    for (int i = 0; i < 3; ++i) R[i][i] -= lam;
    return R;
}

Mat3 build_pmns(double s12_2, double s23_2, double s13_2, double dcp_rad) {
    const double s12 = std::sqrt(s12_2), c12 = std::sqrt(1.0 - s12_2);
    const double s23 = std::sqrt(s23_2), c23 = std::sqrt(1.0 - s23_2);
    const double s13 = std::sqrt(s13_2), c13 = std::sqrt(1.0 - s13_2);
    const C ep(std::cos(dcp_rad), std::sin(dcp_rad));
    const C em(std::cos(dcp_rad), -std::sin(dcp_rad));
    Mat3 U{};
    U[0][0] = c12 * c13;
    U[0][1] = s12 * c13;
    U[0][2] = s13 * em;
    U[1][0] = -s12 * c23 - c12 * s23 * s13 * ep;
    U[1][1] = c12 * c23 - s12 * s23 * s13 * ep;
    U[1][2] = s23 * c13;
    U[2][0] = s12 * s23 - c12 * c23 * s13 * ep;
    U[2][1] = -c12 * s23 - s12 * c23 * s13 * ep;
    U[2][2] = c23 * c13;
    return U;
}

Mat3 build_H(double dm21, double dm31, double E_eV, double VCC, const Mat3& U) {
    const double inv2E = 1.0 / (2.0 * E_eV);
    const std::array<double, 3> d{0.0, dm21 * inv2E, dm31 * inv2E};
    Mat3 H{};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            C s(0.0, 0.0);
            for (int k = 0; k < 3; ++k) s += U[a][k] * d[k] * std::conj(U[b][k]);
            if (a == 0 && b == 0) s += VCC;
            H[a][b] = s;
        }
    }
    return H;
}

std::array<double, 3> cardano_eigs(const Mat3& H) {
    const double c2 = (H[0][0] + H[1][1] + H[2][2]).real();
    const double m01 = (H[0][0] * H[1][1] - H[0][1] * H[1][0]).real();
    const double m02 = (H[0][0] * H[2][2] - H[0][2] * H[2][0]).real();
    const double m12 = (H[1][1] * H[2][2] - H[1][2] * H[2][1]).real();
    const double c1 = m01 + m02 + m12;
    const double c0 = (H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1]) -
                       H[0][1] * (H[1][0] * H[2][2] - H[1][2] * H[2][0]) +
                       H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0]))
                          .real();
    const double p = c1 - c2 * c2 / 3.0;
    const double q = -2.0 * c2 * c2 * c2 / 27.0 + c1 * c2 / 3.0 - c0;
    const double r = std::sqrt(std::max(0.0, -p / 3.0));
    double arg = -q / (2.0 * r * r * r);
    arg = std::max(-1.0, std::min(1.0, arg));
    const double phi = std::acos(arg) / 3.0;
    std::array<double, 3> eigs{};
    for (int k = 0; k < 3; ++k) {
        eigs[static_cast<std::size_t>(k)] = 2.0 * r * std::cos(phi + 2.0 * kPi * k / 3.0) + c2 / 3.0;
    }
    std::sort(eigs.begin(), eigs.end());
    return eigs;
}

Mat3 prop_cardano(const Mat3& H, double L_km) {
    const auto eigs = cardano_eigs(H);
    Mat3 S{};
    for (int k = 0; k < 3; ++k) {
        const int o1 = (k + 1) % 3;
        const int o2 = (k + 2) % 3;
        const double den = (eigs[static_cast<std::size_t>(k)] - eigs[static_cast<std::size_t>(o1)]) *
                           (eigs[static_cast<std::size_t>(k)] - eigs[static_cast<std::size_t>(o2)]);
        const Mat3 Pk = matmul(matsub_id(H, eigs[static_cast<std::size_t>(o1)]),
                               matsub_id(H, eigs[static_cast<std::size_t>(o2)]));
        const double ph = -(eigs[static_cast<std::size_t>(k)] * L_km / kHbarC_eVkm);
        const C ep(std::cos(ph), std::sin(ph));
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) S[i][j] += (Pk[i][j] / den) * ep;
        }
    }
    return S;
}

double phi_sf(double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }
double phi_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }
double phi_pdf(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi); }

struct ExpRow {
    double no;
    double io;
    double sig;
};

}  // namespace

int main() {
    // Reference NuFIT 7.0 ATM-tables NO central values
    const double s12_2 = 0.3038;
    const double s23_2 = 0.480;
    const double s13_2 = 0.02237;
    const double dcp_deg = 211.0;
    const double dm21 = 7.449e-5;
    const double dm31 = 2.506e-3;
    const double dcp_rad = dcp_deg * kPi / 180.0;

    // --- T1: Exact Cardano matter eigenvalues & Petcov-Piai phase phi(4 MeV, 52.5 km) ---
    const double E_j = 4.0e6;
    const double L_j = 52.5;
    const double D21 = dm21 * L_j / (4.0 * E_j * kHbarC_eVkm);
    const double c12_2 = 1.0 - s12_2;
    const double Re_p = c12_2 * std::cos(2.0 * s12_2 * D21) + s12_2 * std::cos(2.0 * c12_2 * D21);
    const double Im_p = c12_2 * std::sin(2.0 * s12_2 * D21) - s12_2 * std::sin(2.0 * c12_2 * D21);
    const double phi_4MeV = std::atan2(Im_p, Re_p);

    const Mat3 U_nu = build_pmns(s12_2, s23_2, s13_2, dcp_rad);
    const double VCC_dune = kRhoToVCC * 2.84 * 0.494;
    const Mat3 H_dune = build_H(dm21, dm31, 2.5e9, VCC_dune, U_nu);
    const auto ev_dune = cardano_eigs(H_dune);
    const double m2_eff_2_dune_e3 = 2.0 * 2.5e9 * ev_dune[2] * 1e3;

    // Exact duality check at DUNE
    const Mat3 U_anu = build_pmns(s12_2, s23_2, s13_2, -dcp_rad);
    const Mat3 H_dual = build_H(-dm21, -dm31, 2.5e9, -VCC_dune, U_anu);
    const Mat3 S1 = prop_cardano(H_dune, 1285.0);
    const Mat3 S2 = prop_cardano(H_dual, 1285.0);
    const double dual_err = std::abs(std::norm(S1[0][1]) - std::norm(S2[0][1]));

    // --- T2: 7-experiment external WLS (exact Eq. 3 from Li & Liu Table I NO/IO cols) + Sherman-Morrison ---
    const std::vector<ExpRow> exps{
        {2.509, 2.482, 0.026}, {2.596, 2.486, 0.077}, {2.506, 2.404, 0.036}, {2.475, 2.375, 0.080},
        {2.474, 2.346, 0.047}, {2.180, 2.067, 0.295}, {2.475, 2.400, 0.085},
    };
    double A00 = 0.0, A01 = 0.0, A11 = 0.0, b0 = 0.0, b1 = 0.0;
    for (const auto& e : exps) {
        const double w = 1.0 / (e.sig * e.sig);
        const double eff = 0.5 * (e.no + e.io);
        const double cx = -0.5 * (e.no - e.io);
        A00 += w * cx * cx;
        A01 += w * cx;
        A11 += w;
        b0 += w * cx * eff;
        b1 += w * eff;
    }
    const double det = A00 * A11 - A01 * A01;
    const double x_hat = (A11 * b0 - A01 * b1) / det;
    const double sig_x = std::sqrt(A11 / det);
    const double dchi2_7 = 4.0 * x_hat / (sig_x * sig_x);
    // Sherman-Morrison NOvA flip bias
    const double eff_nova = 0.5 * (exps[2].no + exps[2].io);
    const double cx_nova = -0.5 * (exps[2].no - exps[2].io);
    const double w_nova = 1.0 / (exps[2].sig * exps[2].sig);
    const double S_nova = 4.0 * (cx_nova - A01 / A11) * w_nova * eff_nova;
    const double eps_nova_flip_pct = (-dchi2_7 / S_nova) * 100.0;

    // --- T3: Arcsine-Gaussian 256-node Gauss-Chebyshev quadrature ---
    const double s12 = std::sqrt(s12_2), c12 = std::sqrt(1.0 - s12_2);
    const double s13 = std::sqrt(s13_2), s23 = std::sqrt(s23_2), c23 = std::sqrt(1.0 - s23_2);
    const double A_del = std::sin(2.0 * std::asin(s12)) * s13 * (s23 / c23) * dm21;
    const double dmu_sbl = 2.0 * (c12 * c12 - s12 * s12) * dm21;
    const double Tobs = 4.86;
    const double sig_eff = dmu_sbl / std::sqrt(Tobs);
    const int n_cheb = 256;
    double p_io = 0.0, p_no = 0.0, l_no = 0.0, l_io = 0.0;
    for (int j = 1; j <= n_cheb; ++j) {
        const double u = std::cos((2.0 * j - 1.0) * kPi / (2.0 * n_cheb));
        const double t0 = std::pow((dmu_sbl + A_del * u) / sig_eff, 2);
        const double sd = 2.0 * std::sqrt(t0);
        p_io += phi_sf((Tobs + t0) / sd);
        p_no += phi_cdf((Tobs - t0) / sd);
        l_no += phi_pdf((Tobs - t0) / sd) / sd;
        l_io += phi_pdf((Tobs + t0) / sd) / sd;
    }
    p_io /= n_cheb;
    p_no /= n_cheb;
    l_no /= n_cheb;
    l_io /= n_cheb;
    const double ag_cls = p_io / (1.0 - p_no);
    const double ag_2lnbf = 2.0 * std::log(l_no / l_io);

    // --- T4: Exact finite-m3 IO global minimum of m_bb ---
    const double dm21_io = 7.437e-5;
    const double dm32_io = 2.505e-3;
    const double s12_2_io = 0.3034, s13_2_io = 0.02244;
    const double c12_2_io = 1.0 - s12_2_io, c13_2_io = 1.0 - s13_2_io;
    auto fp = [&](double m3) {
        const double m2 = std::sqrt(m3 * m3 + dm32_io);
        const double m1 = std::sqrt(m3 * m3 + dm32_io - dm21_io);
        return c13_2_io * m3 * (c12_2_io / m1 - s12_2_io / m2) - s13_2_io;
    };
    double lo = 0.0, hi = 0.02;
    for (int it = 0; it < 120; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (fp(mid) < 0.0) lo = mid;
        else hi = mid;
    }
    const double m3_star = 0.5 * (lo + hi);
    const double mbb_star_meV = 1000.0 * (c13_2_io * (c12_2_io * std::sqrt(m3_star * m3_star + dm32_io - dm21_io) -
                                                     s12_2_io * std::sqrt(m3_star * m3_star + dm32_io)) -
                                          s13_2_io * m3_star);
    const double sig_min_no_meV = 1000.0 * (std::sqrt(dm21) + std::sqrt(dm31));
    const double sig_min_io_meV = 1000.0 * (std::sqrt(dm32_io) + std::sqrt(dm32_io - dm21_io));

    // --- T5: Exact 2-layer PREM transfer matrix refined peak check (core-crossing + edge zoom + Nelder-Mead) ---
    const double R_e = 6371.0, R_c = 3480.0;
    const double cos_edge = -std::sqrt(1.0 - (R_c / R_e) * (R_c / R_e));
    auto prem_probs = [&](double ctz, double E_GeV, bool is_NO) {
        const double c = std::abs(ctz);
        const double L_tot = 2.0 * R_e * c;
        const double b_sq = R_e * R_e * (1.0 - c * c);
        const double Lc = (b_sq < R_c * R_c) ? 2.0 * std::sqrt(R_c * R_c - b_sq) : 0.0;
        const double Lm = 0.5 * (L_tot - Lc);
        const double d3 = is_NO ? dm31 : -dm31;
        const Mat3 Hm = build_H(dm21, d3, E_GeV * 1e9, kRhoToVCC * 4.5 * 0.494, U_nu);
        const Mat3 Sm = prop_cardano(Hm, Lm);
        Mat3 S{};
        if (Lc > 0.0) {
            const Mat3 Hc = build_H(dm21, d3, E_GeV * 1e9, kRhoToVCC * 11.5 * 0.466, U_nu);
            const Mat3 Sc = prop_cardano(Hc, Lc);
            S = matmul(matmul(Sm, Sc), Sm);
        } else {
            S = matmul(Sm, Sm);
        }
        return std::pair<double, double>{std::norm(S[0][1]), std::norm(S[1][1])};
    };
    auto refine_nm = [&](int ch, double c0, double e0, double dc, double de) {
        struct Pt { double c, e, f; };
        auto ev = [&](double c, double e) {
            if (c < -1.0 || c > cos_edge || e < 1.5 || e > 16.0) return -1e9;
            const auto pn = prem_probs(c, e, true);
            const auto pi = prem_probs(c, e, false);
            return (ch == 0) ? std::abs(pn.first - pi.first) : std::abs(pn.second - pi.second);
        };
        std::array<Pt, 3> s{{{c0, e0, ev(c0, e0)}, {c0 - dc, e0, ev(c0 - dc, e0)}, {c0, e0 + de, ev(c0, e0 + de)}}};
        for (int it = 0; it < 120; ++it) {
            std::sort(s.begin(), s.end(), [](const Pt& a, const Pt& b) { return a.f > b.f; });
            const double mc = 0.5 * (s[0].c + s[1].c), me = 0.5 * (s[0].e + s[1].e);
            const Pt xr{mc + (mc - s[2].c), me + (me - s[2].e), ev(mc + (mc - s[2].c), me + (me - s[2].e))};
            if (xr.f > s[0].f) {
                const Pt xe{mc + 2.0 * (xr.c - mc), me + 2.0 * (xr.e - me), ev(mc + 2.0 * (xr.c - mc), me + 2.0 * (xr.e - me))};
                s[2] = (xe.f > xr.f) ? xe : xr;
            } else if (xr.f > s[1].f) {
                s[2] = xr;
            } else {
                const Pt xc{mc + 0.5 * (s[2].c - mc), me + 0.5 * (s[2].e - me), ev(mc + 0.5 * (s[2].c - mc), me + 0.5 * (s[2].e - me))};
                if (xc.f > s[2].f) {
                    s[2] = xc;
                } else {
                    s[1] = {s[0].c + 0.5 * (s[1].c - s[0].c), s[0].e + 0.5 * (s[1].e - s[0].e), ev(s[0].c + 0.5 * (s[1].c - s[0].c), s[0].e + 0.5 * (s[1].e - s[0].e))};
                    s[2] = {s[0].c + 0.5 * (s[2].c - s[0].c), s[0].e + 0.5 * (s[2].e - s[0].e), ev(s[0].c + 0.5 * (s[2].c - s[0].c), s[0].e + 0.5 * (s[2].e - s[0].e))};
                }
            }
        }
        std::sort(s.begin(), s.end(), [](const Pt& a, const Pt& b) { return a.f > b.f; });
        return s[0];
    };
    double c_me = -0.84, e_me = 6.5, b_me = -1.0;
    double c_mm = -0.92, e_mm = 4.0, b_mm = -1.0;
    for (int i = 0; i <= 120; ++i) {
        const double ctz = -1.0 + (cos_edge + 1.0) * (static_cast<double>(i) / 120.0);
        for (int j = 0; j <= 120; ++j) {
            const double E = 1.5 + 14.5 * (static_cast<double>(j) / 120.0);
            const auto pn = prem_probs(ctz, E, true);
            const auto pi = prem_probs(ctz, E, false);
            const double dme = std::abs(pn.first - pi.first);
            const double dmm = std::abs(pn.second - pi.second);
            if (dme > b_me) { b_me = dme; c_me = ctz; e_me = E; }
            if (dmm > b_mm) { b_mm = dmm; c_mm = ctz; e_mm = E; }
        }
    }
    for (int i = 0; i <= 80; ++i) {
        const double ctz = -0.845 + (cos_edge + 0.845) * (static_cast<double>(i) / 80.0);
        for (int j = 0; j <= 80; ++j) {
            const double E = 5.0 + 3.0 * (static_cast<double>(j) / 80.0);
            const auto pn = prem_probs(ctz, E, true);
            const auto pi = prem_probs(ctz, E, false);
            const double dme = std::abs(pn.first - pi.first);
            if (dme > b_me) { b_me = dme; c_me = ctz; e_me = E; }
        }
    }
    const auto r_me = refine_nm(0, c_me, e_me, 2e-4, 0.03);
    const auto r_mm = refine_nm(1, c_mm, e_mm, 1e-3, 0.05);
    const double best_ctz = r_me.c, best_E = r_me.e;
    const double best_pno = prem_probs(best_ctz, best_E, true).first;
    const double best_pio = prem_probs(best_ctz, best_E, false).first;
    const double best_dme = std::abs(best_pno - best_pio);

    std::cout << std::setprecision(15);
    std::cout << "{\n";
    std::cout << "  \"T1_phi_4MeV_rad\": " << phi_4MeV << ",\n";
    std::cout << "  \"T1_m2_eff_2_DUNE_1e3\": " << m2_eff_2_dune_e3 << ",\n";
    std::cout << "  \"T1_duality_residual\": " << dual_err << ",\n";
    std::cout << "  \"T2_x_hat_7exp\": " << x_hat << ",\n";
    std::cout << "  \"T2_sig_x_7exp\": " << sig_x << ",\n";
    std::cout << "  \"T2_dchi2_7exp\": " << dchi2_7 << ",\n";
    std::cout << "  \"T2_nova_flip_bias_pct\": " << eps_nova_flip_pct << ",\n";
    std::cout << "  \"T3_arcsine_gauss_p_IO\": " << p_io << ",\n";
    std::cout << "  \"T3_arcsine_gauss_CLs\": " << ag_cls << ",\n";
    std::cout << "  \"T3_arcsine_gauss_2lnBF\": " << ag_2lnbf << ",\n";
    std::cout << "  \"T4_Sigma_min_NO_meV\": " << sig_min_no_meV << ",\n";
    std::cout << "  \"T4_Sigma_min_IO_meV\": " << sig_min_io_meV << ",\n";
    std::cout << "  \"T4_m3_star_meV\": " << (m3_star * 1000.0) << ",\n";
    std::cout << "  \"T4_mbb_IO_global_min_meV\": " << mbb_star_meV << ",\n";
    std::cout << "  \"T5_prem_peak_ctz\": " << best_ctz << ",\n";
    std::cout << "  \"T5_prem_peak_E_GeV\": " << best_E << ",\n";
    std::cout << "  \"T5_prem_peak_dP_mue\": " << best_dme << ",\n";
    std::cout << "  \"T5_prem_peak_P_NO\": " << best_pno << ",\n";
    std::cout << "  \"T5_prem_peak_P_IO\": " << best_pio << ",\n";
    std::cout << "  \"T5_prem_peak_mumu_ctz\": " << r_mm.c << ",\n";
    std::cout << "  \"T5_prem_peak_mumu_E_GeV\": " << r_mm.e << ",\n";
    std::cout << "  \"T5_prem_peak_mumu_dP\": " << r_mm.f << "\n";
    std::cout << "}\n";
    return 0;
}
