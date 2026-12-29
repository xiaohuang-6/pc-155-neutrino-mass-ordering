"""Theorem 1: Exact 3-flavor vacuum/matter eigenvalues, sum rules, and duality breaking."""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import DATA_DIR, arb_rad_str, arb_str, load_inputs, set_precision, write_json_deterministic

import flint
import mpmath
import sympy as sp

set_precision(80)


def sym_vacuum_and_sum_rules() -> dict:
    s12, c12, s13, c13, s23, c23, dcp = sp.symbols("s12 c12 s13 c13 s23 c23 dcp", real=True)
    D31, D21, sig = sp.symbols("D31 D21 sig", real=True)  # D_ij = dm^2_ij L / (4E), sig = +-1
    D32 = D31 - D21

    # Exact identity: c12^2 sin^2(D31) + s12^2 sin^2(D32)
    lhs = c12**2 * sp.sin(D31) ** 2 + s12**2 * sp.sin(D32) ** 2
    # Express around Dee = c12^2 D31 + s12^2 D32 = D31 - s12^2 D21
    Dee = c12**2 * D31 + s12**2 * D32
    # Algebraic phasor: c12^2 exp(2i s12^2 D21) + s12^2 exp(-2i c12^2 D21)
    Re_p = c12**2 * sp.cos(2 * s12**2 * D21) + s12**2 * sp.cos(2 * c12**2 * D21)
    Im_p = c12**2 * sp.sin(2 * s12**2 * D21) - s12**2 * sp.sin(2 * c12**2 * D21)
    mod2_expr = sp.simplify((Re_p**2 + Im_p**2).subs(c12**2, 1 - s12**2))
    mod2_target = sp.simplify((1 - 4 * s12**2 * (1 - s12**2) * sp.sin(D21) ** 2))
    mod2_diff = sp.simplify(mod2_expr - mod2_target)
    assert mod2_diff == 0, f"mod2_diff={mod2_diff}"

    # Verify exact equality: 2*(c12^2 sin^2(D31) + s12^2 sin^2(D32)) = 1 - Re_p cos(2 Dee) + Im_p sin(2 Dee)
    rhs = sp.Rational(1, 2) * (1 - Re_p * sp.cos(2 * Dee) + Im_p * sp.sin(2 * Dee))
    vac_diff = sp.simplify(sp.expand((lhs - rhs).subs(c12**2, 1 - s12**2).rewrite(sp.exp)))
    assert vac_diff == 0, f"vac_diff={vac_diff}"

    # Exact Taylor series of phi = atan2(Im_p, Re_p) in D21
    Im_s = sp.series(Im_p.subs(c12**2, 1 - s12**2), D21, 0, 7).removeO()
    Re_s = sp.series(Re_p.subs(c12**2, 1 - s12**2), D21, 0, 7).removeO()
    tan_phi = sp.series(Im_s / Re_s, D21, 0, 7).removeO()
    phi_ser = sp.series(sp.atan(tan_phi), D21, 0, 7).removeO()
    phi_coeffs = {}
    for k in range(1, 7):
        c_k = sp.factor(sp.expand(phi_ser).coeff(D21, k))
        phi_coeffs[f"D21^{k}"] = str(c_k)
    assert sp.simplify(sp.expand(phi_ser).coeff(D21, 1)) == 0
    assert sp.simplify(sp.expand(phi_ser).coeff(D21, 2)) == 0
    expected_c3 = sp.Rational(4, 3) * s12**2 * (1 - s12**2) * (1 - 2 * s12**2)
    assert sp.simplify(sp.expand(phi_ser).coeff(D21, 3) - expected_c3) == 0

    # Exact effective atmospheric splitting coefficients for nu_e and nu_mu disappearance
    # Using standard PDG parameterization:
    U_e1, U_e2, U_e3 = c12 * c13, s12 * c13, s13 * sp.exp(-sp.I * dcp)
    U_mu1 = -s12 * c23 - c12 * s23 * s13 * sp.exp(sp.I * dcp)
    U_mu2 = c12 * c23 - s12 * s23 * s13 * sp.exp(sp.I * dcp)
    U_mu3 = s23 * c13

    abs_e1_2 = sp.simplify(U_e1**2)
    abs_e2_2 = sp.simplify(U_e2**2)
    abs_e3_2 = sp.simplify(s13**2)
    a_ee = sp.simplify((abs_e1_2 / (abs_e1_2 + abs_e2_2)).subs(c12**2, 1 - s12**2))
    assert sp.simplify((a_ee - c12**2).subs(c12**2, 1 - s12**2)) == 0

    abs_mu1_2 = sp.expand(sp.simplify(U_mu1 * sp.conjugate(U_mu1)))
    abs_mu2_2 = sp.expand(sp.simplify(U_mu2 * sp.conjugate(U_mu2)))
    abs_mu3_2 = sp.simplify(U_mu3**2)
    # Check unitarity of row 2
    row2_err = sp.simplify((abs_mu1_2 + abs_mu2_2 + abs_mu3_2).subs({c12**2: 1 - s12**2, c13**2: 1 - s13**2, c23**2: 1 - s23**2}))
    assert sp.simplify(row2_err - 1) == 0

    # Exact a_mumu = |U_mu1|^2 / (|U_mu1|^2 + |U_mu2|^2)
    a_mumu_num = abs_mu1_2
    a_mumu_den = sp.simplify((1 - abs_mu3_2))
    # Expand a_mumu in s13 to order s13^2
    a_mumu_expr = (a_mumu_num / a_mumu_den).subs({c13**2: 1 - s13**2})
    a_mumu_ser = sp.series(a_mumu_expr, s13, 0, 3).removeO()
    c0 = sp.simplify(a_mumu_ser.coeff(s13, 0).subs(c23**2, 1 - s23**2))
    c1 = sp.simplify(a_mumu_ser.coeff(s13, 1).subs(c23**2, 1 - s23**2))
    c2 = sp.simplify(a_mumu_ser.coeff(s13, 2).subs(c23**2, 1 - s23**2))
    assert sp.simplify(c0 - s12**2) == 0
    assert sp.simplify((c1 - 2 * s12 * c12 * (s23 / c23) * sp.cos(dcp)).subs(s23**2, 1 - c23**2)) == 0
    # Exact c2 from direct algebra: |U_mu1|^2 = s12^2 c23^2 + 2 s12 c12 s23 c23 s13 cos d + c12^2 s23^2 s13^2,
    # 1 - |U_mu3|^2 = c23^2 + s23^2 s13^2 => c2 = (c12^2 - s12^2) * tan^2(theta_23)
    c2_check = sp.simplify((c12**2 - s12**2) * s23**2 / c23**2)
    assert sp.simplify((c2 - c2_check).subs({c12**2: 1 - s12**2, s23**2: 1 - c23**2})) == 0, f"c2={c2}, check={c2_check}"

    # Verify sum rule identity: dm2_ee - dm2_mumu (NO vs IO)
    # dm2_ee = a_ee dm2_31 + (1-a_ee) dm2_32 = dm2_31 - (1-a_ee) dm2_21
    # dm2_mumu = a_mumu dm2_31 + (1-a_mumu) dm2_32 = dm2_31 - (1-a_mumu) dm2_21
    # For |dm2_31^NO| - |dm2_31^IO| at fixed |dm2_mumu|:
    # a_mumu_NO * dm2_31^NO - (1-a_mumu_NO)*dm2_21 = a_mumu_IO * dm2_31^IO + (1-a_mumu_IO)*dm2_21
    return {
        "vacuum_phasor_mod2_diff": str(mod2_diff),
        "vacuum_pee_identity_diff": str(vac_diff),
        "phi_taylor_coeffs": phi_coeffs,
        "a_ee_exact": "c12^2",
        "a_mumu_s13_0": str(c0),
        "a_mumu_s13_1": str(c1),
        "a_mumu_s13_2": str(c2),
        "a_mumu_s13_2_note": "(c12^2 - s12^2) * tan^2(theta_23) * s13^2 (delta_CP-independent at O(s13^2)!)",
    }


def pmns_arb(th12: flint.arb, th23: flint.arb, th13: flint.arb, dcp: flint.arb) -> list:
    c12, s12 = th12.cos(), th12.sin()
    c23, s23 = th23.cos(), th23.sin()
    c13, s13 = th13.cos(), th13.sin()
    ep = flint.acb(dcp.cos(), dcp.sin())
    em = flint.acb(dcp.cos(), -dcp.sin())
    z = flint.acb(0)
    o = flint.acb(1)
    # U = R23 * R13(dcp) * R12
    U = [
        [flint.acb(c12 * c13), flint.acb(s12 * c13), s13 * em],
        [-s12 * c23 - c12 * s23 * s13 * ep, c12 * c23 - s12 * s23 * s13 * ep, flint.acb(s23 * c13)],
        [s12 * s23 - c12 * c23 * s13 * ep, -c12 * s23 - s12 * c23 * s13 * ep, flint.acb(c23 * c13)],
    ]
    _ = (z, o)
    return U


def build_hamiltonian_arb(dm2_21: flint.arb, dm2_31: flint.arb, E_eV: flint.arb, VCC_eV: flint.arb, U: list) -> list:
    """Build 3x3 Hermitian flavor-basis Hamiltonian in eV."""
    fac = flint.arb(1) / (flint.arb(2) * E_eV)
    d = [flint.arb(0), dm2_21 * fac, dm2_31 * fac]
    H = [[flint.acb(0) for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            s = flint.acb(0)
            for k in range(3):
                s += U[a][k] * flint.acb(d[k]) * U[b][k].conjugate()
            if a == 0 and b == 0:
                s += flint.acb(VCC_eV)
            H[a][b] = s
    return H


def cardano_eigenvalues_arb(H: list) -> tuple:
    """Exact Cardano trigonometric eigenvalues for a 3x3 Hermitian matrix in Arb."""
    # Characteristic polynomial: lambda^3 - c2 lambda^2 + c1 lambda - c0 = 0
    c2 = (H[0][0] + H[1][1] + H[2][2]).real
    # sum of 2x2 principal minors
    m01 = (H[0][0] * H[1][1] - H[0][1] * H[1][0]).real
    m02 = (H[0][0] * H[2][2] - H[0][2] * H[2][0]).real
    m12 = (H[1][1] * H[2][2] - H[1][2] * H[2][1]).real
    c1 = m01 + m02 + m12
    c0 = (
        H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1])
        - H[0][1] * (H[1][0] * H[2][2] - H[1][2] * H[2][0])
        + H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0])
    ).real

    # Shift lambda = t + c2/3 => t^3 + p t + q = 0
    third = flint.arb(1) / flint.arb(3)
    p = c1 - c2 * c2 * third
    q = -flint.arb(2) * c2**3 / flint.arb(27) + c1 * c2 * third - c0
    disc_cubic = -flint.arb(4) * p**3 - flint.arb(27) * q**2
    assert disc_cubic > 0, "Hermitian 3x3 matrix must have non-negative cubic discriminant"

    r = (-p * third).sqrt()
    arg = (-q / (flint.arb(2) * r**3))
    # Clamp tiny rounding outside [-1, 1] safely via intersection if needed
    if float(arg) > 1.0 and float(arg - 1) < 1e-60:
        arg = flint.arb(1)
    elif float(arg) < -1.0 and float(arg + 1) < 1e-60:
        arg = flint.arb(-1)
    phi = arg.acos() * third
    twopi3 = flint.arb(2) * flint.arb.pi() * third
    eigs = [
        flint.arb(2) * r * (phi + twopi3 * k).cos() + c2 * third
        for k in range(3)
    ]
    eigs.sort(key=lambda x: float(x))
    # Vieta invariant residuals
    scale = max(abs(float(eigs[0])), abs(float(eigs[2])), 1e-30)
    err_tr = abs((eigs[0] + eigs[1] + eigs[2]) - c2) / flint.arb(scale)
    err_c1 = abs((eigs[0] * eigs[1] + eigs[0] * eigs[2] + eigs[1] * eigs[2]) - c1) / flint.arb(scale**2)
    err_det = abs((eigs[0] * eigs[1] * eigs[2]) - c0) / flint.arb(scale**3)
    return eigs, max(float(err_tr), float(err_c1), float(err_det))


def evolve_prob_arb(H: list, L_km: flint.arb, hbar_c_eV_km: flint.arb, alpha: int, beta: int) -> flint.arb:
    """Exact spectral evolution amplitude via Lagrange-Sylvester projectors."""
    eigs, _ = cardano_eigenvalues_arb(H)
    I3 = [[flint.acb(1 if i == j else 0) for j in range(3)] for i in range(3)]

    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    def matsub(A, lam):
        return [[A[i][j] - (flint.acb(lam) if i == j else flint.acb(0)) for j in range(3)] for i in range(3)]

    amp = flint.acb(0)
    for k in range(3):
        others = [j for j in range(3) if j != k]
        den = (eigs[k] - eigs[others[0]]) * (eigs[k] - eigs[others[1]])
        Pk = matmul(matsub(H, eigs[others[0]]), matsub(H, eigs[others[1]]))
        phase = -(eigs[k] * L_km / hbar_c_eV_km)
        ep = flint.acb(phase.cos(), phase.sin())
        amp += (Pk[beta][alpha] / flint.acb(den)) * ep
    _ = I3
    return (amp * amp.conjugate()).real


def extract_mumu_eff_dm2(s12_2, s23_2, s13_2, dcp_deg, dm2_21, dm2_31_abs, rho_gcm3, Ye, L_km, E_guess_GeV, inp, is_NO: bool, is_anti: bool) -> float:
    """Numerically find the exact 1st nu_mu survival minimum in matter and map to vacuum |dm2_mumu|."""
    th12 = flint.arb(s12_2).sqrt().asin()
    th23 = flint.arb(s23_2).sqrt().asin()
    th13 = flint.arb(s13_2).sqrt().asin()
    dcp = flint.arb(dcp_deg) * flint.arb.pi() / flint.arb(180)
    if is_anti:
        dcp = -dcp
    U = pmns_arb(th12, th23, th13, dcp)
    # Convention: caller passes |dm2_31| directly
    dm2_31 = flint.arb(dm2_31_abs) if is_NO else flint.arb(-dm2_31_abs)
    VCC = flint.arb(inp["constants"]["rho_to_VCC_eV_per_gcm3"]) * flint.arb(rho_gcm3) * flint.arb(Ye)
    if is_anti:
        VCC = -VCC
    hc = flint.arb(inp["constants"]["hbar_c_eV_km"])
    L = flint.arb(L_km)

    def p_mumu(E_GeV: float) -> float:
        H = build_hamiltonian_arb(flint.arb(dm2_21), dm2_31, flint.arb(E_GeV) * flint.arb("1e9"), VCC, U)
        return float(evolve_prob_arb(H, L, hc, 1, 1))

    # Golden-section search in [0.75 * E_guess, 1.30 * E_guess]
    a, b = 0.78 * E_guess_GeV, 1.25 * E_guess_GeV
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = p_mumu(c), p_mumu(d)
    for _ in range(55):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = p_mumu(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = p_mumu(d)
    E_min_GeV = 0.5 * (a + b)
    # 1st minimum condition: |dm2_eff| * L / (4 E_min) = pi/2  =>  |dm2_eff| = 2*pi*E_min*hc / L
    dm2_eff = 2.0 * math.pi * (E_min_GeV * 1e9) * float(hc) / L_km
    return dm2_eff


def main() -> None:
    inp = load_inputs()
    sym = sym_vacuum_and_sum_rules()

    nf = inp["global_fits_dec2026"]["nufit7_atm_tbl"]["NO"]
    s12_2 = nf["sin2_th12"][0]
    s23_2 = nf["sin2_th23"][0]
    s13_2 = nf["sin2_th13"][0]
    dcp_deg = nf["delta_cp_deg"][0]
    dm2_21 = nf["dm2_21_e5"][0] * 1e-5
    dm2_31 = nf["dm2_3l_e3"][0] * 1e-3

    # Exact Cardano eigenvalue + Vieta + duality checks in 80-dps Arb
    th12 = flint.arb(s12_2).sqrt().asin()
    th23 = flint.arb(s23_2).sqrt().asin()
    th13 = flint.arb(s13_2).sqrt().asin()
    dcp = flint.arb(dcp_deg) * flint.arb.pi() / flint.arb(180)
    hc = flint.arb(inp["constants"]["hbar_c_eV_km"])
    v_fac = flint.arb(inp["constants"]["rho_to_VCC_eV_per_gcm3"])

    benchmarks = [
        ("T2K_295km", 295.0, 0.6, 2.6, 0.494),
        ("NOvA_810km", 810.0, 2.0, 2.84, 0.494),
        ("DUNE_1285km", 1285.0, 2.5, 2.84, 0.494),
        ("Mantle_6.5GeV", 10000.0, 6.5, 4.5, 0.494),
        ("Core_3.0GeV", 12742.0, 3.0, 11.5, 0.466),
    ]
    eig_rows = []
    max_vieta_err = 0.0
    max_duality_err = 0.0
    max_breaking_mumu = 0.0
    max_breaking_mue = 0.0
    for name, L_km, E_GeV, rho, Ye in benchmarks:
        E_eV = flint.arb(E_GeV) * flint.arb("1e9")
        VCC = v_fac * flint.arb(rho) * flint.arb(Ye)
        U_nu = pmns_arb(th12, th23, th13, dcp)
        U_anu = pmns_arb(th12, th23, th13, -dcp)

        H_NO_nu = build_hamiltonian_arb(flint.arb(dm2_21), flint.arb(dm2_31), E_eV, VCC, U_nu)
        H_IO_nu = build_hamiltonian_arb(flint.arb(dm2_21), flint.arb(-dm2_31), E_eV, VCC, U_nu)
        H_IO_anu_exact_dual = build_hamiltonian_arb(flint.arb(-dm2_21), flint.arb(-dm2_31), E_eV, -VCC, U_anu)
        H_IO_anu_phys = build_hamiltonian_arb(flint.arb(dm2_21), flint.arb(-dm2_31), E_eV, -VCC, U_anu)

        ev_no, ve1 = cardano_eigenvalues_arb(H_NO_nu)
        ev_io, ve2 = cardano_eigenvalues_arb(H_IO_nu)
        _, ve3 = cardano_eigenvalues_arb(H_IO_anu_exact_dual)
        max_vieta_err = max(max_vieta_err, ve1, ve2, ve3)

        L = flint.arb(L_km)
        p_mumu_no = evolve_prob_arb(H_NO_nu, L, hc, 1, 1)
        p_mumu_dual = evolve_prob_arb(H_IO_anu_exact_dual, L, hc, 1, 1)
        p_mumu_phys = evolve_prob_arb(H_IO_anu_phys, L, hc, 1, 1)
        p_mue_no = evolve_prob_arb(H_NO_nu, L, hc, 1, 0)
        p_mue_dual = evolve_prob_arb(H_IO_anu_exact_dual, L, hc, 1, 0)
        p_mue_phys = evolve_prob_arb(H_IO_anu_phys, L, hc, 1, 0)

        d_err = max(float(abs(p_mumu_no - p_mumu_dual)), float(abs(p_mue_no - p_mue_dual)))
        brk_mumu = float(abs(p_mumu_no - p_mumu_phys))
        brk_mue = float(abs(p_mue_no - p_mue_phys))
        max_duality_err = max(max_duality_err, d_err)
        max_breaking_mumu = max(max_breaking_mumu, brk_mumu)
        max_breaking_mue = max(max_breaking_mue, brk_mue)

        # Effective squared masses in 10^-3 eV^2: 2*E*lambda
        m2_eff_no = [arb_str(flint.arb(2) * E_eV * x * flint.arb("1e3"), 14) for x in ev_no]
        m2_eff_io = [arb_str(flint.arb(2) * E_eV * x * flint.arb("1e3"), 14) for x in ev_io]
        eig_rows.append({
            "name": name,
            "L_km": L_km,
            "E_GeV": E_GeV,
            "rho_gcm3": rho,
            "VCC_eV": arb_str(VCC, 14),
            "m2_eff_NO_1e-3_eV2": m2_eff_no,
            "m2_eff_IO_1e-3_eV2": m2_eff_io,
            "P_mumu_NO_nu": arb_str(p_mumu_no, 16),
            "P_mue_NO_nu": arb_str(p_mue_no, 16),
            "exact_duality_residual": f"{d_err:.3e}",
            "dm21_duality_breaking_mumu": f"{brk_mumu:.6e}",
            "dm21_duality_breaking_mue": f"{brk_mue:.6e}",
        })

    assert max_vieta_err < 1e-70, f"Vieta residual too large: {max_vieta_err}"
    assert max_duality_err < 1e-70, f"Exact duality residual too large: {max_duality_err}"

    # Exact MSW resonance energies in 80-dps Arb
    c12_2 = flint.arb(1) - flint.arb(s12_2)
    c13_2 = flint.arb(1) - flint.arb(s13_2)
    cos2t12 = c12_2 - flint.arb(s12_2)
    cos2t13 = c13_2 - flint.arb(s13_2)
    dm2_ee = flint.arb(dm2_31) - flint.arb(s12_2) * flint.arb(dm2_21)
    msw_rows = []
    for layer, rho, Ye in [("Crust_2.84", 2.84, 0.494), ("Mantle_4.5", 4.5, 0.494), ("Core_11.5", 11.5, 0.466)]:
        VCC = v_fac * flint.arb(rho) * flint.arb(Ye)
        E_res_13_GeV = dm2_ee * cos2t13 / (flint.arb(2) * VCC) / flint.arb("1e9")
        E_res_12_MeV = flint.arb(dm2_21) * cos2t12 / (flint.arb(2) * VCC * c13_2) / flint.arb("1e6")
        msw_rows.append({
            "layer": layer,
            "rho_gcm3": rho,
            "Ye": Ye,
            "VCC_eV": arb_str(VCC, 14),
            "E_res_13_GeV": arb_str(E_res_13_GeV, 14),
            "E_res_12_MeV": arb_str(E_res_12_MeV, 14),
        })

    # Exact vs truncated a_mumu comparison & Parke-Zukanovich Funchal sum rule audit
    s12 = math.sqrt(s12_2)
    c12 = math.sqrt(1.0 - s12_2)
    s13 = math.sqrt(s13_2)
    c13 = math.sqrt(1.0 - s13_2)
    s23 = math.sqrt(s23_2)
    c23 = math.sqrt(1.0 - s23_2)
    max_o13_2_diff_dm2_e6 = 0.0
    a_mumu_scan = []
    for ddeg in range(0, 360, 15):
        dr = math.radians(ddeg)
        u1 = abs(-s12 * c23 - c12 * s23 * s13 * complex(math.cos(dr), math.sin(dr))) ** 2
        u2 = abs(c12 * c23 - s12 * s23 * s13 * complex(math.cos(dr), math.sin(dr))) ** 2
        a_exact = u1 / (u1 + u2)
        a_npf = s12_2 + math.sin(2.0 * math.asin(s12)) * s13 * (s23 / c23) * math.cos(dr)
        # Difference in dm2_mumu in units of 10^-6 eV^2: (a_exact - a_npf)*dm2_21*1e6
        diff_e6 = (a_exact - a_npf) * dm2_21 * 1e6
        max_o13_2_diff_dm2_e6 = max(max_o13_2_diff_dm2_e6, abs(diff_e6))
        if ddeg in (0, 90, 180, 211, 270) or ddeg % 90 == 0:
            a_mumu_scan.append({
                "delta_cp_deg": ddeg,
                "a_mumu_exact": round(a_exact, 8),
                "a_mumu_NPF_O1": round(a_npf, 8),
                "O_s13_2_shift_1e-6_eV2": round(diff_e6, 6),
            })
    # Exact O(s13^2) analytical prediction at theta_23 = bf
    os13_2_analytic_e6 = (c12**2 - s12**2) * (s23**2 / c23**2) * s13_2 * dm2_21 * 1e6
    # Verify matter vs vacuum first-minimum effective dm2_mumu shift at T2K, NOvA, DUNE
    matter_min_shifts = []
    for name, L_km, rho, Ye, ddeg in [
        ("T2K_295km_d211", 295.0, 2.6, 0.494, 211.0),
        ("T2K_295km_d0", 295.0, 2.6, 0.494, 0.0),
        ("NOvA_810km_d211", 810.0, 2.84, 0.494, 211.0),
        ("NOvA_810km_d0", 810.0, 2.84, 0.494, 0.0),
        ("DUNE_1285km_d211", 1285.0, 2.84, 0.494, 211.0),
        ("DUNE_1285km_d0", 1285.0, 2.84, 0.494, 0.0),
    ]:
        E_guess = dm2_31 * L_km / (2.0 * math.pi * float(hc) * 1e9)
        dm2_vac_no = extract_mumu_eff_dm2(s12_2, s23_2, s13_2, ddeg, dm2_21, dm2_31, 0.0, Ye, L_km, E_guess, inp, True, False)
        dm2_mat_no = extract_mumu_eff_dm2(s12_2, s23_2, s13_2, ddeg, dm2_21, dm2_31, rho, Ye, L_km, E_guess, inp, True, False)
        dm2_mat_no_anu = extract_mumu_eff_dm2(s12_2, s23_2, s13_2, ddeg, dm2_21, dm2_31, rho, Ye, L_km, E_guess, inp, True, True)
        # Note IO with same |dm2_31|
        dm2_mat_io = extract_mumu_eff_dm2(s12_2, s23_2, s13_2, ddeg, dm2_21, dm2_31, rho, Ye, L_km, E_guess, inp, False, False)
        matter_min_shifts.append({
            "case": name,
            "dm2_eff_vac_NO_1e-3": round(dm2_vac_no * 1e3, 7),
            "dm2_eff_mat_NO_nu_1e-3": round(dm2_mat_no * 1e3, 7),
            "dm2_eff_mat_NO_anu_1e-3": round(dm2_mat_no_anu * 1e3, 7),
            "matter_shift_NO_nu_1e-6": round((dm2_mat_no - dm2_vac_no) * 1e6, 4),
            "matter_shift_NO_nu_pct": round(100.0 * (dm2_mat_no - dm2_vac_no) / dm2_vac_no, 4),
            "nu_anu_split_NO_1e-6": round((dm2_mat_no - dm2_mat_no_anu) * 1e6, 4),
            "NO_minus_IO_mat_nu_1e-6": round((dm2_mat_no - dm2_mat_io) * 1e6, 4),
        })

    # Exact NO vs IO vacuum Petcov-Piai phase phi(D21) at JUNO peak E = 4.0 MeV, L = 52.5 km
    L_juno = flint.arb("52.5")
    E_juno = flint.arb("4.0e6")
    D21_j = flint.arb(dm2_21) * L_juno / (flint.arb(4) * E_juno * hc)
    s12_2_a = flint.arb(s12_2)
    c12_2_a = flint.arb(1) - s12_2_a
    Re_j = c12_2_a * (flint.arb(2) * s12_2_a * D21_j).cos() + s12_2_a * (flint.arb(2) * c12_2_a * D21_j).cos()
    Im_j = c12_2_a * (flint.arb(2) * s12_2_a * D21_j).sin() - s12_2_a * (flint.arb(2) * c12_2_a * D21_j).sin()
    phi_j = (Im_j / Re_j).atan()
    # Effective dm2 shift from phi/(2*L/(4*E*hc)) = 2*E*hc*phi/L
    dm2_phi_shift_juno = flint.arb(2) * E_juno * hc * phi_j / L_juno
    # Verify exact identity at 80 dps via mpmath too
    mp_d21 = mpmath.mpf(dm2_21) * mpmath.mpf("52.5") / (4 * mpmath.mpf("4.0e6") * mpmath.mpf(inp["constants"]["hbar_c_eV_km"]))
    mp_err = abs(mpmath.mpf(arb_str(D21_j, 50)) - mp_d21)
    assert mp_err < mpmath.mpf("1e-45")

    # Parke & Zukanovich Funchal (PRD 111, 013008) exact disappearance offset:
    # |dm2_ee| - |dm2_mumu| = +(c12^2 - s12^2)*dm2_21 (wait: NO: dm2_ee = dm2_31 - s12^2 dm2_21,
    #   dm2_mumu = dm2_31 - c12^2 dm2_21 + sin(2t12) s13 tan(t23) cos(d) dm2_21 + O(s13^2)
    #   so NO: dm2_ee - dm2_mumu = (cos(2t12) - sin(2t12) s13 tan(t23) cos(d)) dm2_21 > 0
    #   and IO: |dm2_ee| - |dm2_mumu| = -(cos(2t12) - sin(2t12) s13 tan(t23) cos(d)) dm2_21 < 0)
    npf_const_e6 = (c12**2 - s12**2) * dm2_21 * 1e6
    npf_cos_amp_e6 = math.sin(2.0 * math.asin(s12)) * s13 * (s23 / c23) * dm2_21 * 1e6
    sbl_no_io_gap_e6 = 2.0 * npf_const_e6  # 2*cos(2t12)*dm2_21

    out = {
        "theorem": "T1_exact_3flavor_algebra_matter_eigenvalues_sum_rules",
        "precision_dps": 80,
        "sympy_identities": sym,
        "reference_inputs": {
            "source": inp["global_fits_dec2026"]["nufit7_atm_tbl"]["source"],
            "sin2_th12": s12_2,
            "sin2_th23": s23_2,
            "sin2_th13": s13_2,
            "delta_cp_deg": dcp_deg,
            "dm2_21_eV2": dm2_21,
            "dm2_31_NO_eV2": dm2_31,
        },
        "max_vieta_invariant_residual": f"{max_vieta_err:.3e}",
        "max_exact_duality_residual": f"{max_duality_err:.3e}",
        "max_physical_dm21_duality_breaking_mumu": f"{max_breaking_mumu:.6e}",
        "max_physical_dm21_duality_breaking_mue": f"{max_breaking_mue:.6e}",
        "cardano_benchmarks": eig_rows,
        "msw_resonances": msw_rows,
        "a_mumu_scan": a_mumu_scan,
        "a_mumu_O_s13_2_analytic_shift_1e-6_eV2": round(os13_2_analytic_e6, 6),
        "max_a_mumu_O_s13_2_shift_1e-6_eV2": round(max_o13_2_diff_dm2_e6, 6),
        "parke_zf_2404_08733_offset": {
            "cos2t12_dm21_1e-6_eV2": round(npf_const_e6, 4),
            "cos_delta_amp_1e-6_eV2": round(npf_cos_amp_e6, 4),
            "sbl_NO_minus_IO_gap_1e-6_eV2": round(sbl_no_io_gap_e6, 4),
            "juno_phase_phi_at_4MeV_rad": arb_str(phi_j, 16),
            "juno_phase_phi_rad_err": arb_rad_str(phi_j),
            "juno_D21_at_4MeV": arb_str(D21_j, 16),
            "juno_effective_dm2_phi_shift_at_4MeV_1e-6_eV2": arb_str(dm2_phi_shift_juno * flint.arb("1e6"), 14),
            "note": "Credits Parke & Zukanovich Funchal, Phys. Rev. D 111, 013008 (2025), arXiv:2404.08733, Eqs. (4)-(9) and Nunokawa-Parke-Zukanovich Funchal, hep-ph/0503283.",
        },
        "matter_first_minimum_shifts": matter_min_shifts,
    }
    write_json_deterministic(DATA_DIR / "results_t1.json", out)
    print(
        f"T1 PASS: max_vieta={max_vieta_err:.2e}, max_dual={max_duality_err:.2e}, "
        f"O(s13^2)={os13_2_analytic_e6:.4f}e-6 eV^2, "
        f"SBL gap={sbl_no_io_gap_e6:.3f}e-6 eV^2, "
        f"phi(4MeV)={arb_str(phi_j, 10)} rad"
    )


if __name__ == "__main__":
    main()
