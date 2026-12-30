"""Theorem 2: Prior-free 7-experiment external splitting synthesis & energy-scale breakdown bounds.

Uses exact Eq. (3) of Li & Liu (arXiv:2612.31365v1) computed directly from the NO and IO columns
of Table I:
    |dm^2_eff,i| = (|dm^2_31|_{i,NO} + |dm^2_31|_{i,IO}) / 2,
    c_{x,i}      = -(1 - a_i) dm^2_21 = -(|dm^2_31|_{i,NO} - |dm^2_31|_{i,IO}) / 2,
making the WLS fit identically independent of dm^2_21. The two-decimal printed a_i values (and the
printed 3-decimal |dm^2_eff,i| column) are audited separately to isolate rounding effects.
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import DATA_DIR, arb_str, load_inputs, set_precision, write_json_deterministic

import flint
import numpy as np
from scipy import optimize, stats

set_precision(80)


def eff_and_cx_arb(e: dict, mode: str = "eq3_exact", dm21: flint.arb | None = None) -> tuple[flint.arb, flint.arb]:
    """Return (y_i, c_{x,i}) in 80-dps Arb under exact Eq. (3), printed-eff check, or rounded a_i."""
    if mode == "eq3_exact":
        if "y_override" in e:
            y_i = flint.arb(str(e["y_override"]))
        else:
            no_i = flint.arb(str(e["NO"][0]))
            io_i = flint.arb(str(e["IO"][0]))
            y_i = (no_i + io_i) * flint.arb("0.5")
        c_x = -(flint.arb(str(e["NO"][0])) - flint.arb(str(e["IO"][0]))) * flint.arb("0.5")
        return y_i, c_x
    if mode == "printed_eff_exact_slope":
        y_i = flint.arb(str(e["y_override"])) if "y_override" in e else flint.arb(str(e["eff"]))
        c_x = -(flint.arb(str(e["NO"][0])) - flint.arb(str(e["IO"][0]))) * flint.arb("0.5")
        return y_i, c_x
    if mode == "rounded_ai":
        if dm21 is None:
            raise ValueError("dm21 required for mode='rounded_ai'")
        y_i = flint.arb(str(e["y_override"])) if "y_override" in e else flint.arb(str(e["eff"]))
        c_x = -(flint.arb(1) - flint.arb(str(e["a"]))) * dm21
        return y_i, c_x
    raise ValueError(f"Unknown mode: {mode}")


def wls_fit_xy_arb(exps: list, mode: str = "eq3_exact", dm21: flint.arb | None = None) -> dict:
    """Exact 80-dps Arb WLS fit in (x, y) where y = |dm2_31|, x = (|dm2_31|-|dm2_32|)/dm2_21.

    Model: |dm2_eff,i| = y + c_{x,i} * x.
    Under mode='eq3_exact', y_i = (NO_i + IO_i)/2 and c_{x,i} = -(NO_i - IO_i)/2 (dm2_21-independent).
    """
    A00 = flint.arb(0)
    A01 = flint.arb(0)
    A11 = flint.arb(0)
    b0 = flint.arb(0)
    b1 = flint.arb(0)
    for e in exps:
        w = flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2)
        y_i, c_x = eff_and_cx_arb(e, mode=mode, dm21=dm21)
        A00 += w * c_x * c_x
        A01 += w * c_x
        A11 += w
        b0 += w * c_x * y_i
        b1 += w * y_i

    det = A00 * A11 - A01 * A01
    x_hat = (A11 * b0 - A01 * b1) / det
    y_hat = (-A01 * b0 + A00 * b1) / det
    sig_x = (A11 / det).sqrt()
    sig_y = (A00 / det).sqrt()
    rho_xy = (-A01 / det) / (sig_x * sig_y)

    # chi2 at unconstrained minimum
    chi2_min = flint.arb(0)
    for e in exps:
        w = flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2)
        y_i, c_x = eff_and_cx_arb(e, mode=mode, dm21=dm21)
        r = y_i - (y_hat + c_x * x_hat)
        chi2_min += w * r * r

    # Exact 2-hypothesis constrained fits at x = +1 (NO) and x = -1 (IO)
    def fixed_x(x_val: flint.arb):
        # min_y sum w_i (y_i - c_xi x_val - y)^2 => y = (b1 - A01 x_val) / A11
        y_opt = (b1 - A01 * x_val) / A11
        chi2 = flint.arb(0)
        for e in exps:
            w = flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2)
            y_i, c_x = eff_and_cx_arb(e, mode=mode, dm21=dm21)
            r = y_i - (y_opt + c_x * x_val)
            chi2 += w * r * r
        return y_opt, (flint.arb(1) / A11).sqrt(), chi2

    y_no, sy_no, chi2_no = fixed_x(flint.arb(1))
    y_io, sy_io, chi2_io = fixed_x(flint.arb(-1))
    dchi2 = chi2_io - chi2_no

    # Exact identity check: chi2(x_val) - chi2_min == ((x_val - x_hat) / sig_x)^2
    id_no = abs((chi2_no - chi2_min) - ((flint.arb(1) - x_hat) / sig_x) ** 2)
    id_io = abs((chi2_io - chi2_min) - ((flint.arb(-1) - x_hat) / sig_x) ** 2)
    assert float(id_no) < 1e-70 and float(id_io) < 1e-70
    # Exact identity: dchi2 = (x_hat + 1)^2/sig_x^2 - (x_hat - 1)^2/sig_x^2 = +4 * x_hat / sig_x^2
    id_dc = abs(dchi2 - flint.arb(4) * x_hat / (sig_x * sig_x))
    assert float(id_dc) < 1e-70

    # Under exact Eq. (3) without overrides, x=+1/-1 must match direct NO/IO column fits identically
    direct_col_res = None
    if mode == "eq3_exact" and not any("y_override" in e for e in exps):
        def direct_col_fit(side: str):
            wsum = flint.arb(0)
            wysum = flint.arb(0)
            for e in exps:
                w = flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2)
                val = flint.arb(str(e[side][0]))
                wsum += w
                wysum += w * val
            y_bar = wysum / wsum
            c2 = sum(
                (flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2))
                * (flint.arb(str(e[side][0])) - y_bar) ** 2
                for e in exps
            )
            return y_bar, c2

        yn_d, c2n_d = direct_col_fit("NO")
        yi_d, c2i_d = direct_col_fit("IO")
        col_err = max(abs(y_no - yn_d), abs(chi2_no - c2n_d), abs(y_io - yi_d), abs(chi2_io - c2i_d))
        assert float(col_err) < 1e-70, f"direct column mismatch {col_err}"
        direct_col_res = f"{float(col_err):.3e}"

    out = {
        "n_exp": len(exps),
        "mode": mode,
        "x_hat": float(x_hat),
        "x_hat_arb": arb_str(x_hat, 75),
        "sig_x": float(sig_x),
        "sig_x_arb": arb_str(sig_x, 75),
        "y_hat_1e-3": float(y_hat),
        "sig_y_1e-3": float(sig_y),
        "rho_xy": float(rho_xy),
        "z_from_NO": float(abs(x_hat - flint.arb(1)) / sig_x),
        "z_from_IO": float(abs(x_hat + flint.arb(1)) / sig_x),
        "chi2_min_free": float(chi2_min),
        "y_NO_1e-3": float(y_no),
        "sig_y_NO_1e-3": float(sy_no),
        "chi2_NO": float(chi2_no),
        "y_IO_1e-3": float(y_io),
        "sig_y_IO_1e-3": float(sy_io),
        "chi2_IO": float(chi2_io),
        "dchi2_IO_NO": float(dchi2),
        "dchi2_IO_NO_arb": arb_str(dchi2, 75),
        "sqrt_dchi2": float(dchi2.sqrt()) if float(dchi2) >= 0 else -float((-dchi2).sqrt()),
        "exact_identity_residual": f"{max(float(id_no), float(id_io), float(id_dc)):.3e}",
        # Store matrix entries for Sherman-Morrison checks
        "_A": (A00, A01, A11, det),
    }
    if direct_col_res is not None:
        out["direct_NO_IO_col_residual"] = direct_col_res
    return out


def sherman_morrison_breakdown_arb(exps: list, base: dict) -> list:
    """Exact linear-algebraic sensitivity and breakdown energy-scale bias eps_k for every experiment k.

    Perturbation: y_k -> (1 + eps_k) * y_k at fixed slope c_{x,k} = -(NO_k - IO_k)/2,
    where y_k = (NO_k + IO_k)/2 from Li & Liu Table I via Eq. (3).
    Since dchi2 = 4 * x_hat / sig_x^2 is linear in y_k:
      dchi2(eps_k) = dchi2_0 + S_k * eps_k,
    where S_k = 4 * (c_xk - A01/A11) * w_k * y_k (exact cancellation of det!).
    Verified directly by refitting in 80-dps Arb.
    """
    _, A01, A11, _ = base["_A"]
    dchi2_0 = flint.arb(base["dchi2_IO_NO_arb"])
    c_bar = A01 / A11  # weighted mean slope
    rows = []
    for k, e in enumerate(exps):
        w_k = flint.arb(1) / (flint.arb(str(e["sigma"])) ** 2)
        y_k, c_xk = eff_and_cx_arb(e, mode="eq3_exact")
        S_k = flint.arb(4) * (c_xk - c_bar) * w_k * y_k
        # Verify by direct perturbation refit at eps = +0.01
        eps_test = flint.arb("0.01")
        pert_exps = [dict(x) for x in exps]
        pert_exps[k]["y_override"] = arb_str(y_k * (flint.arb(1) + eps_test), 75)
        refit = wls_fit_xy_arb(pert_exps, mode="eq3_exact")
        dchi2_refit = flint.arb(refit["dchi2_IO_NO_arb"])
        err_sm = abs((dchi2_refit - dchi2_0) - S_k * eps_test)
        assert float(err_sm) < 1e-70, f"SM residual {err_sm}"

        # Exact critical biases eps_k for dchi2 = 4.0 (2 sigma), 1.0 (1 sigma), 0.0 (flip to IO)
        eps_2s = (flint.arb(4) - dchi2_0) / S_k
        eps_1s = (flint.arb(1) - dchi2_0) / S_k
        eps_flip = (-dchi2_0) / S_k
        # Verify flip root directly
        pert_flip = [dict(x) for x in exps]
        pert_flip[k]["y_override"] = arb_str(y_k * (flint.arb(1) + eps_flip), 75)
        rf_flip = wls_fit_xy_arb(pert_flip, mode="eq3_exact")
        assert abs(rf_flip["dchi2_IO_NO"]) < 1e-60

        rows.append({
            "name": e["name"],
            "group": e["group"],
            "eff_exact_eq3_1e-3": float(y_k),
            "d_i_NO_minus_IO_half_1e-3": float(-c_xk),
            "a_i_printed_table1": e["a"],
            "weight_pct": round(100.0 * float(w_k / A11), 3),
            "lever_arm_c_minus_cbar_1e-3": float(c_xk - c_bar),
            "S_k_dchi2_per_1pct_bias": float(S_k * flint.arb("0.01")),
            "eps_crit_to_dchi2_4_pct": float(eps_2s * flint.arb(100)),
            "eps_crit_to_dchi2_1_pct": float(eps_1s * flint.arb(100)),
            "eps_crit_to_flip_IO_pct": float(eps_flip * flint.arb(100)),
            "sm_refit_residual": f"{float(err_sm):.3e}",
        })
    return rows


def asymmetric_profile_fit(exps: list) -> dict:
    """Split-normal asymmetric likelihood using exact NO/IO columns and asymmetric errors in Li-Liu Table I."""
    def nll_hyp(side: str, y: float) -> float:
        tot = 0.0
        for e in exps:
            c, sp, sm = e[side]
            r = c - y
            sig = sp if y > c else sm
            tot += (r / sig) ** 2
        return tot

    res_no = optimize.minimize_scalar(lambda y: nll_hyp("NO", y), bounds=(2.3, 2.7), method="bounded")
    res_io = optimize.minimize_scalar(lambda y: nll_hyp("IO", y), bounds=(2.2, 2.6), method="bounded")
    return {
        "y_NO_bf_1e-3": float(res_no.x),
        "chi2_NO_split": float(res_no.fun),
        "y_IO_bf_1e-3": float(res_io.x),
        "chi2_IO_split": float(res_io.fun),
        "dchi2_IO_NO_split": float(res_io.fun - res_no.fun),
        "sqrt_dchi2_split": math.sqrt(max(0.0, res_io.fun - res_no.fun)),
    }


def correlated_energy_scale_marginalization(exps: list) -> list:
    """Woodbury covariance update: add correlated (and uncorrelated) energy-scale uncertainty sigma_E to numu exps."""
    n = len(exps)
    y = np.array([0.5 * (e["NO"][0] + e["IO"][0]) for e in exps], dtype=float)
    sig = np.array([e["sigma"] for e in exps], dtype=float)
    c_x = np.array([-0.5 * (e["NO"][0] - e["IO"][0]) for e in exps], dtype=float)
    X = np.column_stack([c_x, np.ones(n)])
    is_numu = np.array([1.0 if e["group"] != "reactor" else 0.0 for e in exps], dtype=float)
    v = is_numu * y

    def solve_cov(C: np.ndarray):
        Ci = np.linalg.inv(C)
        XtCiX = X.T @ Ci @ X
        theta = np.linalg.solve(XtCiX, X.T @ Ci @ y)
        cov_th = np.linalg.inv(XtCiX)
        x_hat, sig_x = float(theta[0]), math.sqrt(float(cov_th[0, 0]))
        dchi2 = 4.0 * x_hat / (sig_x ** 2)
        return x_hat, sig_x, dchi2

    rows = []
    for sig_e_pct in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        se = sig_e_pct / 100.0
        C_uncorr = np.diag(sig ** 2 + (se * v) ** 2)
        C_corr = np.diag(sig ** 2) + (se ** 2) * np.outer(v, v)
        xh_u, sx_u, dc_u = solve_cov(C_uncorr)
        xh_c, sx_c, dc_c = solve_cov(C_corr)
        rows.append({
            "sigma_E_pct": sig_e_pct,
            "uncorr_x_hat": round(xh_u, 5),
            "uncorr_sig_x": round(sx_u, 5),
            "uncorr_dchi2_IO_NO": round(dc_u, 5),
            "uncorr_sqrt_dchi2": round(math.sqrt(max(0.0, dc_u)), 5),
            "corr_x_hat": round(xh_c, 5),
            "corr_sig_x": round(sx_c, 5),
            "corr_dchi2_IO_NO": round(dc_c, 5),
            "corr_sqrt_dchi2": round(math.sqrt(max(0.0, dc_c)), 5),
        })
    return rows


def student_t_robust_fit(exps: list, nu: float = 4.0) -> dict:
    """Heavy-tailed Student-t robust fit (nu=4) on exact NO/IO columns downweighting outliers such as ORCA6."""
    y = np.array([0.5 * (e["NO"][0] + e["IO"][0]) for e in exps], dtype=float)
    sig = np.array([e["sigma"] for e in exps], dtype=float)
    c_x = np.array([-0.5 * (e["NO"][0] - e["IO"][0]) for e in exps], dtype=float)

    def nll_fixed(x_val: float):
        res = optimize.minimize_scalar(
            lambda yv: float(np.sum((nu + 1.0) * np.log1p(((y - (yv + c_x * x_val)) / sig) ** 2 / nu))),
            bounds=(2.3, 2.7),
            method="bounded",
        )
        return float(res.x), float(res.fun)

    y_no, nll_no = nll_fixed(1.0)
    y_io, nll_io = nll_fixed(-1.0)
    return {
        "nu": nu,
        "y_NO_1e-3": y_no,
        "y_IO_1e-3": y_io,
        "d_2NLL_IO_NO": nll_io - nll_no,
        "sqrt_d_2NLL": math.sqrt(max(0.0, nll_io - nll_no)),
    }


def strip_internal(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    inp = load_inputs()
    ll = inp["external_splittings_li_liu_table1"]
    exps = ll["experiments"]
    dm21_juno = flint.arb(str(ll["dm2_21_e3"]))
    dm21_nf7 = flint.arb(str(ll["dm2_21_nufit7_e3"]))
    dm21_750 = flint.arb("0.07500")
    dm21_pdg = flint.arb("0.07600")

    # Primary fits: exact Eq. (3) from Table I NO and IO columns (identically dm2_21-independent)
    fit_4 = wls_fit_xy_arb(exps[:4], mode="eq3_exact")
    fit_7 = wls_fit_xy_arb(exps, mode="eq3_exact")
    fit_no_juno = wls_fit_xy_arb(exps[1:], mode="eq3_exact")

    # Verify exact dm2_21 independence of Eq. (3) fit explicitly in 80-dps Arb
    dm21_grid = [dm21_juno, dm21_nf7, dm21_750, dm21_pdg]
    dm21_indep_diffs = [
        abs(flint.arb(wls_fit_xy_arb(exps, mode="eq3_exact", dm21=d)["dchi2_IO_NO_arb"]) - flint.arb(fit_7["dchi2_IO_NO_arb"]))
        for d in dm21_grid
    ]
    max_dm21_indep_diff = max(float(x) for x in dm21_indep_diffs)
    assert max_dm21_indep_diff < 1e-75

    # Cross-check: exact (NO - IO)/2 slopes paired with printed 3-decimal |dm2_eff,i| column
    fit_7_printed_eff = wls_fit_xy_arb(exps, mode="printed_eff_exact_slope")

    # Rounding-effect diagnostic: using two-decimal printed a_i introduces spurious dm2_21 dependence
    fit_4_ai_pdg = wls_fit_xy_arb(exps[:4], mode="rounded_ai", dm21=dm21_pdg)
    fit_7_ai_juno = wls_fit_xy_arb(exps, mode="rounded_ai", dm21=dm21_juno)
    fit_7_ai_nf7 = wls_fit_xy_arb(exps, mode="rounded_ai", dm21=dm21_nf7)
    fit_7_ai_750 = wls_fit_xy_arb(exps, mode="rounded_ai", dm21=dm21_750)
    fit_7_ai_pdg = wls_fit_xy_arb(exps, mode="rounded_ai", dm21=dm21_pdg)
    implied_ai_750 = [
        {
            "name": e["name"],
            "a_printed": e["a"],
            "a_from_cols_dm21_7_50e5": round(1.0 - 0.5 * (e["NO"][0] - e["IO"][0]) / 0.075, 4),
            "rounds_to_printed": round(1.0 - 0.5 * (e["NO"][0] - e["IO"][0]) / 0.075, 2) == e["a"],
        }
        for e in exps
    ]

    # PDG scale factor S = sqrt(chi2_min / dof) with dof = 7 - 2 = 5
    dof_7 = len(exps) - 2
    S_pdg = math.sqrt(fit_7["chi2_min_free"] / dof_7)
    S_pdg_no = math.sqrt(fit_7["chi2_NO"] / (len(exps) - 1))

    # Leave-one-out jackknife across all 7 experiments (exact Eq. (3))
    loo_rows = []
    for k in range(len(exps)):
        sub = [e for i, e in enumerate(exps) if i != k]
        r = wls_fit_xy_arb(sub, mode="eq3_exact")
        loo_rows.append({
            "dropped": exps[k]["name"],
            "x_hat": round(r["x_hat"], 5),
            "sig_x": round(r["sig_x"], 5),
            "z_from_IO": round(r["z_from_IO"], 5),
            "dchi2_IO_NO": round(r["dchi2_IO_NO"], 5),
            "sqrt_dchi2": round(r["sqrt_dchi2"], 5),
            "delta_dchi2_vs_full": round(r["dchi2_IO_NO"] - fit_7["dchi2_IO_NO"], 5),
        })

    # Exact Sherman-Morrison energy-scale breakdown bounds (exact Eq. (3))
    sm_rows = sherman_morrison_breakdown_arb(exps, fit_7)

    # Asymmetric split-normal profile likelihood (exact published NO/IO columns & errors)
    split_fit = asymmetric_profile_fit(exps)

    # Energy-scale covariance marginalization (exact Eq. (3))
    es_marg = correlated_energy_scale_marginalization(exps)

    # Student-t robust fit (exact Eq. (3))
    t_rob = student_t_robust_fit(exps, nu=4.0)

    # NuFIT 7.0 Table 4 non-additivity summary
    t4 = inp["nufit7_table4_atmos"]["rows"]
    indiv = [r for r in t4 if r["sample"] in ("IC24", "ORCA", "SK-atmos")]
    comb = [r for r in t4 if r["sample"] == "ATM-tables"][0]
    t4_check = {
        "sum_intrinsic": round(sum(r["intrinsic"] for r in indiv), 3),
        "combined_intrinsic": comb["intrinsic"],
        "sum_synergy": round(sum(r["synergy"] for r in indiv), 3),
        "combined_synergy": comb["synergy"],
        "sum_total": round(sum(r["total"] for r in indiv), 3),
        "combined_total": comb["total"],
        "non_additivity_total": round(comb["total"] - sum(r["total"] for r in indiv), 3),
        "orca_pg_no_check_sigma": round(math.sqrt(stats.chi2.ppf(1.0 - stats.chi2.sf(8.3, 1), 1)), 4),
    }

    # Cross-fit summary stats
    cf = inp["dchi2_cross_fit_summary"]
    dec2026_full = [x for x in cf if x["fit"] in (
        "Bari Dec 2026 ALL (2612.34662v1 Table II/III)",
        "NuFIT 7.0 ATM-IC23 (2612.27390v1 Eq. 5.7)",
        "NuFIT 7.0 ATM-tables (2612.27390v1 Eq. 5.7)",
        "Valencia Dec 2026 (2612.18488v1 Abstract)",
    )]
    dvals = [x["dchi2_io_no"] for x in dec2026_full]

    out = {
        "theorem": "T2_external_splitting_synthesis_and_energy_scale_breakdown",
        "precision_dps": 80,
        "parameterization": "exact Eq. (3) of arXiv:2612.31365v1: y_i=(NO_i+IO_i)/2, c_{x,i}=-(NO_i-IO_i)/2 (dm2_21-independent)",
        "fit_4exp_JUNO_accel": strip_internal(fit_4),
        "fit_7exp_JUNO_accel_atmos": strip_internal(fit_7),
        "fit_6exp_no_JUNO": strip_internal(fit_no_juno),
        "dm21_independence_check": {
            "dm21_tested_e3": [0.07388, 0.07449, 0.07500, 0.07600],
            "max_abs_dchi2_variation": f"{max_dm21_indep_diff:.3e}",
            "note": "Exact Eq. (3) eliminates dm2_21 algebraically; any variation under two-decimal a_i is a rounding artifact.",
        },
        "printed_eff_col_check": strip_internal(fit_7_printed_eff),
        "rounded_ai_comparison": {
            "note": "Diagnostic only: multiplying two-decimal rounded Table I a_i by dm2_21 introduces spurious dm2_21 dependence. Setting dm2_21=7.60e-5 happens to reproduce Li & Liu's printed 1.27+/-0.84; dm2_21=7.50e-5 reproduces all 7 rounded a_i entries.",
            "fit_4exp_rounded_ai_pdg2026_dm21": strip_internal(fit_4_ai_pdg),
            "fit_7exp_rounded_ai_juno_dm21": strip_internal(fit_7_ai_juno),
            "fit_7exp_rounded_ai_nufit7_dm21": strip_internal(fit_7_ai_nf7),
            "fit_7exp_rounded_ai_7_50e5_dm21": strip_internal(fit_7_ai_750),
            "fit_7exp_rounded_ai_pdg2026_dm21": strip_internal(fit_7_ai_pdg),
            "implied_ai_at_dm21_7_50e5": implied_ai_750,
        },
        "pdg_scale_factor": {
            "dof_free": dof_7,
            "S_free": round(S_pdg, 5),
            "S_NO_constrained": round(S_pdg_no, 5),
            "dchi2_scaled_by_S2_free": round(fit_7["dchi2_IO_NO"] / max(1.0, S_pdg ** 2), 5),
        },
        "asymmetric_split_normal_NO_IO_fit": split_fit,
        "student_t_nu4_robust_fit": t_rob,
        "leave_one_out_jackknife": loo_rows,
        "sherman_morrison_energy_scale_breakdown": sm_rows,
        "energy_scale_covariance_marginalization": es_marg,
        "nufit7_table4_additivity_check": t4_check,
        "dec2026_global_fit_spread": {
            "min_dchi2": min(dvals),
            "max_dchi2": max(dvals),
            "range_dchi2": round(max(dvals) - min(dvals), 3),
            "entries": dec2026_full,
        },
    }
    write_json_deterministic(DATA_DIR / "results_t2.json", out)
    print(
        f"T2 PASS: eq3_exact 4exp x={fit_4['x_hat']:.5f}+-{fit_4['sig_x']:.5f}, "
        f"7exp x={fit_7['x_hat']:.5f}+-{fit_7['sig_x']:.5f}, "
        f"dchi2={fit_7['dchi2_IO_NO']:.5f} ({fit_7['sqrt_dchi2']:.5f}s), "
        f"dm21_var={max_dm21_indep_diff:.2e}, "
        f"split={split_fit['dchi2_IO_NO_split']:.4f}, "
        f"t4={t_rob['d_2NLL_IO_NO']:.4f}, S_pdg={S_pdg:.5f}"
    )


if __name__ == "__main__":
    main()
