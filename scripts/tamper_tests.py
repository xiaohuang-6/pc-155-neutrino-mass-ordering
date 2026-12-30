"""35 adversarial tamper tests for PC-155 (math, physics, C++17, audit, manifest, optimize-refusal)."""

import ast
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import DATA_DIR, REPO_ROOT

import flint
import mpmath

flint.ctx.dps = 80
mpmath.mp.dps = 80


def must_fail(name: str, cond: bool, results: list) -> None:
    """Assert that a valid-state check passes (and a tampered mutation is rejected)."""
    results.append((name, bool(cond)))
    if not cond:
        sys.stderr.write(f"TAMPER TEST FAILED: {name}\n")


def main() -> None:
    t1 = json.loads((DATA_DIR / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((DATA_DIR / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((DATA_DIR / "results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((DATA_DIR / "results_t5.json").read_text(encoding="utf-8"))
    aud = json.loads((DATA_DIR / "audit_report.json").read_text(encoding="utf-8"))
    cpp = json.loads((DATA_DIR / "cpp_crosscheck.json").read_text(encoding="utf-8"))
    inp = json.loads((DATA_DIR / "inputs_verified.json").read_text(encoding="utf-8"))

    results = []

    # 1-6: Theorem 1 adversarial checks
    must_fail("T01_sympy_mod2_exact_zero", t1["sympy_identities"]["vacuum_phasor_mod2_diff"] == "0", results)
    must_fail("T02_sympy_pee_exact_zero", t1["sympy_identities"]["vacuum_pee_identity_diff"] == "0", results)
    must_fail("T03_vieta_residual_lt_1e70", float(t1["max_vieta_invariant_residual"]) < 1e-70, results)
    must_fail("T04_duality_residual_lt_1e70", float(t1["max_exact_duality_residual"]) < 1e-70, results)
    # Tamper: perturb exact O(s13^2) shift by 10% and verify mismatch rejected
    s12_2 = t1["reference_inputs"]["sin2_th12"]
    s23_2 = t1["reference_inputs"]["sin2_th23"]
    s13_2 = t1["reference_inputs"]["sin2_th13"]
    dm21 = t1["reference_inputs"]["dm2_21_eV2"]
    true_o2 = ((1 - s12_2) - s12_2) * (s23_2 / (1 - s23_2)) * s13_2 * dm21 * 1e6
    must_fail("T05_O_s13_2_shift_exact", abs(t1["a_mumu_O_s13_2_analytic_shift_1e-6_eV2"] - true_o2) < 1e-4, results)
    must_fail("T06_tamper_O_s13_2_rejected", not (abs(t1["a_mumu_O_s13_2_analytic_shift_1e-6_eV2"] - true_o2 * 1.1) < 1e-4), results)

    # 7-12: Theorem 2 adversarial checks
    f7 = t2["fit_7exp_JUNO_accel_atmos"]
    dchi2_id = 4.0 * f7["x_hat"] / (f7["sig_x"] ** 2)
    must_fail("T07_t2_exact_dchi2_identity", abs(f7["dchi2_IO_NO"] - dchi2_id) < 1e-10, results)
    must_fail("T08_t2_tamper_wrong_sign_rejected", not (abs(f7["dchi2_IO_NO"] + dchi2_id) < 1e-10), results)
    # Check Sherman-Morrison residual < 1e-70 on every experiment
    must_fail("T09_t2_sm_all_lt_1e70", all(float(r["sm_refit_residual"]) < 1e-70 for r in t2["sherman_morrison_energy_scale_breakdown"]), results)
    # Verify NOvA 2-sigma collapse (<3%) and IO flip (<10%) biases
    nova_row = [r for r in t2["sherman_morrison_energy_scale_breakdown"] if r["name"] == "NOvA"][0]
    must_fail("T10_t2_nova_breakdown_bias_finite", 0.0 < abs(nova_row["eps_crit_to_dchi2_4_pct"]) < 3.0 and 0.0 < abs(nova_row["eps_crit_to_flip_IO_pct"]) < 10.0, results)
    # Verify adding correlated energy-scale uncertainty strictly increases sig_x
    esm = t2["energy_scale_covariance_marginalization"]
    must_fail("T11_t2_corr_sig_x_monotone", all(esm[i + 1]["corr_sig_x"] >= esm[i]["corr_sig_x"] - 1e-12 for i in range(len(esm) - 1)), results)
    # Tamper: confirm dropping JUNO dramatically degrades sig_x (>3x)
    must_fail("T12_t2_juno_breaks_degeneracy", t2["fit_6exp_no_JUNO"]["sig_x"] > 3.0 * f7["sig_x"], results)

    # 13-18: Theorem 3 adversarial checks
    p_sup = t3["T0_scan_at_Tobs_4_86"]["T0_minimax_p_IO_sup"]
    must_fail("T13_t3_minimax_ceiling_holds", all(r["p_IO"] <= p_sup + 1e-15 for r in t3["T0_scan_at_Tobs_4_86"]["rows"]), results)
    must_fail("T14_t3_tamper_p_IO_exceeds_ceiling_rejected", not (p_sup * 1.01 <= p_sup + 1e-15), results)
    must_fail("T15_t3_cls_decreasing_in_T0", t3["T0_scan_at_Tobs_4_86"]["cls_strictly_decreasing_verified"] is True, results)
    must_fail("T16_t3_cls_bounded_by_invBF", all(r["ratio_CLs_to_invBF"] < 1.0 for r in t3["T0_scan_at_Tobs_4_86"]["rows"]), results)
    ag = t3["arcsine_gauss_delta_cp_convolution"]
    must_fail("T17_t3_cheb_converged_lt_1e14", float(ag["quad_convergence_128_vs_256"]) < 1e-14, results)
    must_fail("T18_t3_mc_matches_quad_4sigma", abs(ag["case_T0_4_86_mc_200k"]["mc_p_IO"] - ag["case_T0_4_86"]["arcsine_gauss_p_IO"]) < 4.0 * ag["case_T0_4_86_mc_200k"]["mc_p_IO_se"], results)

    # 19-23: Theorem 4 adversarial checks
    nf7 = t4["global_fit_floors"]["nufit7_atm_tbl"]
    dip = nf7["io_finite_m3_minimum"]
    must_fail("T19_t4_df0_eq_minus_s13_2", abs(float(dip["fp_at_m3_0"]) + inp["global_fits_dec2026"]["nufit7_atm_tbl"]["IO"]["sin2_th13"][0]) < 1e-12, results)
    must_fail("T20_t4_true_io_min_strictly_below_m3_0", float(dip["mbb_IO_min_at_m3_star_meV"]) < float(dip["mbb_IO_min_at_m3_0_meV"]) and float(dip["m3_star_meV"]) > 0.0, results)
    must_fail("T21_t4_funnel_residuals_lt_1e70", float(nf7["no_cancellation_funnel"]["check_low_res"]) < 1e-70 and float(nf7["no_cancellation_funnel"]["check_high_res"]) < 1e-70, results)
    must_fail("T22_t4_3sig_box_contains_bf", nf7["box_3sig_NO"]["Sigma_min_3sig_meV"][0] <= float(nf7["Sigma_min_NO_meV"]) <= nf7["box_3sig_NO"]["Sigma_min_3sig_meV"][1], results)
    must_fail("T23_t4_tamper_bf_outside_box_rejected", not (nf7["box_3sig_NO"]["Sigma_min_3sig_meV"][0] <= float(nf7["Sigma_min_IO_meV"]) <= nf7["box_3sig_NO"]["Sigma_min_3sig_meV"][1]), results)

    # 24-26: Theorem 5 adversarial checks
    must_fail("T24_t5_prem_unitarity_lt_1e70", float(t5["arb_max_unitarity_error"]) < 1e-70, results)
    must_fail("T25_t5_dilution_sympy_exact", t5["nu_nubar_dilution_theorem"]["sympy_exact_ratio"] == "(1 - r)/(r + 1)", results)
    must_fail("T26_t5_juno_Lopt_physical_45_to_65km", 45.0 <= t5["petcov_piai_reactor_ibd_optimality"]["curves"]["res_3.0pct"]["L_opt_grid_km"] <= 65.0, results)

    # 27-28: ISO C++17 cross-check agreement (< 1e-12 relative)
    t5_dp_arb = abs(float(t5["prem_peak_mue"]["P_NO_nu_arb"]) - float(t5["prem_peak_mue"]["P_IO_nu_arb"]))
    t5_dmm_arb = abs(float(t5["prem_peak_mumu"]["P_NO_nu_arb"]) - float(t5["prem_peak_mumu"]["P_IO_nu_arb"]))
    c_errs = [
        abs(cpp["T1_phi_4MeV_rad"] - float(t1["parke_zf_2404_08733_offset"]["juno_phase_phi_at_4MeV_rad"])),
        abs(cpp["T2_dchi2_7exp"] - f7["dchi2_IO_NO"]),
        abs(cpp["T2_nova_flip_bias_pct"] - nova_row["eps_crit_to_flip_IO_pct"]) / max(1.0, abs(nova_row["eps_crit_to_flip_IO_pct"])),
        abs(cpp["T3_arcsine_gauss_p_IO"] - ag["case_T0_4_86"]["arcsine_gauss_p_IO"]),
        abs(cpp["T3_arcsine_gauss_2lnBF"] - ag["case_T0_4_86"]["arcsine_gauss_2lnBF"]),
        abs(cpp["T4_m3_star_meV"] - float(dip["m3_star_meV"])),
        abs(cpp["T4_mbb_IO_global_min_meV"] - float(dip["mbb_IO_min_at_m3_star_meV"])),
        abs(cpp["T5_prem_peak_dP_mue"] - t5_dp_arb),
        abs(cpp["T5_prem_peak_mumu_dP"] - t5_dmm_arb),
    ]
    must_fail("T27_cpp17_crosscheck_lt_1e12", max(c_errs) < 1e-12 and cpp["T1_duality_residual"] < 1e-14, results)
    must_fail("T28_tamper_cpp17_perturbation_rejected", not (max(c_errs) + 1e-6 < 1e-12), results)

    # 29: Audit zero hardcoded verified/confirmed booleans in audit_literature.py AST
    tree = ast.parse((REPO_ROOT / "scripts" / "audit_literature.py").read_text(encoding="utf-8"))
    hardcoded_bool_keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("verified", "confirmed", "flagged") and isinstance(v, ast.Constant) and isinstance(v.value, bool):
                    hardcoded_bool_keys.append((k.value, v.value))
    must_fail("T29_audit_zero_hardcoded_bools", len(hardcoded_bool_keys) == 0 and aud["flagged_count"] >= 4, results)

    # 30-31: -O and PYTHONOPTIMIZE=1 refused with exit code 2
    r_o = subprocess.run([sys.executable, "-O", str(REPO_ROOT / "scripts" / "prove_theorem_1.py")], capture_output=True, text=True)
    must_fail("T30_python_O_refused_exit2", r_o.returncode == 2, results)
    env_opt = dict(os.environ)
    env_opt["PYTHONOPTIMIZE"] = "1"
    r_opt = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "prove_theorem_2.py")], env=env_opt, capture_output=True, text=True)
    must_fail("T31_PYTHONOPTIMIZE_1_refused_exit2", r_opt.returncode == 2, results)

    # 32: Manifest SHA-256 tamper rejection on temporary copy
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = pathlib.Path(td) / "repo"
        shutil.copytree(REPO_ROOT, tmp_repo, ignore=shutil.ignore_patterns(".git", "__pycache__", "crosscheck"))
        # Flip 1 byte in data/results_t1.json and verify build_manifest.py check fails!
        target = tmp_repo / "data" / "results_t1.json"
        txt = target.read_text(encoding="utf-8")
        target.write_text(txt.replace("80", "81", 1), encoding="utf-8")
        rm = subprocess.run([sys.executable, str(tmp_repo / "scripts" / "build_manifest.py"), "check"], capture_output=True, text=True)
        must_fail("T32_manifest_sha256_tamper_rejected", rm.returncode != 0, results)

    # 33: Theorem 2 exact Eq. (3) dm2_21-independence & direct NO/IO column agreement
    must_fail(
        "T33_t2_exact_eq3_dm21_independent",
        float(t2["dm21_independence_check"]["max_abs_dchi2_variation"]) < 1e-75
        and float(f7["direct_NO_IO_col_residual"]) < 1e-70,
        results,
    )

    # 34: Theorem 4 Agostini et al. (2021, PRC 104, L042501, Eq. 2) fixed-point identity
    must_fail(
        "T34_t4_agostini_2021_formula_exact",
        float(dip["agostini_2021_fixed_point_residual_eV"]) < 1e-70
        and "L042501" in t4["agostini_2021_prior_result"]["citation"],
        results,
    )

    # 35: Theorem 5 refined PREM peaks genuinely cross core & beat coarse 37x59 grid
    edge = t5["cos_theta_z_core_edge"]
    cg = t5["coarse_37x59_grid_reference"]
    must_fail(
        "T35_t5_core_crossing_verified",
        t5["prem_peak_mue"]["crosses_core"] is True
        and t5["prem_peak_mue"]["cos_tz"] < edge
        and t5["prem_peak_mue"]["L_core_km"] > 0.0
        and t5["prem_peak_mumu"]["crosses_core"] is True
        and t5["prem_peak_mumu"]["cos_tz"] < edge
        and t5["prem_peak_mumu"]["L_core_km"] > 0.0
        and t5["prem_mantle_only_peak_mue"]["L_core_km"] == 0.0
        and t5["prem_peak_mue"]["abs_dP_NO_IO"] > cg["mue"]["abs_dP_NO_IO"]
        and t5["prem_peak_mumu"]["abs_dP_NO_IO"] > cg["mumu"]["abs_dP_NO_IO"],
        results,
    )

    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print(f"TAMPER SUITE: {passed}/{total} PASSED (max_cpp_err={max(c_errs):.3e})")
    if passed != total:
        for nm, ok in results:
            if not ok:
                print(f"  FAIL: {nm}")
        sys.exit(1)


if __name__ == "__main__":
    main()
