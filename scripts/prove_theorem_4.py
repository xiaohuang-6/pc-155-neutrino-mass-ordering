"""Theorem 4: 80-dps Arb absolute mass-scale ordering thresholds, updated Agostini et al. (2021) IO m_bb minimum, and DESI DR2 tension.

The inverted-ordering m_bb minimum at finite m_3 = |U_e3|^2 / (|U_e1|^2/m_1 - |U_e2|^2/m_2) ~ 3 meV
was already derived by Agostini, Benato, Detwiler, Menendez, and Vissani, Phys. Rev. C 104, L042501
(2021), arXiv:2107.09104, Eq. (2). Values here update that known result with December 2026 global-fit inputs.
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import DATA_DIR, arb_str, load_inputs, set_precision, write_json_deterministic

import flint
import mpmath
import sympy as sp

set_precision(80)


def masses_arb(m0: flint.arb, dm21: flint.arb, dm3_abs: flint.arb, is_NO: bool, dm3_is_32: bool = False):
    """Return (m1, m2, m3) in eV."""
    if is_NO:
        m1 = m0
        m2 = (m0 * m0 + dm21).sqrt()
        m3 = (m0 * m0 + dm3_abs).sqrt()
    else:
        m3 = m0
        if dm3_is_32:
            m2 = (m0 * m0 + dm3_abs).sqrt()
            m1 = (m0 * m0 + dm3_abs - dm21).sqrt()
        else:
            m1 = (m0 * m0 + dm3_abs).sqrt()
            m2 = (m0 * m0 + dm3_abs + dm21).sqrt()
    return m1, m2, m3


def mbb_minmax_arb(m0: flint.arb, s12_2: flint.arb, s13_2: flint.arb, dm21: flint.arb, dm3_abs: flint.arb, is_NO: bool, dm3_is_32: bool = False):
    c13_2 = flint.arb(1) - s13_2
    c12_2 = flint.arb(1) - s12_2
    m1, m2, m3 = masses_arb(m0, dm21, dm3_abs, is_NO, dm3_is_32)
    a1 = c13_2 * c12_2 * m1
    a2 = c13_2 * s12_2 * m2
    a3 = s13_2 * m3
    S = a1 + a2 + a3
    mx = max(a1, a2, a3, key=lambda x: float(x))
    mn_raw = flint.arb(2) * mx - S
    mn = mn_raw if float(mn_raw) > 0 else flint.arb(0)
    return mn, S, (m1, m2, m3)


def mbb_io_min_stationary_arb(s12_2: flint.arb, s13_2: flint.arb, dm21: flint.arb, dm32_abs: flint.arb) -> dict:
    """Updated 80-dps Arb evaluation of the known Agostini et al. (2021, PRC 104, L042501, Eq. 2) IO m_bb minimum.

    Evaluates m_bb^{min,IO}(m3) = c13^2*(c12^2*m1 - s12^2*m2) - s13^2*m3 at the unique stationary point
    m3* = |U_e3|^2 / (|U_e1|^2/m1 - |U_e2|^2/m2) > 0 (~3 meV).
    """
    c13_2 = flint.arb(1) - s13_2
    c12_2 = flint.arb(1) - s12_2

    def f(m3: flint.arb) -> flint.arb:
        m2 = (m3 * m3 + dm32_abs).sqrt()
        m1 = (m3 * m3 + dm32_abs - dm21).sqrt()
        return c13_2 * (c12_2 * m1 - s12_2 * m2) - s13_2 * m3

    def fp(m3: flint.arb) -> flint.arb:
        m2 = (m3 * m3 + dm32_abs).sqrt()
        m1 = (m3 * m3 + dm32_abs - dm21).sqrt()
        return c13_2 * m3 * (c12_2 / m1 - s12_2 / m2) - s13_2

    def fpp(m3: flint.arb) -> flint.arb:
        m2 = (m3 * m3 + dm32_abs).sqrt()
        m1 = (m3 * m3 + dm32_abs - dm21).sqrt()
        dm1 = (dm32_abs - dm21) / (m1 ** 3)
        dm2 = dm32_abs / (m2 ** 3)
        return c13_2 * (c12_2 * dm1 - s12_2 * dm2)

    # Derivative at m3 = 0 is exactly -s13^2 < 0!
    fp0 = fp(flint.arb(0))
    assert abs(fp0 + s13_2) < flint.arb("1e-75")
    f0 = f(flint.arb(0))

    # Bisection for exact stationary point fp(m3*) = 0 on [0, 0.02] eV
    lo = flint.arb(0)
    hi = flint.arb("0.02")
    assert float(fp(lo)) < 0 and float(fp(hi)) > 0
    for _ in range(260):
        mid = (lo + hi) * flint.arb("0.5")
        if float(fp(mid)) < 0:
            lo = mid
        else:
            hi = mid
    m3_star = (lo + hi) * flint.arb("0.5")
    f_star = f(m3_star)
    fpp_star = fpp(m3_star)
    m2_star = (m3_star * m3_star + dm32_abs).sqrt()
    m1_star = (m3_star * m3_star + dm32_abs - dm21).sqrt()
    ue1_2 = c13_2 * c12_2
    ue2_2 = c13_2 * s12_2
    ue3_2 = s13_2
    agostini_rhs = ue3_2 / (ue1_2 / m1_star - ue2_2 / m2_star)
    agostini_res = abs(m3_star - agostini_rhs)
    assert float(agostini_res) < 1e-70
    assert float(fpp_star) > 0 and float(f_star) < float(f0)
    assert float(abs(fp(m3_star))) < 1e-70
    return {
        "prior_result_citation": "Agostini, Benato, Detwiler, Menendez, and Vissani, Phys. Rev. C 104, L042501 (2021), arXiv:2107.09104, Eq. (2)",
        "fp_at_m3_0": arb_str(fp0, 14),
        "mbb_IO_min_at_m3_0_meV": arb_str(f0 * flint.arb("1e3"), 16),
        "m3_star_meV": arb_str(m3_star * flint.arb("1e3"), 16),
        "mbb_IO_min_at_m3_star_meV": arb_str(f_star * flint.arb("1e3"), 16),
        "dip_meV": arb_str((f0 - f_star) * flint.arb("1e3"), 14),
        "fpp_at_m3_star_eV_inv": arb_str(fpp_star, 12),
        "agostini_2021_fixed_point_residual_eV": f"{float(agostini_res):.3e}",
    }


def no_funnel_roots_arb(s12_2: flint.arb, s13_2: flint.arb, dm21: flint.arb, dm31_abs: flint.arb) -> dict:
    """Solve exact NO cancellation funnel boundaries a1 = a2 + a3 (lower) and a2 = a1 + a3 (upper)."""
    c13_2 = flint.arb(1) - s13_2
    c12_2 = flint.arb(1) - s12_2

    def g_low(m1: flint.arb) -> flint.arb:
        # a1 - a2 - a3 = 0
        m2 = (m1 * m1 + dm21).sqrt()
        m3 = (m1 * m1 + dm31_abs).sqrt()
        return c13_2 * c12_2 * m1 - c13_2 * s12_2 * m2 - s13_2 * m3

    def g_high(m1: flint.arb) -> flint.arb:
        # a2 - a1 - a3 = 0  (Wait: for high m1, a1 > a2 + a3! Check sign!)
        # Actually at m1 = 0: a1 = 0, a2 = c13^2 s12^2 sqrt(dm21) ~ 2.55 meV, a3 = s13^2 sqrt(dm31) ~ 1.12 meV => a2 > a1 + a3!
        # As m1 increases, c12^2 > s12^2, so a1 overtakes a2+a3! Thus:
        #   lower root: a2 = a1 + a3 (g_high = 0)
        #   upper root: a1 = a2 + a3 (g_low = 0)
        m2 = (m1 * m1 + dm21).sqrt()
        m3 = (m1 * m1 + dm31_abs).sqrt()
        return c13_2 * s12_2 * m2 - c13_2 * c12_2 * m1 - s13_2 * m3

    def bisect(fn, a: float, b: float):
        lo, hi = flint.arb(str(a)), flint.arb(str(b))
        flo, fhi = float(fn(lo)), float(fn(hi))
        assert flo * fhi < 0, f"bad bracket ({a},{b}): {flo}, {fhi}"
        for _ in range(260):
            mid = (lo + hi) * flint.arb("0.5")
            if float(fn(mid)) * flo > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) * flint.arb("0.5")

    m1_low = bisect(g_high, 0.0, 0.01)
    m1_high = bisect(g_low, 0.002, 0.03)
    return {
        "m1_funnel_low_meV": arb_str(m1_low * flint.arb("1e3"), 14),
        "m1_funnel_high_meV": arb_str(m1_high * flint.arb("1e3"), 14),
        "check_low_res": f"{float(abs(g_high(m1_low))):.3e}",
        "check_high_res": f"{float(abs(g_low(m1_high))):.3e}",
    }


def mbb_separation_root_arb(s12_2: flint.arb, s13_2: flint.arb, dm21: flint.arb, dm31_no: flint.arb, dm32_io: flint.arb) -> dict:
    """Solve m_bb^{max,NO}(m0) = m_bb^{min,IO}(m0) for lightest-mass ordering separation threshold."""
    def diff(m0: flint.arb) -> flint.arb:
        _, max_no, _ = mbb_minmax_arb(m0, s12_2, s13_2, dm21, dm31_no, True, False)
        min_io, _, _ = mbb_minmax_arb(m0, s12_2, s13_2, dm21, dm32_io, False, True)
        return max_no - min_io

    lo, hi = flint.arb("0.0"), flint.arb("0.05")
    assert float(diff(lo)) < 0 and float(diff(hi)) > 0
    for _ in range(260):
        mid = (lo + hi) * flint.arb("0.5")
        if float(diff(mid)) < 0:
            lo = mid
        else:
            hi = mid
    m0_sep = (lo + hi) * flint.arb("0.5")
    _, mbb_sep, (m1, m2, m3) = mbb_minmax_arb(m0_sep, s12_2, s13_2, dm21, dm31_no, True, False)
    return {
        "m0_sep_meV": arb_str(m0_sep * flint.arb("1e3"), 14),
        "mbb_at_sep_meV": arb_str(mbb_sep * flint.arb("1e3"), 14),
        "sum_mnu_NO_at_sep_meV": arb_str((m1 + m2 + m3) * flint.arb("1e3"), 14),
    }


def box_interval_floor(fit_d: dict, is_NO: bool, key_dm3: str, dm3_is_32: bool) -> dict:
    """Compute exact 3-sigma box Arb interval bounds on Sigma_min, m_beta_min, m_bb_min(0), m_bb_max(0)."""
    def mk_iv(entry, scale=1.0):
        if isinstance(entry, list):
            lo, hi = entry[3] * scale, entry[4] * scale
        else:
            lo = hi = entry * scale
        return flint.arb(str(0.5 * (lo + hi)), str(0.5 * abs(hi - lo)))

    d = fit_d["NO"] if is_NO else fit_d["IO"]
    s12 = mk_iv(d["sin2_th12"])
    s13 = mk_iv(d["sin2_th13"])
    dm21 = mk_iv(d["dm2_21_e5"], 1e-5)
    dm3_raw = d[key_dm3]
    if isinstance(dm3_raw, list):
        lo3, hi3 = abs(dm3_raw[3]) * 1e-3, abs(dm3_raw[4]) * 1e-3
        if lo3 > hi3:
            lo3, hi3 = hi3, lo3
        dm3 = flint.arb(str(0.5 * (lo3 + hi3)), str(0.5 * (hi3 - lo3)))
    else:
        dm3 = flint.arb(str(abs(dm3_raw) * 1e-3))

    m1, m2, m3 = masses_arb(flint.arb(0), dm21, dm3, is_NO, dm3_is_32)
    sig_min = (m1 + m2 + m3) * flint.arb("1e3")
    c13_2 = flint.arb(1) - s13
    c12_2 = flint.arb(1) - s12
    mb_min = (c13_2 * c12_2 * m1 * m1 + c13_2 * s12 * m2 * m2 + s13 * m3 * m3).sqrt() * flint.arb("1e3")
    mn_bb, mx_bb, _ = mbb_minmax_arb(flint.arb(0), s12, s13, dm21, dm3, is_NO, dm3_is_32)
    return {
        "Sigma_min_3sig_meV": [round(float(sig_min.lower()), 4), round(float(sig_min.upper()), 4)],
        "m_beta_min_3sig_meV": [round(float(mb_min.lower()), 4), round(float(mb_min.upper()), 4)],
        "m_bb_min_0_3sig_meV": [round(float((mn_bb * 1000).lower()), 4), round(float((mn_bb * 1000).upper()), 4)],
        "m_bb_max_0_3sig_meV": [round(float((mx_bb * 1000).lower()), 4), round(float((mx_bb * 1000).upper()), 4)],
    }


def desi_dr2_truncated_normal_tension(sig95_eV: float, sig_min_NO_eV: float, sig_min_IO_eV: float) -> list:
    """Given a flat-prior truncated-normal (Sigma >= 0) 95% CL upper bound sig95_eV,
    solve for sigma_Sigma(mu_hat) and compute exact Bayesian ordering Bayes factor & dchi2_IO_NO."""
    def phi_sf(z):
        return mpmath.mpf("0.5") * mpmath.erfc(z / mpmath.sqrt(2))

    s95 = mpmath.mpf(str(sig95_eV))
    sNO = mpmath.mpf(str(sig_min_NO_eV))
    sIO = mpmath.mpf(str(sig_min_IO_eV))
    rows = []
    for mu_f in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04):
        mu = mpmath.mpf(str(mu_f))
        if mu_f >= sig95_eV:
            continue

        # Truncated normal condition: P(S <= s95 | S >= 0) = 0.95
        # => phi_sf(s95; mu, s) / phi_sf(0; mu, s) = 0.05
        def residual(log_s):
            s = mpmath.exp(log_s)
            num = phi_sf((s95 - mu) / s)
            den = phi_sf((0 - mu) / s)
            return num / den - mpmath.mpf("0.05")

        # Bracket log_s
        lo, hi = mpmath.log(mpmath.mpf("0.005")), mpmath.log(mpmath.mpf("0.5"))
        if float(residual(lo)) * float(residual(hi)) > 0:
            continue
        for _ in range(120):
            mid = (lo + hi) / 2
            if float(residual(mid)) * float(residual(lo)) > 0:
                lo = mid
            else:
                hi = mid
        sig = mpmath.exp((lo + hi) / 2)
        # Exact dchi2 between IO and NO at their physical oscillation floors
        dchi2_floors = ((sIO - mu) / sig) ** 2 - ((sNO - mu) / sig) ** 2
        # Exact Bayesian odds under uniform Sigma >= Sigma_min (improper flat prior, ratio of tails!)
        tail_no = phi_sf((sNO - mu) / sig)
        tail_io = phi_sf((sIO - mu) / sig)
        bf_no_io = tail_no / tail_io
        rows.append({
            "mu_hat_eV": mu_f,
            "sigma_Sigma_eV": round(float(sig), 5),
            "dchi2_IO_NO_at_floors": round(float(dchi2_floors), 4),
            "tail_BF_NO_IO": round(float(bf_no_io), 4),
            "two_ln_BF": round(float(2 * mpmath.log(bf_no_io)), 4),
            "Z_equiv_2lnBF": round(float(mpmath.sqrt(max(mpmath.mpf(0), 2 * mpmath.log(bf_no_io)))), 4),
        })
    return rows


def main() -> None:
    inp = load_inputs()
    gf = inp["global_fits_dec2026"]

    # SymPy verification of derivative sign at m3 = 0
    m3, dm32, dm21, s12s, s13s = sp.symbols("m3 dm32 dm21 s12s s13s", positive=True)
    f_io = (1 - s13s) * ((1 - s12s) * sp.sqrt(m3**2 + dm32 - dm21) - s12s * sp.sqrt(m3**2 + dm32)) - s13s * m3
    df0 = sp.simplify(sp.diff(f_io, m3).subs(m3, 0))
    assert sp.simplify(df0 + s13s) == 0

    fit_specs = [
        ("nufit7_ic23", "dm2_3l_e3", True),
        ("nufit7_atm_tbl", "dm2_3l_e3", True),
        ("bari_dec2026", "dm2_31_abs_e3", False),
        ("valencia_dec2026", "dm2_31_abs_e3", False),
        ("huang_nath_2022_baseline", "dm2_31_abs_e3", False),
    ]
    summary = {}
    for name, key_no, io_is_32 in fit_specs:
        fd = gf[name]
        key_io = key_no if name != "huang_nath_2022_baseline" else "dm2_32_abs_e3"
        if name == "huang_nath_2022_baseline":
            io_is_32 = True

        def get_bf(side, k, sc=1.0):
            v = fd[side][k]
            return flint.arb(str(abs(v[0] if isinstance(v, list) else v) * sc))

        s12_no, s13_no, dm21_no, dm3_no = get_bf("NO", "sin2_th12"), get_bf("NO", "sin2_th13"), get_bf("NO", "dm2_21_e5", 1e-5), get_bf("NO", key_no, 1e-3)
        s12_io, s13_io, dm21_io, dm3_io = get_bf("IO", "sin2_th12"), get_bf("IO", "sin2_th13"), get_bf("IO", "dm2_21_e5", 1e-5), get_bf("IO", key_io, 1e-3)
        dm32_io = dm3_io if io_is_32 else (dm3_io + dm21_io)

        m1n, m2n, m3n = masses_arb(flint.arb(0), dm21_no, dm3_no, True, False)
        m1i, m2i, m3i = masses_arb(flint.arb(0), dm21_io, dm3_io, False, io_is_32)
        sig_no = (m1n + m2n + m3n) * flint.arb("1e3")
        sig_io = (m1i + m2i + m3i) * flint.arb("1e3")
        mb_no = ((1 - s13_no) * (1 - s12_no) * m1n**2 + (1 - s13_no) * s12_no * m2n**2 + s13_no * m3n**2).sqrt() * 1000
        mb_io = ((1 - s13_io) * (1 - s12_io) * m1i**2 + (1 - s13_io) * s12_io * m2i**2 + s13_io * m3i**2).sqrt() * 1000
        mn_bb_no, mx_bb_no, _ = mbb_minmax_arb(flint.arb(0), s12_no, s13_no, dm21_no, dm3_no, True, False)
        io_dip = mbb_io_min_stationary_arb(s12_io, s13_io, dm21_io, dm32_io)
        _, mx_bb_io, _ = mbb_minmax_arb(flint.arb(0), s12_io, s13_io, dm21_io, dm3_io, False, io_is_32)
        funnel = no_funnel_roots_arb(s12_no, s13_no, dm21_no, dm3_no)
        sep = mbb_separation_root_arb(s12_no, s13_no, dm21_no, dm3_no, dm32_io)

        rec = {
            "source": fd["source"],
            "Sigma_min_NO_meV": arb_str(sig_no, 14),
            "Sigma_min_IO_meV": arb_str(sig_io, 14),
            "Delta_Sigma_min_meV": arb_str(sig_io - sig_no, 14),
            "m_beta_min_NO_meV": arb_str(mb_no, 14),
            "m_beta_min_IO_meV": arb_str(mb_io, 14),
            "m_bb_NO_at_0_meV": [arb_str(mn_bb_no * 1000, 14), arb_str(mx_bb_no * 1000, 14)],
            "m_bb_IO_max_at_0_meV": arb_str(mx_bb_io * 1000, 14),
            "io_finite_m3_minimum": io_dip,
            "no_cancellation_funnel": funnel,
            "ordering_separation_threshold": sep,
        }
        if name != "huang_nath_2022_baseline":
            rec["box_3sig_NO"] = box_interval_floor(fd, True, key_no, False)
            rec["box_3sig_IO"] = box_interval_floor(fd, False, key_io, io_is_32)
        summary[name] = rec

    # DESI DR2 cosmological ordering tension map anchored to NuFIT 7.0 ATM-tables floors
    nf7 = summary["nufit7_atm_tbl"]
    sNO_eV = float(nf7["Sigma_min_NO_meV"]) * 1e-3
    sIO_eV = float(nf7["Sigma_min_IO_meV"]) * 1e-3
    ms = inp["mass_scale_bounds"]
    desi_lcdm = desi_dr2_truncated_normal_tension(ms["desi_dr2_2503_14738"]["lcdm_95_eV"], sNO_eV, sIO_eV)
    desi_w0wa = desi_dr2_truncated_normal_tension(ms["desi_dr2_2503_14738"]["w0wacdm_95_eV"], sNO_eV, sIO_eV)

    # Shift of IO floor from pre-JUNO Huang-Nath (2022) baseline to Dec 2026 global fits
    hn_io0 = float(summary["huang_nath_2022_baseline"]["io_finite_m3_minimum"]["mbb_IO_min_at_m3_0_meV"])
    nf7_io0 = float(summary["nufit7_atm_tbl"]["io_finite_m3_minimum"]["mbb_IO_min_at_m3_0_meV"])
    bari_io0 = float(summary["bari_dec2026"]["io_finite_m3_minimum"]["mbb_IO_min_at_m3_0_meV"])
    val_io0 = float(summary["valencia_dec2026"]["io_finite_m3_minimum"]["mbb_IO_min_at_m3_0_meV"])

    # KamLAND-Zen 800 & KATRIN ratio vs IO floor
    klz = ms["kamland_zen_800_2406_11438"]
    kat = ms["katrin_2406_13516"]
    nf7_iostar = float(summary["nufit7_atm_tbl"]["io_finite_m3_minimum"]["mbb_IO_min_at_m3_star_meV"])

    out = {
        "theorem": "T4_absolute_mass_scale_floors_agostini_2021_update_and_desi_dr2_tension",
        "precision_dps": 80,
        "agostini_2021_prior_result": {
            "citation": "M. Agostini, G. Benato, J. A. Detwiler, J. Menendez, and F. Vissani, Phys. Rev. C 104, L042501 (2021), arXiv:2107.09104, Eqs. (2)-(3)",
            "doi": "10.1103/PhysRevC.104.L042501",
            "formula": "m_3 = |U_e3|^2 / (|U_e1|^2/m_1 - |U_e2|^2/m_2) approx 3 meV",
            "pdg_2021_mbb_min_IO_meV": [18.4, 1.3],
            "nufit_2021_mbb_min_IO_meV": [18.6, 1.2],
            "status_note": "Values below update the known Agostini et al. (2021) minimum with newer Dec 2026 global-fit inputs; not claimed as a new theorem.",
        },
        "sympy_df_io_dm3_at_0": str(df0),
        "global_fit_floors": summary,
        "io_floor_shift_vs_2022_meV": {
            "huang_nath_2022": round(hn_io0, 5),
            "nufit7_atm_tbl": round(nf7_io0, 5),
            "bari_dec2026": round(bari_io0, 5),
            "valencia_dec2026": round(val_io0, 5),
            "nufit7_minus_2022": round(nf7_io0 - hn_io0, 5),
            "bari_minus_2022": round(bari_io0 - hn_io0, 5),
            "valencia_minus_2022": round(val_io0 - hn_io0, 5),
        },
        "desi_dr2_2503_14738_tension": {
            "Sigma_min_NO_eV": sNO_eV,
            "Sigma_min_IO_eV": sIO_eV,
            "lcdm_95_eV": ms["desi_dr2_2503_14738"]["lcdm_95_eV"],
            "lcdm_truncated_normal_scan": desi_lcdm,
            "w0wacdm_95_eV": ms["desi_dr2_2503_14738"]["w0wacdm_95_eV"],
            "w0wacdm_truncated_normal_scan": desi_w0wa,
        },
        "experimental_benchmarks": {
            "katrin_m_beta_90_eV": kat["m_beta_90_eV"],
            "katrin_ratio_to_IO_floor": round(kat["m_beta_90_eV"] / (float(nf7["m_beta_min_IO_meV"]) * 1e-3), 3),
            "katrin_ratio_to_NO_floor": round(kat["m_beta_90_eV"] / (float(nf7["m_beta_min_NO_meV"]) * 1e-3), 3),
            "klz800_m_bb_range_meV": [klz["m_bb_low_meV"], klz["m_bb_high_meV"]],
            "klz800_best_ratio_to_IO_global_min": round(klz["m_bb_low_meV"] / nf7_iostar, 3),
            "klz800_t_half_needed_from_low_NME_to_reach_IO_min_yr": round(klz["t_half_90_yr"] * (klz["m_bb_low_meV"] / nf7_iostar) ** 2 / 1e27, 4),
        },
    }
    write_json_deterministic(DATA_DIR / "results_t4.json", out)
    print(
        f"T4 PASS: NuFIT7 S_NO={float(nf7['Sigma_min_NO_meV']):.3f} meV, S_IO={float(nf7['Sigma_min_IO_meV']):.3f} meV, "
        f"IO mbb(0)={nf7_io0:.4f} meV, updated Agostini-2021 IO min at m3*={float(nf7['io_finite_m3_minimum']['m3_star_meV']):.3f} meV "
        f"-> {nf7_iostar:.4f} meV (dip={float(nf7['io_finite_m3_minimum']['dip_meV']):.4f} meV), "
        f"DESI mu=0 sig={desi_lcdm[3]['sigma_Sigma_eV']:.4f} eV, dchi2={desi_lcdm[3]['dchi2_IO_NO_at_floors']:.2f}"
    )


if __name__ == "__main__":
    main()
