# Certified Partial Result for PC-155: Ordering of the Three Neutrino Masses

## Scope and Status

Problem **PC-155** (`PC-000155`) asks for the sign of $\Delta m^2_{31} = m_3^2 - m_1^2$ (normal ordering NO: $\Delta m^2_{31} > 0$; inverted ordering IO: $\Delta m^2_{31} < 0$). That discrete physical sign remains **open** and requires further experimental data: three independent December 2026 global analyses (`arXiv:2612.18488v1`, `arXiv:2612.27390v1`, `arXiv:2612.34662v1`) yield $\Delta\chi^2_{\mathrm{IO}-\mathrm{NO}} \in [5.0,\,15.21]$ depending critically on which atmospheric neutrino datasets are included, while internal tensions above $2.8\sigma$ persist (notably KM3NeT/ORCA versus reactors in NuFIT 7.0 Table 4, $\chi^2_{\mathrm{PG}}(\mathrm{NO}) = 8.3$).

This submission establishes **certified analytical and numerical results across five modules** (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb, `mpmath 1.4.1`), an independent zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check, and a **15-check dynamic primary-source printed-PDF audit** spanning 30 arXiv-verified papers (including all three problem-card sources: `hep-ph/0112074v2`, `2206.06688v2`, and `2609.37895v2`, plus Agostini et al. 2021 `2107.09104`). It does **not** repeat the NuFIT 7.0 `R+Accel-DIS` intercept recalibration in open submission `#11418`, does **not** introduce hand-entered global $T_0$ assumptions, and does **not** extrapolate JUNO's 207.2-day systematic covariance matrix as a fixed fraction over future decades.

---

## Theorem 1 — Exact 3-Flavor Vacuum/Matter Algebra, Sum Rules, and Duality Breaking

**Implementation:** `scripts/prove_theorem_1.py`, `data/results_t1.json`.

### 1.1 Exact Vacuum $\bar\nu_e$ Disappearance Phasor and Petcov–Piai Phase

Define $\Delta_{ij} = \Delta m^2_{ij} L / (4E)$ and $\Delta_{ee} = c_{12}^2 \Delta_{31} + s_{12}^2 \Delta_{32} = \Delta_{31} - s_{12}^2 \Delta_{21}$. Writing the fast-oscillation sum as

$$c_{12}^2 \sin^2 \Delta_{31} + s_{12}^2 \sin^2 \Delta_{32} = \frac{1}{2}\left[1 - \mathrm{Re}\,\mathcal{P}\,\cos(2\Delta_{ee}) + \mathrm{Im}\,\mathcal{P}\,\sin(2\Delta_{ee})\right]$$

with $\mathcal{P} = c_{12}^2 e^{2i s_{12}^2 \Delta_{21}} + s_{12}^2 e^{-2i c_{12}^2 \Delta_{21}}$, SymPy certifies identically (`0` residual):

$$|\mathcal{P}|^2 = 1 - \sin^2(2\theta_{12})\sin^2\Delta_{21}.$$

Expanding the Petcov–Piai (`hep-ph/0112074v2`) interference phase $\phi = \arg\mathcal{P}$ yields vanishing linear, quadratic, and quartic terms:

$$\phi(\Delta_{21}) = \frac{1}{3}\sin^2(2\theta_{12})\cos(2\theta_{12})\,\Delta_{21}^3 - \frac{1}{15}\sin^2(2\theta_{12})\cos(2\theta_{12})\bigl(1 - 3\sin^2(2\theta_{12})\bigr)\,\Delta_{21}^5 + \mathcal{O}(\Delta_{21}^7).$$

At NuFIT 7.0 `ATM-tables` NO inputs ($\sin^2\theta_{12}=0.3038$, $\Delta m^2_{21}=7.449\times 10^{-5}\,\mathrm{eV}^2$) and $L=52.5\,\mathrm{km}$, $E=4.0\,\mathrm{MeV}$ ($\Delta_{21} = 1.23862...$ rad), 80-dps Arb gives $\phi = 0.3636593182\,\mathrm{rad}$ (C++17 relative agreement $1.07\times 10^{-15}$).

### 1.2 Exact $\mathcal{O}(s_{13}^2)$ Term in $a_{\mu\mu}$ and Disappearance Sum Rule

Crediting Nunokawa, Parke & Zukanovich Funchal (`hep-ph/0503283`, *Phys. Rev. D* **72**, 013009) and Parke & Zukanovich Funchal (`2404.08733`, *Phys. Rev. D* **111**, 013008, Eqs. 4–9), define $a_{ee} = |U_{e1}|^2 / (|U_{e1}|^2 + |U_{e2}|^2) = c_{12}^2$ and $a_{\mu\mu} = |U_{\mu 1}|^2 / (|U_{\mu 1}|^2 + |U_{\mu 2}|^2)$. SymPy expands $a_{\mu\mu}$ exactly to $\mathcal{O}(s_{13}^2)$:

$$a_{\mu\mu} = s_{12}^2 + \sin(2\theta_{12})\tan\theta_{23}\cos\delta_{\mathrm{CP}}\,s_{13} + (c_{12}^2 - s_{12}^2)\tan^2\theta_{23}\,s_{13}^2 + \mathcal{O}(s_{13}^3).$$

The $\mathcal{O}(s_{13}^2)$ correction is **strictly independent of $\delta_{\mathrm{CP}}$** and shifts $\Delta m^2_{\mu\mu}$ by $+0.6036\times 10^{-6}\,\mathrm{eV}^2$ per ordering ($+1.2072\times 10^{-6}\,\mathrm{eV}^2$ in the NO–IO mapping omitted from the leading $\mathcal{O}(s_{13})$ relation printed in `arXiv:2609.37895v2` p. 10). The short-baseline NO–IO gap $2\cos(2\theta_{12})\Delta m^2_{21}$ equals $58.460\times 10^{-6}\,\mathrm{eV}^2$ (with $\cos\delta_{\mathrm{CP}}$ modulation amplitude $10.427\times 10^{-6}\,\mathrm{eV}^2$).

### 1.3 Exact Cardano 3-Flavor Matter Eigenvalues, MSW Resonances, and Duality Breaking

Using Cardano's trigonometric cubic formula on the 3-flavor constant-matter Hamiltonian $H = \frac{1}{2E} U\,\mathrm{diag}(0, \Delta m^2_{21}, \Delta m^2_{31})\,U^\dagger + \mathrm{diag}(V_{CC}, 0, 0)$ in 80-dps Arb:

- Maximum Vieta invariant residual across all 5 benchmarks (T2K, NOvA, DUNE, mantle 6.5 GeV, core 3.0 GeV): **`1.53e-80`**.
- Exact antiunitary duality $P(\nu_\alpha\to\nu_\beta; \Delta m^2_{31}, \Delta m^2_{21}, \delta, V) = P(\bar\nu_\alpha\to\bar\nu_\beta; -\Delta m^2_{31}, -\Delta m^2_{21}, -\delta, -V)$: maximum residual **`1.09e-79`**.
- Physical breaking when solar-fixed $\Delta m^2_{21} > 0$ retains its sign reaches **`0.03169`** in $P_{\mu e}$ at mantle $6.5\,\mathrm{GeV}$ ($L=10000\,\mathrm{km}$).
- Exact MSW resonance energies $E_{\mathrm{res}}^{(13)}$ ($E_{\mathrm{res}}^{(12)}$): crust $2.84\,\mathrm{g/cm^3}$ gives `11.077 GeV` (`139.61 MeV`); mantle $4.5\,\mathrm{g/cm^3}$ gives `6.991 GeV` (`88.11 MeV`); core $11.5\,\mathrm{g/cm^3}$ gives `2.900 GeV` (`36.55 MeV`).
- Exact 1st-minimum $\nu_\mu$ matter shift at $\delta_{\mathrm{CP}} = 211^\circ$: T2K `-0.236e-6 eV^2` (`-0.0096%`), NOvA `-1.306e-6 eV^2` (`-0.0534%`), DUNE `-2.938e-6 eV^2` (`-0.1201%`).

---

## Theorem 2 — Prior-Free External Splitting Synthesis & Energy-Scale Breakdown Bounds

**Implementation:** `scripts/prove_theorem_2.py`, `data/results_t2.json`.

We analyze the 7-experiment effective splitting dataset from Li & Liu (`arXiv:2612.31365v1`, 21 Dec 2026, Table I) using **exact Eq. (3)** directly from the published NO and IO columns:

$$|\Delta m^2_{\mathrm{eff},i}| = \frac{|\Delta m^2_{31}|_{i,\mathrm{NO}} + |\Delta m^2_{31}|_{i,\mathrm{IO}}}{2}, \qquad c_{x,i} \equiv -(1 - a_i)\Delta m^2_{21} = -\frac{|\Delta m^2_{31}|_{i,\mathrm{NO}} - |\Delta m^2_{31}|_{i,\mathrm{IO}}}{2},$$

under the linear model $|\Delta m^2_{\mathrm{eff},i}| = y + c_{x,i} x$, where $y = |\Delta m^2_{31}|$ and $x = (|\Delta m^2_{31}| - |\Delta m^2_{32}|)/\Delta m^2_{21}$ ($x=+1$ NO, $x=-1$ IO). By Eq. (3), **$\Delta m^2_{21}$ cancels identically** (verified to `0.000e+00` across $\Delta m^2_{21} \in \{7.388, 7.449, 7.500, 7.600\}\times 10^{-5}\,\mathrm{eV}^2$ in 80-dps Arb), and the constrained fits at $x=\pm 1$ match the direct NO- and IO-column weighted means identically (residual `< 1e-70`). Exact 80-dps WLS satisfies $\Delta\chi^2_{\mathrm{IO}-\mathrm{NO}} = 4\hat{x}/\sigma_x^2$ (residual `< 1e-70`).

| Configuration (parameterization) | $\Delta m^2_{21}$ [$10^{-5}\,\mathrm{eV}^2$] | $\hat{x} \pm \sigma_x$ | $\Delta\chi^2_{\mathrm{IO}-\mathrm{NO}}$ | $\sqrt{\Delta\chi^2}$ |
|---|---:|---:|---:|---:|
| **4-exp (JUNO+DYB + accel), exact Eq. (3)** | **independent** | **$+0.765 \pm 1.048$** | **2.785** | **1.669** |
| **7-exp (+IC_DC, ORCA6, SK), exact Eq. (3)** | **independent** | **$+1.274 \pm 0.854$** | **6.987** | **2.643** |
| **6-exp (no JUNO), exact Eq. (3)** | **independent** | **$+1.567 \pm 3.288$** | **0.580** | **0.761** |
| 7-exp, exact $(NO-IO)/2$ + printed `eff` col | independent | $+1.286 \pm 0.854$ | 7.050 | 2.655 |
| 7-exp, asymmetric split-normal (NO/IO cols) | independent | — | **7.934** | 2.817 |
| 7-exp, Student-$t$ ($\nu=4$) robust, exact Eq. (3) | independent | — | 6.209 | 2.492 |
| *Diagnostic:* 7-exp, rounded 2-dec $a_i$ (rounding effect) | 7.388 (JUNO) | $+1.310 \pm 0.869$ | 6.934 | 2.633 |
| *Diagnostic:* 7-exp, rounded 2-dec $a_i$ (rounding effect) | 7.449 (NuFIT 7.0) | $+1.299 \pm 0.862$ | 6.991 | 2.644 |
| *Diagnostic:* 7-exp, rounded 2-dec $a_i$ (rounding effect) | 7.600 (PDG) | $+1.273 \pm 0.845$ | 7.133 | 2.671 |

The exact Eq. (3) fit gives $z_{\mathrm{NO}} = 0.321\sigma$ (matching Li & Liu's printed `0.32σ`) and $z_{\mathrm{IO}} = 2.663\sigma$ (vs `2.69σ`), with NO/IO column fits `y_NO = 2.50356 ± 0.01774` ($\chi^2 = 3.3285$) and `y_IO = 2.43358 ± 0.01774` ($\chi^2 = 10.3155$), and free-fit PDG scale factor $S = \sqrt{\chi^2_{\min}/5} = 0.8032$. Asymmetric NO/IO split-normal errors yield `y_NO = 2.5030` ($\chi^2 = 3.7050$), `y_IO = 2.4328` ($\chi^2 = 11.6392$), and $\Delta\chi^2 = 7.9343$, explaining the $\approx 0.95\,\chi^2$-unit gap between exact Eq. (3) symmetrized WLS (`6.987`) and Li & Liu's printed `7.96` (`3.71` / `11.67`). Any apparent $\Delta m^2_{21}$ variation seen when plugging in the two-decimal printed $a_i$ column is purely a **rounding effect** (all seven printed $a_i$ entries round from Eq. (3) at $\Delta m^2_{21}=7.50\times 10^{-5}\,\mathrm{eV}^2$, while evaluating rounded $a_i$ at $7.60\times 10^{-5}\,\mathrm{eV}^2$ happens to reproduce their rounded `1.27 ± 0.84`). The 3-decimal rounding of the printed $|\Delta m^2_{\mathrm{eff},i}|$ column shifts $\Delta\chi^2$ by `+0.063` (`6.987 → 7.050`).

### Exact Sherman–Morrison $\nu_\mu$ Energy-Scale Breakdown Theorem

Under a single multiplicative shift $|\Delta m^2_{\mathrm{eff},k}| \to (1 + \varepsilon_k) |\Delta m^2_{\mathrm{eff},k}|$ at fixed slope $c_{x,k} = -(NO_k - IO_k)/2$, exact linearity gives

$$\Delta\chi^2(\varepsilon_k) = \Delta\chi^2_0 + S_k \varepsilon_k, \qquad S_k = 4\bigl(c_{x,k} - \bar{c}_x\bigr) w_k y_k,$$

with zero determinant inversion error (verified against full 80-dps refits to `< 1e-74`):

| Experiment $k$ | Weight | $S_k$ per $+1\%$ bias | $\varepsilon_k$ to $\Delta\chi^2=4$ ($2\sigma$) | $\varepsilon_k$ to flip ($\Delta\chi^2=0$) | Leave-one-out $\Delta\chi^2$ |
|---|---:|---:|---:|---:|---:|
| JUNO+DYB | 46.54% | $+3.174$ | **`-0.941%`** | **`-2.201%`** | 0.580 (`-6.407`) |
| IceCube_DC | 14.24% | $-1.266$ | **`+2.360%`** | **`+5.520%`** | 3.400 (`-3.587`) |
| NOvA | 24.28% | $-1.213$ | **`+2.463%`** | **`+5.761%`** | 6.102 (`-0.885`) |
| T2K | 5.31% | $-0.343$ | $+8.709\%$ | $+20.372\%$ | 8.019 (`+1.032`) |
| MINOS+ | 4.92% | $-0.227$ | $+13.133\%$ | $+30.720\%$ | 6.557 (`-0.430`) |
| SuperK | 4.36% | $-0.034$ | $+88.305\%$ | $+206.558\%$ | 6.942 (`-0.045`) |
| KM3NeT_ORCA6 | 0.36% | $-0.021$ | $+142.295\%$ | $+332.850\%$ | 6.645 (`-0.342`) |

Adding a common correlated energy-scale uncertainty $\sigma_E$ across all six $\nu_\mu$ experiments reduces external-only $\Delta\chi^2$ from `6.987` ($\sigma_E=0$) to `6.335` (`0.5%`), `5.007` (`1.0%`), `3.808` (`1.5%`), `2.954` (`2.0%`), and `1.995` (`3.0%`).

Across the three December 2026 full global fits, $\Delta\chi^2_{\mathrm{IO}-\mathrm{NO}}$ spans `10.21` units from NuFIT 7.0 `ATM-IC23` (`5.0`) through Valencia (`14.1`), NuFIT 7.0 `ATM-tables` (`14.2`), and Bari (`3.9σ`, $\approx 15.21$).

---

## Theorem 3 — Exact Binary Hypothesis-Testing Bounds, $\mathrm{CL}_s$ Limit, and Arcsine–Gaussian Convolution

**Implementation:** `scripts/prove_theorem_3.py`, `data/results_t3.json`.

In the simple Gaussian binary model $T | H_{\mathrm{NO}} \sim \mathcal{N}(+T_0, 4T_0)$, $T | H_{\mathrm{IO}} \sim \mathcal{N}(-T_0, 4T_0)$ (`1210.3651`, `1311.1822`):

1. **Minimax $p_{\mathrm{IO}}$ ceiling:** SymPy proves $\frac{d}{dT_0}\!\left(\frac{T_{\mathrm{obs}}+T_0}{2\sqrt{T_0}}\right) = \frac{T_0 - T_{\mathrm{obs}}}{4 T_0^{3/2}}$, so for any fixed $T_{\mathrm{obs}} > 0$:
   $$\sup_{T_0 > 0} p_{\mathrm{IO}}(T_{\mathrm{obs}}; T_0) = 1 - \Phi(\sqrt{T_{\mathrm{obs}}}), \qquad \inf_{T_0 > 0} Z_{\mathrm{1\text{-}sided}} = \sqrt{T_{\mathrm{obs}}},$$
   uniquely attained at $T_0^* = T_{\mathrm{obs}}$ (where $p_{\mathrm{NO}} = 1/2$ and $\mathrm{CL}_s = 2p_{\mathrm{IO}}$).
2. **Exact reversed $\mathrm{CL}_s$ monotonicity and Bayes-factor ceiling:** Because $\ln\phi(z_{\mathrm{IO}}) - \ln\phi(z_{\mathrm{NO}}) = -T_{\mathrm{obs}}/2$ identically (verified in SymPy), Mill's ratio yields $\lim_{T_0\to 0^+}\mathrm{CL}_s(T_{\mathrm{obs}}; T_0) = e^{-T_{\mathrm{obs}}/2} = \mathrm{BF}^{-1}$ while $\lim_{T_0\to\infty}\mathrm{CL}_s = 0$. Evaluated at 80 dps across $T_{\mathrm{obs}} \in \{1.0, 2.1, 4.86, 7.96, 14.2\}$, $\mathrm{CL}_s(T_{\mathrm{obs}}; T_0)$ is **strictly decreasing** in $T_0$ (at $T_{\mathrm{obs}}=4.86$: `0.08147` at $T_0=0.2$, `0.02749` at $T_0=4.86$, `0.00145` at $T_0=25$, bounded above by `exp(-2.43) = 0.08804`).
3. **Exact arcsine–Gaussian $\delta_{\mathrm{CP}}$ convolution:** Marginalizing uniform $\delta_{\mathrm{CP}} \in [0, 2\pi)$ induces an arcsine shift in $\Delta m^2_{\mu\mu}$ of amplitude $A = \sin(2\theta_{12}) s_{13} \tan\theta_{23} \Delta m^2_{21}$. Exact 256-node Gauss–Chebyshev quadrature (128 vs 256 convergence `< 1e-14`; C++17 agreement $1.31\times 10^{-15}$) at $T_0 = T_{\mathrm{obs}} = 4.86$ yields $p_{\mathrm{IO}} = 0.013197$ (vs pure Gaussian `0.013743`, 200k MC `0.013740 ± 0.000260`), $\mathrm{CL}_s = 0.026717$, and $2\ln\mathrm{BF} = 4.8600$.
4. **Landmark calibrations and median thresholds:**

| Dataset | $T_{\mathrm{obs}}$ | Minimax $Z_{\mathrm{1s}}$ | $\sup_{T_0} p_{\mathrm{IO}}$ | $\mathrm{CL}_s(T_0=T_{\mathrm{obs}})$ | $\sup_{T_0}\mathrm{CL}_s = e^{-T/2}$ | Simple BF | SBB $B_{\mathrm{NO/IO}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NuFIT 7.0 no-ATM | 2.10 | 1.449 | 0.07365 | 0.14730 | 0.34994 | 2.86 | 1.91 |
| JUNO+DYB+LBL | 4.86 | 2.205 | 0.01374 | 0.02749 | 0.08804 | 11.36 | 6.24 |
| NuFIT 7.0 ATM-IC23 | 5.00 | 2.236 | 0.01267 | 0.02535 | 0.08208 | 12.18 | 6.65 |
| Li–Liu 7-exp external | 7.96 | 2.821 | 0.00239 | 0.00478 | 0.01869 | 53.52 | 25.49 |
| Valencia Dec 2026 | 14.10 | 3.755 | 0.00009 | 0.00017 | 0.00087 | 1152.9 | 453.8 |
| NuFIT 7.0 ATM-tables | 14.20 | 3.768 | 0.00008 | 0.00016 | 0.00083 | 1212.0 | 475.9 |
| Bari Dec 2026 ALL | 15.21 | 3.900 | 0.00005 | 0.00010 | 0.00050 | 2008.2 | 769.3 |

Achieving a median $3\sigma$ ($5\sigma$) rejection requires $T_0 = 9.0$ ($25.0$) for 1-sided $p_{\mathrm{IO}}$ and $T_0 = 10.2730$ ($26.3376$) for $\mathrm{CL}_s$ (= 2-sided $p_{\mathrm{IO}}$).

---

## Module 4 (Theorem 4) — Absolute Mass-Scale Floors, Updated Agostini et al. (2021) IO $m_{\beta\beta}$ Minimum, and DESI DR2 Tension

**Implementation:** `scripts/prove_theorem_4.py`, `data/results_t4.json`.

All values are evaluated in 80-dps `python-flint` Arb. The inverted-ordering $m_{\beta\beta}$ minimum at finite $m_3$ is **not** claimed as a new theorem: it was already derived by M. Agostini, G. Benato, J. A. Detwiler, J. Menéndez, and F. Vissani, *Phys. Rev. C* **104**, L042501 (2021) (`arXiv:2107.09104`, Eqs. 2–3, DOI `10.1103/PhysRevC.104.L042501`), who give

$$(m_{\beta\beta}^{\min})_{\mathrm{IO}} = |U_{e1}^2|\,m_1 - |U_{e2}^2|\,m_2 - |U_{e3}^2|\,m_3, \qquad m_3^* = \frac{|U_{e3}^2|}{|U_{e1}^2|/m_1 - |U_{e2}^2|/m_2} \approx 3\,\mathrm{meV},$$

obtaining $18.4 \pm 1.3\,\mathrm{meV}$ (PDG 2021) and $18.6 \pm 1.2\,\mathrm{meV}$ (NuFIT 2021). The table below **updates that known minimum** (and the associated absolute mass-scale floors and ordering-separation threshold) with December 2026 global-fit inputs; in every case our 80-dps root satisfies the Agostini et al. (2021) fixed-point equation to `< 1e-70` eV.

| Fit | $\Sigma_{\min}^{\mathrm{NO}}$ [meV] | $\Sigma_{\min}^{\mathrm{IO}}$ [meV] | $m_{\beta\beta}^{\min,\mathrm{IO}}(0)$ [meV] | Updated $m_3^*$ [meV] | Updated $m_{\beta\beta}^{\min,\mathrm{IO}}(m_3^*)$ [meV] | Dip vs $m_3=0$ [meV] | $m_0^{\mathrm{sep}}$ [meV] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agostini et al. 2021 (PDG / NuFIT) | — | — | — | $\approx 3$ | $18.4\pm 1.3$ / $18.6\pm 1.2$ | — | — |
| Huang–Nath 2022 baseline | 58.784 | 99.212 | 18.6448 | 2.847 | 18.6130 | 0.0318 | 18.142 |
| NuFIT 7.0 ATM-IC23 | 58.772 | 99.773 | 18.8107 | 2.864 | 18.7785 | 0.0321 | 18.253 |
| NuFIT 7.0 ATM-tables | **58.691** | **99.351** | 18.7283 | **2.850** | **18.6963** | **0.0320** | 18.179 |
| Bari Dec 2026 | 58.730 | 99.620 | 18.7645 | 2.840 | 18.7329 | 0.0316 | 18.138 |
| Valencia Dec 2026 | 58.674 | 99.538 | 18.7779 | 2.838 | 18.7463 | 0.0316 | 18.308 |

Checking the derivative at $m_3 = 0$ confirms $\left.\frac{dm_{\beta\beta}^{\min,\mathrm{IO}}}{dm_3}\right|_{m_3=0} = -s_{13}^2 < 0$ (SymPy) and $f''(m_3^*) > 0$, reproducing the known finite-$m_3^*$ dip of $0.0316\text{–}0.0321\,\mathrm{meV}$ below the $m_3=0$ approximation.

**Experimental benchmarks:**
- **DESI DR2 (`arXiv:2503.14738` Table VII):** Flat $\Lambda$CDM $\sum m_\nu < 0.0642\,\mathrm{eV}$ (95% CL) lies $35.2\,\mathrm{meV}$ below the IO floor. Under a flat-prior truncated normal ($\Sigma \ge 0$), scanning $\hat\Sigma \in [-0.06, +0.04]\,\mathrm{eV}$ gives $\Delta\chi^2_{\mathrm{IO}-\mathrm{NO}} \in [4.74,\,14.69]$ and tail Bayes factor $13.7\text{–}3774$ (`5.99`, `BF = 30.2` at $\hat\Sigma = 0$, $\sigma_\Sigma = 0.0328\,\mathrm{eV}$). Extending to $w_0w_a$CDM ($<0.163\,\mathrm{eV}$) collapses this to $\Delta\chi^2 \in [0.68,\,1.10]$ (`BF = 2.04–2.09`).
- **KATRIN 259-day (`arXiv:2406.13516`):** $m_\beta < 0.45\,\mathrm{eV}$ (90% CL) sits $9.19\times$ above the IO floor ($50.9\times$ NO floor).
- **KamLAND-Zen 800 (`arXiv:2406.11438`):** $T_{1/2}^{0\nu} > 3.8\times 10^{26}\,\mathrm{yr}$ ($m_{\beta\beta} < 28\text{–}122\,\mathrm{meV}$) sits $1.50\times$ above the true IO minimum at the most aggressive NME ($T_{1/2}^{0\nu} \approx 8.52\times 10^{26}\,\mathrm{yr}$ required to reach $18.70\,\mathrm{meV}$ at that NME).

---

## Theorem 5 — Exact 2-Layer PREM Ordering-Asymmetry Maxima, $\nu/\bar\nu$ Dilution, and Petcov–Piai Optimality

**Implementation:** `scripts/prove_theorem_5.py`, `data/results_t5.json`.

- **Exact 2-layer PREM transfer matrix:** Mantle ($\rho=4.5\,\mathrm{g/cm^3}, Y_e=0.494$) and core ($\rho=11.5\,\mathrm{g/cm^3}, Y_e=0.466$, $R_c=3480\,\mathrm{km}, R_E=6371\,\mathrm{km}$; core-mantle boundary $\cos\theta_z^{\mathrm{edge}} = -0.83763844$), evolved via exact Cardano + Lagrange–Sylvester projectors in 80-dps Arb (unitarity error `< 1e-70`). Maximizing over $\cos\theta_z \in [-1.0,\,-0.10],\, E \in [1.5,\,16.0]\,\mathrm{GeV}$ separately in the core-crossing and mantle-only regions (`161×146` grids + `100×100` grazing-edge band + Nelder–Mead to `xatol=1e-11, fatol=1e-14`):
  - **Global $|\Delta P_{\mu e}^{\mathrm{NO}-\mathrm{IO}}|$ maximum (`0.493212`):** $(\cos\theta_z = -0.838068,\, E = 6.4835\,\mathrm{GeV})$, with $L_m = 5168.41\,\mathrm{km}$ each side and $L_c = 341.85\,\mathrm{km}$ — a **core-grazing mantle–core–mantle interference maximum** just past the core edge ($\cos\theta_z < -0.83763844$).
  - **Mantle-only $|\Delta P_{\mu e}^{\mathrm{NO}-\mathrm{IO}}|$ limit (`0.484015`):** approached as $\cos\theta_z \to -0.83763844^+$ at $E = 6.7888\,\mathrm{GeV}$ ($L_m = 5336.59\,\mathrm{km}$ each side, $L_c = 0$; pure mantle-only MSW resonance).
  - **Global $|\Delta P_{\mu\mu}^{\mathrm{NO}-\mathrm{IO}}|$ maximum (`0.895094`):** $(\cos\theta_z = -0.920687,\, E = 4.0165\,\mathrm{GeV})$, with $L_m = 3431.12\,\mathrm{km}$ each side and $L_c = 4869.16\,\mathrm{km}$ — a **deep core-crossing mantle–core–mantle interference maximum**.
  - **Mantle-only $|\Delta P_{\mu\mu}^{\mathrm{NO}-\mathrm{IO}}|$ maximum (`0.608175`):** $(\cos\theta_z = -0.786310,\, E = 1.5000\,\mathrm{GeV})$ (lower energy boundary, $L_c = 0$).
  - *(For provenance comparison, the earlier coarse `37×59` grid reported `0.479966` at `(-0.825, 6.75 GeV)`, which has $L_c = 0$ — a mantle-only MSW resonance, not core-crossing — and `0.881786` at `(-0.925, 4.00 GeV)`.)*
- **Exact $\nu/\bar\nu$-dilution theorem:** In the exact duality limit ($\Delta m^2_{21}=0$), mixing $\nu$ and $\bar\nu$ with flux$\times$cross-section ratio $r$ attenuates ordering asymmetry identically by $(1-r)/(1+r)$ (SymPy exact; at the refined core-grazing $\mu e$ peak, $\Delta m^2_{21}\neq 0$ residual is `0.0107` at $r=0.3$, `0.0173` at $r=0.6$, `0.0231` at $r=1.0$).
- **Petcov–Piai optimal baseline & resolution elasticity:** Using a smooth Vogel–Engel reactor spectrum $\times$ leading-order Vogel–Beacom IBD cross section with $1/L^2$ flux dilution (dimensionless shape-only Asimov $\Delta\chi^2$, **no** extrapolation of JUNO 207-day $C_{\mathrm{sys}}$), the optimum baseline is $L^* = 52.5\,\mathrm{km}$ at $3.0\%$ and $3.5\%/\sqrt{E/\mathrm{MeV}}$ ($50.0\,\mathrm{km}$ at $2.5\%$). At $52.5\,\mathrm{km}$, relative sensitivity jumps from `0.528` ($3.5\%$) to `1.000` ($3.0\%$) to `1.820` ($2.5\%$), giving local resolution elasticity $\partial\ln(\Delta\chi^2)/\partial\ln a = -3.735$.

---

## Dynamic Primary-Source Printed-PDF Audit

`scripts/audit_literature.py` (`data/audit_report.json`) executes **15 programmatic calculation checks** (zero hardcoded `verified`/`confirmed`/`flagged` booleans; **8 dynamically flagged**) plus **17 manually read primary references** (30 verified arXiv papers total, including Agostini et al. 2021 `2107.09104` / *Phys. Rev. C* **104**, L042501). Key flags: `AUD-01` (card `2026-11-29` predates 5 Dec 2026 papers by 22 days), `AUD-03` (JUNO $\Delta\chi^2=4.86$ vs $2\ln\kappa=4.641$), `AUD-06` (NuFIT 7.0 Table 4 non-additivity `-1.0`), `AUD-07` (ORCA $\chi^2_{\mathrm{PG}}(\mathrm{NO})=8.3$, `2.88σ` tension even under NO), `AUD-10` (`10.21` spread between Bari `3.9σ` and NuFIT 7.0 `IC23` `5.0`), `AUD-11` (Li–Liu $\sqrt{7.96}=2.821\sigma$ vs printed `2.9σ`), `AUD-14` (DESI DR2 $\Lambda$CDM `0.0642 eV` vs IO floor `0.0994 eV`), and `AUD-15` (exact Eq. (3) symmetrized WLS `6.987` vs split-normal `7.934`; rounded two-decimal $a_i$ introduces spurious $\Delta m^2_{21}$ dependence).
