# PC-3146 Proof, Rigorous Code & Data Audit, and Primary-Source Comparison

**Problem:** `PC-003146` — *Stabilization of ion-temperature-gradient turbulence by MeV-range fast ions and alpha particles in burning plasmas* (`plasma` / `kinetic-and-dense-plasmas`).
**Status:** Publication-grade **partial result**.
**Verification:** `sh verify.sh` (single-threaded, Python 3 + `python-flint` 0.9.0 + `numpy` + `scipy`), `EXIT=0`, `95` nondegenerate `flint.arb`/`acb` intervals, `7/7` tamper tests rejected, standalone `solve.cpp` + 16 lossless gzip-9 raw shards (`data/raw_shards/results_0..15.json.gz`, `9.26 MB` compressed / `52.05 MB` uncompressed) verified directly via `regenerate_summary.py`, byte-exact replay matching `check_output.txt`.

---

## 1. Exact Mathematical Model Audited (`solve.cpp`)

> **Scope note (own reduced baseline vs. published PC-3146 simulations):** Every code, parameter, and post-processing issue documented below — specifically the silent `fmode = 2` (`adiabatic == dilution`) bug, the Stix $E_c/T_e$ rounding, the high-$k_y$ truncation at $k_y = 1.2$, and the mixing-length $Q_{\mathrm{ml}}$ pathology — occurs strictly in **our own reduced `solve.cpp` baseline** archived in this repository, **not** in published PC-3146 gyrokinetic simulations.

The archived 16-shard scan (`data/raw_shards/results_0..15.json.gz`, `9.26 MB` gzip-9 / `52.05 MB` uncompressed; `18,144` local points + `216` global profiles = `18,360` items; exact uncompressed byte counts and SHA-256 digests recorded in `data/raw_shards_manifest.json.gz` and verified directly by `regenerate_summary.py` and `verify.py`) solves the electrostatic, uniform-$k_\parallel$, adiabatic-electron, linear kinetic toroidal ion-temperature-gradient (ITG) dispersion relation in dimensionless units ($v_{ti} = \sqrt{T_i/m_i}$, $\rho_i = m_i v_{ti}/(eB)$, frequencies in $v_{ti}/R$, $k_y$ in $\rho_i^{-1}$, $k_\parallel = 1/(2q)$ in $R^{-1}$, energies $E_s = \frac{1}{2} m_s v^2$ in $T_i$, $n_e = 1$, $Z_i = 1$, $m_i = 1$, $\tau_i = 1$, $\tau_e = T_e/T_i$):

$$D(\omega; \mathbf{p}, \mathrm{fmode}) = \frac{1}{\tau_e} + Z_i^2 n_i \left[\mathcal{G}_i - S_i(\omega)\right] + Z_f^2 n_f \left[c_{\mathrm{adi}}(\mathrm{fmode})\, \mathcal{G}_f - c_{\mathrm{kin}}(\mathrm{fmode})\, S_f(\omega)\right] = 0, \tag{1}$$

where for each species $s \in \{i, f\}$, with $F_s(\mathbf{v})$ normalized to $\int d^3v\, F_s = 1$, $G_s(\mathbf{v}) \equiv -\partial F_s / \partial E_s$, and $\mathcal{G}_s \equiv \int d^3v\, G_s(\mathbf{v})$,

$$S_s(\omega) = \int d^3v\, J_0^2\!\left(\frac{k_y m_s v_\perp}{Z_s}\right) \frac{\omega G_s(v) - \omega_{*s}(v) F_s(v)}{\omega - \omega_{ds}(\mathbf{v}) - k_\parallel v_\parallel}, \tag{2}$$

with bad-curvature drift frequency $\omega_{ds}(\mathbf{v}) = \frac{k_y}{Z_s} m_s (v_\parallel^2 + \frac{1}{2} v_\perp^2)$ and diamagnetic frequency $\omega_{*s}(v) = \frac{k_y}{Z_s}\bigl[R/L_{ns} + (R/L_{Ts})(E_s/\tau_s - \frac{3}{2})\bigr]$ (the temperature-gradient term is active only for Maxwellian species; for fast ions $R/L_{Tf} = 0$ identically). Quasineutrality sets $n_i = 1 - Z_f n_f$ and $R/L_{ni} = (R/L_{ne} - Z_f n_f R/L_{nf})/n_i$. The linear quasilinear heat-flux proxy per $|\phi|^2$ is

$$q_s(\omega) = k_y Z_s^2 n_s\,\operatorname{Im}\!\int d^3v\, J_0^2\!\left(\frac{k_y m_s v_\perp}{Z_s}\right) E_s \frac{\omega G_s(v) - \omega_{*s}(v) F_s(v)}{\omega - \omega_{ds}(\mathbf{v}) - k_\parallel v_\parallel}. \tag{3}$$

Three energetic-ion families (masses relative to a 2.5 amu D–T mean ion) are scanned:
- `alpha_SD` ($Z_f=2$, $m_f = 4/2.5 = 1.6$, isotropic smoothed slowing-down, $E_a/T_i \in \{350, 175\}$, $E_c/T_e = 32.1$, $\delta = 0.05$),
- `NBI_D_SD` ($Z_f=1$, $m_f = 2/2.5 = 0.8$, isotropic smoothed slowing-down, $E_a/T_i \in \{100, 50\}$, $E_c/T_e = 16.1$, $\delta = 0.05$),
- `ICRH_He3_Maxw` ($Z_f=2$, $m_f = 3/2.5 = 1.2$, hot Maxwellian, $\tau_f = T_f/T_i \in \{10, 30\}$).

The local Cartesian grid covers `3×2×7×6×6×3×2×2 = 18,144` points: $n_f \in \{0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08\}$, $R/L_{nf} \in \{0, 2, 5, 10, 16, 24\}$, $R/L_{Ti} \in \{4, 5, 6.5, 8, 10, 13\}$, $R/L_{ne} \in \{0, 2, 4\}$, $\tau_e \in \{1.0, 1.3\}$, $q \in \{1.4, 2.0\}$, across 24 wavenumbers $k_y \in \{0.05, 0.10, \dots, 1.20\}$ with cutoff $G_{\min} = 0.02$. The intended fast-ion control flags are:
- `fmode = 0` (`kinetic`): $c_{\mathrm{adi}} = 1, c_{\mathrm{kin}} = 1$,
- `fmode = 1` (`dilution`): $c_{\mathrm{adi}} = 0, c_{\mathrm{kin}} = 0$,
- `fmode = 2` (`adiabatic`, Boltzmann fast ions): intended $c_{\mathrm{adi}} = 1, c_{\mathrm{kin}} = 0$.

The radially global model solves the 1D second-order radial-envelope ODE obtained by expanding $D(r, k_y^2 + k_x^2, \omega) \approx D_0(r,\omega) + D_2(r,\omega) k_x^2$ and replacing $k_x \to -i\partial_x$ with $x = (r - r_0)/\rho^*$ ($r_0 = 0.5$, $A = R/a = 3.0$):

$$D_0(r, \omega)\, u(r) - \rho^{*2} \frac{d}{dr}\!\left[D_2(r, \omega)\frac{du}{dr}\right] = 0, \qquad u(r_0 \pm L) = 0, \quad L = 0.35, \tag{4}$$

on `3×2×3×3×2×2 = 216` profiles ($n_{f0} \in \{0.005, 0.02, 0.05\}$, $w_f \in \{0.35, 0.5, 0.8\}$, $g_1 \in \{4, 7\}$, $w_T \in \{0.08, 0.15\}$, $g_0 = 3$, $R/L_{ne} = 2$, $\tau_e = 1$, $q = 1.4$), with $R/L_{Ti}(r) = g_0 + g_1 e^{-(r-r_0)^2/w_T^2}$ and $n_f(r) = n_{f0} e^{-r^2/w_f^2}$, across $k_y \in \{0.15, 0.25, 0.35, 0.5, 0.7\}$, `fmode` $\in \{0, 1\}$, and $\rho^* \in \{1/100, 1/200, 1/400, 1/800, 1/1600, 1/3200, 1/6400\}$.

---

## 2. Theorem 1 — Distribution Positivity, Silent `fmode = 2` Bug, Stix $E_c$, and Quasineutrality Audit

### Statement

1. **(Strict Positivity & Slowing-Down Derivative Structure)** For every Maxwellian $F_s \propto e^{-E_s/\tau_s}$ ($\tau_s > 0$) and every smoothed slowing-down distribution $F_s(v) = C^{-1} \frac{\frac{1}{2}\operatorname{erfc}(s)}{v^3 + v_c^3}$ with $s = (v - v_a)/(\delta v_a)$ and $v_a, v_c, \delta > 0$, we have $F_s(v) > 0$ and $G_s(v) = -F_s'(v)/(m_s v) > 0$ for all $v > 0$, so $\mathcal{G}_s > 0$ and $T_{\mathrm{eff},s}/T_i \equiv \mathcal{G}_s^{-1} > 0$. For Maxwellians, $G_s = F_s/\tau_s$ and $T_{\mathrm{eff},s}/T_i = \tau_s$ identically. For slowing-down ions,
   $$\frac{G_s(E)}{F_s(E)} = \frac{\frac{3}{2} E^{1/2}}{E^{3/2} + E_c^{3/2}} + \frac{e^{-s^2}}{\sqrt{\pi}\,\delta v_a\, m_s v\,\frac{1}{2}\operatorname{erfc}(s)}, \tag{5}$$
   where the bulk term $\phi(E) = \frac{3}{2} E^{1/2}/(E^{3/2}+E_c^{3/2})$ is strictly unimodal on $(0,\infty)$, increasing on $(0, E_*)$ and decreasing on $(E_*, \infty)$, attaining its global maximum $\phi(E_*) = 2^{-1/3} E_c^{-1}$ at $E_* = 2^{-2/3} E_c$.
2. **(Exact `fmode = 2` Code-Bug Theorem & True Adiabatic Isomorphism)** In our reduced baseline `solve.cpp`, lines 127 and 107 evaluate `if (mf && L.nf > 0 && L.fmode != 1)` with `pf = nullptr` whenever `L.fmode != 0`. Consequently, the `adiabatic` branch (`fmode = 2`) omits the static fast-ion Boltzmann term $Z_f^2 n_f \mathcal{G}_f$ and executes $D_{\mathrm{adi}}^{\mathrm{code}}(\omega) \equiv D_{\mathrm{dil}}(\omega)$ identically on all `18,144/18,144` local records (verified directly on the raw per-$k_y$ arrays in `data/raw_shards/results_0..15.json.gz` by `regenerate_summary.py`). The *true* adiabatic control is isomorphic to the dilution dispersion relation with shifted inverse electron temperature
   $$\tau_{e,\mathrm{eff}}^{-1} = \tau_e^{-1} + Z_f^2 n_f \mathcal{G}_f, \qquad \frac{\Delta(\tau_e^{-1})}{\tau_e^{-1}} = \tau_e Z_f^2 n_f \mathcal{G}_f. \tag{6}$$
   *(Prior-art note: Wilkie et al. 2018, Sec. 2.1 already defines the effective temperature $T_f^* \equiv -n_f \bigl[\int (\partial F_{0f}/\partial \mathcal{E})\, d^3\mathbf{v}\bigr]^{-1} = T_i \mathcal{G}_f^{-1}$, and Sec. 3.4 Eq. (15) derives $\tau_{\mathrm{eff}} = \frac{n_e}{n_i}\bigl(\frac{T_i}{T_e} + Z_f^2 \frac{n_f}{n_e} \frac{T_i}{T_f^*} - R_{0f}\bigr)$, which at $R_{0f} = 0$ equals $(n_e/n_i)\tau_{e,\mathrm{eff}}^{-1}$ and therefore contains Eq. (6) directly; see Sec. 6 for the full novelty boundary.)*
3. **(Exact Quasineutrality & Density-Gradient Flattening)** On the `18,144`-point grid, exact rational arithmetic yields $n_i \ge 21/25 = 0.84$, $R/L_{ni} \in [-32/7, 100/21]$, and strictly negative (inverted) main-ion density gradients $R/L_{ni} < 0$ on exactly `5,328 / 18,144` points. On exactly `144` points (at low $R/L_{Ti}=4$, high $R/L_{ne}=4$, high $R/L_{nf}$), dilution *raises* $\gamma_{\max}$ relative to pure plasma (up to `1.041301×`) because quasineutrality lowers $R/L_{ni}$ and raises $\eta_i = (R/L_{Ti})/(R/L_{ni})$.
4. **(Exact Symmetries)** Equation (1) is invariant under $k_\parallel \to -k_\parallel$ (since $F_s$ and $\omega_{ds}$ are even in $v_\parallel$) and satisfies exact species-split linearity (if $(Z_f, m_f, F_f, R/L_{nf}, R/L_{Tf}) = (Z_i, m_i, F_i, R/L_{ni}, R/L_{Ti})$, $D(\omega)$ and $q_i+q_f$ depend solely on $n_i+n_f$). Because $\omega_{ds} > 0$ for $Z_s > 0$, the reflection symmetry $\omega \to -\omega^*$ is broken.

### Proof

**(1)** For Maxwellians, $F_s = (m_s/(2\pi\tau_s))^{3/2} e^{-E_s/\tau_s} > 0$ gives $G_s = -\partial F_s/\partial E_s = F_s/\tau_s > 0$ and $\mathcal{G}_s = \tau_s^{-1}$. For slowing-down ions, $f(v) = \frac{1}{2}\operatorname{erfc}(s)/(v^3+v_c^3) > 0$ for all $v > 0$, and differentiating using $\frac{d}{dv}\operatorname{erfc}(s) = -\frac{2}{\sqrt{\pi}\delta v_a} e^{-s^2}$ yields
$$-f'(v) = \frac{e^{-s^2}}{\sqrt{\pi}\,\delta v_a\,(v^3+v_c^3)} + \frac{3 v^2 \cdot \frac{1}{2}\operatorname{erfc}(s)}{(v^3+v_c^3)^2} > 0 \qquad \forall v > 0.$$
Dividing by $m_s v f(v)$ and substituting $v^3 = (2E/m_s)^{3/2}$, $v_c^3 = (2E_c/m_s)^{3/2}$ yields (5). Differentiating $\phi(E) = \frac{3}{2} E^{1/2}/(E^{3/2}+E_c^{3/2})$ gives
$$\phi'(E) = \frac{3}{4} E^{-1/2} \frac{E_c^{3/2} - 2 E^{3/2}}{(E^{3/2} + E_c^{3/2})^2},$$
which is positive for $E < E_* = 2^{-2/3} E_c$, zero at $E = E_*$, and negative for $E > E_*$. Evaluating gives $\phi(E_*) = \frac{3}{2} (2^{-1/3} E_c^{1/2}) / (\frac{3}{2} E_c^{3/2}) = 2^{-1/3} E_c^{-1}$.

**(2)–(4)** Follow directly from inspection of `solve.cpp` lines 103–117, 124–128, and 178–180, exact rational evaluation of $(R/L_{ne} - Z_f n_f R/L_{nf})/(1 - Z_f n_f)$, and substitution of $v_\parallel \to -v_\parallel$ in (2). $\square$

### Certified `flint.acb.integral` Enclosures (with $s \ge 8$ Analytic Tail Bounds)

Splitting $[0, v_{\max}]$ ($v_{\max} = v_a(1 + 8\delta)$, $s_0 = 8$) at $\{0, v_a(1-5\delta), v_a(1-\delta), v_a, v_a(1+\delta), v_a(1+3\delta), v_{\max}\}$ ensures holomorphicity away from the poles of $v^3+v_c^3$ (distance $\ge \frac{\sqrt{3}}{2} v_c$ from $\mathbb{R}$). On $[v_{\max}, \infty)$, using $\operatorname{erfc}(s) \le e^{-s^2}/(\sqrt{\pi} s)$ and $\int_{s_0}^\infty e^{-s^2}\,ds \le e^{-s_0^2}/(2s_0)$ rigorously bounds the tails of $S$ and $S_G$:
$$\Delta S \le \frac{2\pi}{\sqrt{\pi} s_0}\frac{\delta v_a}{v_{\max}}\frac{e^{-s_0^2}}{2s_0}, \qquad \Delta S_G \le \frac{4\pi}{m_f}\left(\frac{1}{\sqrt{\pi} v_{\max}^2} + \frac{3\delta v_a}{2\sqrt{\pi} s_0 v_{\max}^3}\right)\frac{e^{-s_0^2}}{2s_0}.$$

All endpoints below are outward-rounded from `flint.arb` via `arf.man_exp()` $\to$ `Decimal` (`ROUND_FLOOR` / `ROUND_CEILING`):

| Family | $E_a/T_i$ | $\tau_e$ | $\mathcal{G}_f$ (certified) | $T_{\mathrm{eff},f}/T_i$ (certified) | $\Delta(\tau_e^{-1})/\tau_e^{-1}$ at $n_f=0.08$ |
| --- | :---: | :---: | :---: | :---: | :---: |
| `alpha_SD` | 350 | 1.0 | `[0.015065812619458, 0.015065812619459]` | `[66.3754438780, 66.3754438781]` | `[0.48210600, 0.48210601]%` |
| `alpha_SD` | 350 | 1.3 | `[0.012806272269654, 0.012806272269655]` | `[78.0867358543, 78.0867358544]` | `[0.53274092, 0.53274093]%` |
| `alpha_SD` | 175 | 1.0 | `[0.019988619809444, 0.019988619809445]` | `[50.0284666741, 50.0284666742]` | `[0.63963583, 0.63963584]%` |
| `alpha_SD` | 175 | 1.3 | `[0.017417739774409, 0.017417739774410]` | `[57.4127305236, 57.4127305237]` | `[0.72457797, 0.72457798]%` |
| `NBI_D_SD` | 100 | 1.0 | `[0.037604980692347, 0.037604980692348]` | `[26.5922221362, 26.5922221363]` | `[0.30083984, 0.30083985]%` |
| `NBI_D_SD` | 100 | 1.3 | `[0.032595519395531, 0.032595519395532]` | `[30.6790632131, 30.6790632132]` | `[0.33899340, 0.33899341]%` |
| `NBI_D_SD` | 50 | 1.0 | `[0.052820364540522, 0.052820364540523]` | `[18.9320919819, 18.9320919820]` | `[0.42256291, 0.42256292]%` |
| `NBI_D_SD` | 50 | 1.3 | `[0.047249864326865, 0.047249864326866]` | `[21.1640819343, 21.1640819344]` | `[0.49139858, 0.49139859]%` |

For `ICRH_He3_Maxw` ($Z_f = 2$, $\tau_f = 10$, $n_f = 0.08$, $\tau_e = 1.3$), $\Delta(\tau_e^{-1})/\tau_e^{-1} = 1.3 \times 4 \times 0.08 / 10 = 4.16\%$ exactly.

**Stix (1972) critical-energy discrepancy:** Assuming equal Coulomb logarithms ($\ln\Lambda_i = \ln\Lambda_e$), Stix (1972) gives $E_c/T_e = 14.8 A_f (\sum n_i Z_i^2/(A_i n_e))^{2/3}$. `solve.cpp` uses `32.1` (`alpha_SD`) and `16.1` (`NBI_D_SD`), matching $14.8 A_f (1/2.5)^{2/3}$ (`[32.13870458, 32.13870459]` and `[16.06935229, 16.06935230]`) rather than the 50–50 D–T average $14.8 A_f (\frac{1}{2}\cdot\frac{1}{2}+\frac{1}{2}\cdot\frac{1}{3})^{2/3} = 14.8 A_f (5/12)^{2/3}$ (`[33.02535887, 33.02535888]` and `[16.51267943, 16.51267944]`), a `[2.801964, 2.801965]%` and `[2.499167, 2.499168]%` underestimate respectively.

**Impact of the silent `fmode = 2` bug across all `3,024` $R/L_{nf} = 0$ points at $k_y = 0.3$** (recomputed in `verify.py` using the true $\tau_{e,\mathrm{eff}}^{-1}$):

| Family | Resolved $n$ | Max $(\gamma_{\mathrm{dil}}-\gamma_{\mathrm{adi}}^{\mathrm{true}})/\gamma_{\mathrm{dil}}$ | Median $(\gamma_{\mathrm{dil}}-\gamma_{\mathrm{adi}}^{\mathrm{true}})/\gamma_{\mathrm{dil}}$ | Median Boltzmann share $\frac{\gamma_{\mathrm{dil}}-\gamma_{\mathrm{adi}}^{\mathrm{true}}}{\gamma_{\mathrm{dil}}-\gamma_{\mathrm{kin}}}$ | Cases with share $>50\%$ | Cases with $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{adi}}^{\mathrm{true}}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `alpha_SD` | `923` | `12.79%` | `0.16%` | `94.61%` | `923 / 923` | `170` |
| `NBI_D_SD` | `932` | `2.88%` | `0.11%` | `94.19%` | `932 / 932` | `164` |
| `ICRH_He3_Maxw` | `919` | `20.94%` | `0.54%` | `90.57%` | `892 / 919` | `325` |

Thus, at $R/L_{nf}=0$, **nearly all** of the apparent "kinetic stabilization" reported against `solve.cpp`'s buggy `adiabatic` column is actually static fast-ion Boltzmann Debye shielding; once that term is restored in the control, `659 / 2,774` (`23.8%`) of the modes actually show $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{adi}}^{\mathrm{true}}$ (because non-adiabatic response partially screens the static Debye shift). Note that in the `216`-profile dataset, only `fmode` $\in \{0, 1\}$ (`kinetic`, `dilution`) were run globally.

---

## 3. Theorem 2 — Ambipolarity, Fast-Ion Energy-Exchange Identity, and Universal Sign-Reversal Law

### Statement

Let $\omega = \omega_r + i\gamma$ ($\gamma > 0$) be any root of (1) with $c_{\mathrm{kin}} = 1$ and $R/L_{Tf} = 0$, and define the kinetic fast-ion susceptibility $\chi_f(\omega) \equiv \mathcal{G}_f - S_f(\omega)$ and quasilinear particle flux proxy $\Gamma_s \equiv k_y Z_s n_s\,\operatorname{Im} S_s(\omega)$.

1. **(Exact Ambipolarity)** $\operatorname{Im} D(\omega) = 0$ is identically the ambipolarity law $Z_i \Gamma_i + Z_f \Gamma_f = 0$.
2. **(Exact Finite-$\gamma$ Energy Exchange & $k_\parallel = 0$ Damping)** For all $\gamma > 0$,
   $$\operatorname{Im}\chi_f(\omega) = \gamma \int d^3v\, J_0^2 \frac{(\omega_{df} + k_\parallel v_\parallel) G_f - \frac{k_y}{Z_f}\frac{R}{L_{nf}} F_f}{(\omega_r - \omega_{df} - k_\parallel v_\parallel)^2 + \gamma^2}, \tag{7}$$
   $$q_f(\omega) = -k_y Z_f^2 n_f \gamma \int d^3v\, J_0^2 E_f \frac{(\omega_{df} + k_\parallel v_\parallel) G_f - \frac{k_y}{Z_f}\frac{R}{L_{nf}} F_f}{(\omega_r - \omega_{df} - k_\parallel v_\parallel)^2 + \gamma^2}. \tag{8}$$
   Whenever $k_\parallel = 0$ and $R/L_{nf} \le 0$, $\operatorname{Im}\chi_f(\omega) > 0$ and $q_f(\omega) < 0$ unconditionally for every $\omega_r \in \mathbb{R}$ and every $\gamma > 0$.
3. **(Exact Universal Marginal Threshold for Maxwellian Fast Ions)** For any Maxwellian fast-ion species ($G_f = F_f/\tau_f$), any $k_\parallel \in \mathbb{R}$, any $k_y > 0$, and any $\omega_r$ such that the resonant surface $\Sigma = \{\mathbf{v} : \omega_{df}(\mathbf{v}) + k_\parallel v_\parallel = \omega_r\}$ is a nonempty 2D surface — specifically, by completing the square,
   $$\omega_{df}(\mathbf{v}) + k_\parallel v_\parallel = \frac{k_y m_f}{Z_f}\left(v_\parallel + \frac{k_\parallel Z_f}{2 k_y m_f}\right)^2 + \frac{k_y m_f}{2 Z_f} v_\perp^2 - \frac{k_\parallel^2 Z_f}{4 k_y m_f} \ge -\frac{k_\parallel^2 Z_f}{4 k_y m_f},$$
   so $\Sigma$ is nonempty iff $\omega_r > -\frac{k_\parallel^2 Z_f}{4 k_y m_f}$ for $k_\parallel \ne 0$ (and $\omega_r > 0$ for $k_\parallel = 0$) — we have
   $$\lim_{\gamma \to 0^+} \operatorname{Im}\chi_f(\omega_r + i\gamma) = \pi\!\left(\frac{\omega_r}{\tau_f} - \frac{k_y}{Z_f}\frac{R}{L_{nf}}\right) \int d^3v\, J_0^2 F_f\,\delta(\omega_r - \omega_{df} - k_\parallel v_\parallel), \tag{9}$$
   $$\lim_{\gamma \to 0^+} \frac{q_f(\omega_r + i\gamma)}{-k_y Z_f^2 n_f} = \pi\!\left(\frac{\omega_r}{\tau_f} - \frac{k_y}{Z_f}\frac{R}{L_{nf}}\right) \int d^3v\, J_0^2 E_f F_f\,\delta(\omega_r - \omega_{df} - k_\parallel v_\parallel). \tag{10}$$
   Hence both resonant dissipation $\operatorname{Im}\chi_f$ and the fast-ion heat flux $q_f$ vanish and reverse sign simultaneously at the exact velocity-independent threshold
   $$\left(\frac{R}{L_{nf}}\right)_{\mathrm{res}}^{\mathrm{Maxw}} = \frac{Z_f\,\omega_r}{k_y\,\tau_f}. \tag{11}$$
4. **(Exact Slowing-Down Resonant Band & Bulk Upper Bound)** For slowing-down fast ions at $k_\parallel = 0$ and $\gamma \to 0^+$ with $\omega_r > 0$, writing $\mu = v_\parallel/v \in [-1, 1]$ gives $\omega_{df} = (k_y/Z_f) E_f (1 + \mu^2)$, confining every resonant particle to $E_f \in [E_-, E_+] = \bigl[\frac{Z_f \omega_r}{2 k_y}, \frac{Z_f \omega_r}{k_y}\bigr]$. Therefore, the marginal zero of $\operatorname{Im}\chi_f$ and $q_f$ obeys
   $$\frac{Z_f \omega_r}{k_y} \min_{E \in [E_-, E_+]} \frac{G_f(E)}{F_f(E)} \;\le\; \left(\frac{R}{L_{nf}}\right)_{\mathrm{res}}^{\mathrm{SD}} \;\le\; \frac{Z_f \omega_r}{k_y} \max_{E \in [E_-, E_+]} \frac{G_f(E)}{F_f(E)}. \tag{12}$$
   Whenever $E_+ \ll E_a$ (so the positive $\operatorname{erfc}$ cutoff term in (5) is exponentially negligible — e.g., for `alpha_SD` $E_a \ge 175$ vs $E_+ \sim 5$–$10$, $s \le -14$ gives $e^{-s^2} \lesssim e^{-196}$), Theorem 1(1) gives the upper bound $2^{-1/3} Z_f (\omega_r/k_y) / E_c$ on the **bulk** contribution $\phi(E)$ (certified at $\omega_r/k_y = 2.5$: $\le 0.1236$ for `alpha_SD` $\tau_e=1.0$, $\le 0.0951$ for $\tau_e=1.3$, $\le 0.1232$ for `NBI_D_SD` $\tau_e=1.0$, $\le 0.0948$ for $\tau_e=1.3$).

### Proof

**(1)** Taking $\operatorname{Im}$ of (1) with $\tau_e^{-1}, \mathcal{G}_s \in \mathbb{R}$ gives $-Z_i^2 n_i \operatorname{Im} S_i - Z_f^2 n_f \operatorname{Im} S_f = 0$; multiplying by $k_y$ yields $Z_i \Gamma_i + Z_f \Gamma_f = 0$.

**(2)** For $\Omega \equiv \omega_{df} + k_\parallel v_\parallel \in \mathbb{R}$ and $\omega = \omega_r + i\gamma$ ($\gamma > 0$),
$$\operatorname{Im}\!\left(\frac{\omega G_f - \omega_{*f} F_f}{\omega - \Omega}\right) = \frac{\operatorname{Im}\bigl[(\omega_r G_f - \omega_{*f} F_f + i\gamma G_f)(\omega_r - \Omega - i\gamma)\bigr]}{(\omega_r - \Omega)^2 + \gamma^2} = -\gamma\,\frac{\Omega G_f - \omega_{*f} F_f}{(\omega_r - \Omega)^2 + \gamma^2}.$$
Multiplying by $-1$ (for $\chi_f = \mathcal{G}_f - S_f$) gives (7); multiplying by $k_y Z_f^2 n_f E_f$ gives (8). When $k_\parallel = 0$, $\Omega = \omega_{df} > 0$ for all $v > 0$, $G_f > 0$ (Theorem 1), $F_f > 0$, $E_f > 0$, and $J_0^2 \ge 0$ (vanishing only on a measure-zero set of cylinders), so $R/L_{nf} \le 0$ forces the integrand strictly positive a.e., yielding $\operatorname{Im}\chi_f > 0$ and $q_f < 0$.

**(3)–(4)** By the Poisson-kernel limit $\lim_{\gamma\to 0^+} \gamma / [(\omega_r - \Omega)^2 + \gamma^2] = \pi \delta(\omega_r - \Omega)$, the numerator evaluates on $\Omega = \omega_r$, where $\Omega G_f - \frac{k_y}{Z_f}(R/L_{nf}) F_f = \omega_r G_f(E) - \frac{k_y}{Z_f}(R/L_{nf}) F_f(E)$. For Maxwellians, $G_f/F_f = \tau_f^{-1}$ factors outside the integral, giving (9)–(10); completing the square shows $\Omega(\mathbf{v}) = \omega_{df} + k_\parallel v_\parallel$ achieves its global minimum $\omega_{\min} = -k_\parallel^2 Z_f/(4 k_y m_f)$ at $(v_\parallel, v_\perp) = (-k_\parallel Z_f/(2 k_y m_f), 0)$ and diverges to $+\infty$ as $|\mathbf{v}| \to \infty$, so $\Sigma$ is a nonempty paraboloid of revolution iff $\omega_r > \omega_{\min}$ (reducing to $\omega_r > 0$ when $k_\parallel = 0$). Because $J_0^2 F_f > 0$ and $J_0^2 E_f F_f > 0$ a.e. on $\Sigma$, both limits vanish and change sign identically at (11). (Empirically, in the 16-shard harvest, every $\omega_r < 0$ kinetic mode clears $\omega_{\min}$ strictly: `ICRH_He3_Maxw` min $\omega_r - \omega_{\min} = +0.064369$ over all `302` modes, `alpha_SD` $+0.035435$ over `286`, and `NBI_D_SD` $+0.041318$ over `302`.) For slowing-down ions at $k_\parallel = 0$, $\omega_r = \frac{k_y}{Z_f} E_f (1 + \mu^2)$ with $1 + \mu^2 \in [1, 2]$ implies $E_f \in [E_-, E_+]$, so positivity of $J_0^2 F_f$ and $J_0^2 E_f F_f$ traps the sign change inside (12). $\square$

### Full 18,144-Point Dataset Verification (Zero Exceptions for $\omega_r > 0$)

| Family | $R/L_{nf}=0$: $\gamma_{\max}^{\mathrm{kin}} < \gamma_{\max}^{\mathrm{dil}}$ | $R/L_{nf}=0$, $\omega_r>0$: $q_f < 0$ | $R/L_{nf}\ge 2$: $q_f > 0$ | $R/L_{nf}\ge 5$: $\gamma_{\max}^{\mathrm{kin}} < \gamma_{\max}^{\mathrm{dil}}$ | `ICRH` threshold disagrees ($\omega_r > 0$ / $\omega_r < 0$) | $q_i < 0$ count |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `alpha_SD` | `950 / 950` | `14,753 / 14,753` | `73,742 / 73,742` | `0 / 3,704` | n/a | `46` |
| `NBI_D_SD` | `952 / 952` | `15,007 / 15,007` | `75,223 / 75,223` | `0 / 3,782` | n/a | `0` |
| `ICRH_He3_Maxw` | `950 / 950` | `14,689 / 14,689` | `76,318 / 76,318` | `0 / 3,704` | **`0`** / `90` | `1,645` |

- **Reactive-shift resolution of all `65` `per-ky` $R/L_{nf}=0$ destabilizations:** Although $\gamma_{\max}^{\mathrm{kin}} < \gamma_{\max}^{\mathrm{dil}}$ on `100%` (`2,852/2,852`) of resolved $R/L_{nf}=0$ spectra, exactly `65` individual-$k_y$ marginal modes (`25` `alpha_SD`, `29` `NBI_D_SD`, `11` `ICRH_He3_Maxw`) have $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{dil}}$ at $R/L_{nf}=0$. **All `65/65` have $q_f < 0$:** the fast ions strictly damp/absorb energy from the wave, while their reactive frequency shift $\operatorname{Re}\chi_f$ pulls $\omega_r$ toward stronger thermal-ion ITG drive near marginality (e.g., `ICRH_He3_Maxw` $\tau_f=30, n_f=0.03, R/L_{Ti}=6.5, k_y=0.85$: $\omega_r$ shifts `2.89513 -> 2.86144`, $\gamma$ rises `0.02055 -> 0.02253`, $q_f = -0.00146$).
- **Only `4` modes at $R/L_{nf}=0$ have $q_f > 0$**, all in `ICRH_He3_Maxw` with $\omega_r < 0$ ($\gamma \in [0.02158, 0.02917]$). Because all `94` $R/L_{nf}=0, \omega_r<0$ `ICRH_He3_Maxw` modes satisfy $\omega_r > \omega_{\min}$ (min margin `+0.064369` across all `302` $\omega_r<0$ modes), Eq. (10) already predicts $q_f > 0$ as $\gamma \to 0^+$ for $R/L_{nf}=0$ on $\omega_{\min} < \omega_r < 0$ (and Eq. (11) predicts $q_f > 0$ on all `208/208` $R/L_{nf}\ge 2, \omega_r<0$ modes, which all agree). On the `90` disagreeing $R/L_{nf}=0, \omega_r<0$ modes ($\gamma \in [0.02046, 0.10878]$), finite-$\gamma > 0$ Lorentzian smearing in (8) across the dominant $\Omega = \omega_{df} + k_\parallel v_\parallel > 0$ region flips $q_f$ from positive to negative.
- **Fast-ion-driven thermal-ion heat pinch (`q_i < 0`):** All `1,691` negative-$q_i$ entries (`1,645` `ICRH_He3_Maxw`, `46` `alpha_SD`) occur in the `kinetic` branch at high $R/L_{nf}$, where the fast-ion density gradient drives the mode ($q_f > 0$) and thermal ions absorb energy ($q_i < 0$).
- **Crossover at $R/L_{nf} = 2$:** At $k_y = 0.3$, `ICRH_He3_Maxw` transitions from `259/460` (`56.3%`) $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{dil}}$ at $\tau_f = 10$ to `451/460` (`98.0%`) at $\tau_f = 30$, directly reflecting the $\tau_f^{-1}$ scaling of threshold (11). Note that at $R/L_{nf} = 2$ all `225,283` $R/L_{nf}\ge 2$ modes already have $q_f > 0$, yet $\gamma_{\mathrm{kin}}$ can still sit below $\gamma_{\mathrm{dil}}$ for some `alpha_SD`/`NBI_D_SD`/`ICRH` points because non-resonant static Debye shielding ($+\mathcal{G}_f$) competes with weak resonant drive.

---

## 4. Theorem 3 — Exact Complex Weber / Saddle-Point $\rho^* \to 0$ Global-to-Local Asymptotics

### Statement

Consider the radial-envelope operator (4) on $[r_0 - L, r_0 + L]$ with analytic coefficients $D_0(r,\omega), D_2(r,\omega)$.

1. **(Complex Weber Ground State)** Suppose $(r_*, \omega_0) \in \mathbb{C}^2$ is a nondegenerate complex saddle point satisfying
   $$D_0(r_*, \omega_0) = 0, \qquad \partial_r D_0(r_*, \omega_0) = 0,$$
   with $D_\omega \equiv \partial_\omega D_0(r_*, \omega_0) \ne 0$, $D_{rr} \equiv \partial_r^2 D_0(r_*, \omega_0) \ne 0$, $D_2 \equiv D_2(r_*, \omega_0) \ne 0$, and $D_{rr}/D_2 \notin (-\infty, 0]$. Let $\alpha \equiv \sqrt{D_{rr}/(2D_2)}$ be the unique branch with $\operatorname{Re}(\alpha) > 0$. Then the leading-order localized Gaussian-envelope ground state is $u_0(r) = \exp\bigl(-\frac{\alpha(r - r_*)^2}{2\rho^*}\bigr)$ with asymptotic eigenvalue and RMS width (in $\rho_i$ units):
   $$\omega_{\mathrm{glob}}(\rho^*) = \omega_0(r_*) - \rho^*\,\frac{D_2 \alpha}{D_\omega} + O(\rho^{*2}), \qquad w_{\mathrm{rms}}(\rho^*) = \frac{1}{\sqrt{2\rho^*\operatorname{Re}(\alpha)}}\left(1 + O(\rho^{*1/2})\right). \tag{13}$$
   The second-order central finite-difference stencil with mesh spacing $h$ (in $\rho_i$ units; `hx = 0.5` in `solve.cpp`) replaces $k_x^2$ by $\frac{4}{h^2}\sin^2(k_x h/2) = k_x^2(1 - \frac{1}{12} k_x^2 h^2 + \dots)$, introducing an $O(h^2 \rho^{*2})$ shift in $\omega_{\mathrm{glob}}$ (relative error $O(h^2 \rho^*)$ in $\Delta\omega$).
2. **(Non-Vanishing Complex-Saddle Gap)** For asymmetric profiles where $\partial_r \omega_{r,\mathrm{loc}}(r_{\mathrm{peak}}) \ne 0$ (here induced by $n_f(r) = n_{f0} e^{-r^2/w_f^2}$), the saddle point leaves the real axis ($r_* \in \mathbb{C}\setminus\mathbb{R}$) and $\lim_{\rho^*\to 0^+} \gamma_{\mathrm{glob}}(\rho^*) = \operatorname{Im}\omega_0(r_*)$ can sit **strictly below** the real-axis local maximum $\max_{r\in\mathbb{R}} \gamma_{\mathrm{loc}}(r)$.
3. **(Central Schur-Complement Identity & Box-Mode Edge)** For any symmetric tridiagonal matrix $M$ with nonzero leading principal submatrix $M_L$ (indices $0,\dots,m-1$) and trailing principal submatrix $M_R$ (indices $m+1,\dots,N-1$), the continued-fraction recurrence in `solve.cpp` lines 205–218 evaluates identically
   $$f_{\mathrm{mid}}(\omega) = M_{mm} - M_{m,m-1}(M_L^{-1})_{m-1,m-1} M_{m-1,m} - M_{m,m+1}(M_R^{-1})_{m+1,m+1} M_{m+1,m} = \frac{1}{(M^{-1})_{mm}} = \frac{\det(M)}{\det(M_L)\det(M_R)}. \tag{14}$$
   Thus $f_{\mathrm{mid}}$ captures all modes with $u_m \ne 0$, is blind to exact odd modes ($u_m = 0$), and has poles at zeros of $\det(M_L)$ or $\det(M_R)$. For a uniform profile with Dirichlet boundaries, the fundamental mode is $u(j) \propto \sin(\pi j/(N+1))$, whose amplitude at the `N/20` edge monitor approaches $\sin(\pi/20) \in [0.156434465040, 0.156434465041]$ (matching `solve.cpp`'s uniform test `edge = 0.156`).

### Proof

**(1)** Set $\xi = (r - r_*)/\rho^{*1/2}$, so $\rho^{*2} \partial_r^2 = \rho^* \partial_\xi^2$, and expand $\omega = \omega_0 + \rho^* \omega_1 + O(\rho^{*2})$. Substituting $D_0(r_* + \rho^{*1/2}\xi, \omega_0 + \rho^* \omega_1) = \rho^*\bigl[D_\omega \omega_1 + \frac{1}{2} D_{rr} \xi^2\bigr] + O(\rho^{*3/2})$ and $D_2(r, \omega) = D_2 + O(\rho^{*1/2})$ into (4) yields at $O(\rho^*)$ the complex Weber (harmonic-oscillator) eigenvalue problem:
$$\left[-D_2 \frac{d^2}{d\xi^2} + \frac{1}{2} D_{rr} \xi^2 + D_\omega \omega_1\right] u_0(\xi) = 0.$$
Trying $u_0(\xi) = e^{-\alpha \xi^2/2}$ gives $u_0''(\xi) = (\alpha^2 \xi^2 - \alpha) u_0(\xi)$, so cancelling $\xi^2$ fixes $\alpha^2 = D_{rr}/(2D_2)$ with $\operatorname{Re}(\alpha) > 0$ required for $L^2(\mathbb{R})$ decay (the condition $D_{rr}/D_2 \notin (-\infty, 0]$), and cancelling the constant term yields $D_2 \alpha + D_\omega \omega_1 = 0$, i.e., $\omega_1 = -D_2 \alpha / D_\omega$ with $\operatorname{Re}(\alpha) > 0$ (higher Hermite–Gauss modes replace $D_2 \alpha$ by $(2n+1) D_2 \alpha$). For $|u_0(x)|^2 = \exp(-\operatorname{Re}(\alpha)\,\rho^*\,x^2)$ with $x = \xi/\rho^{*1/2}$ in $\rho_i$ units, the Gaussian variance is $\sigma_x^2 = (2\rho^*\operatorname{Re}\alpha)^{-1}$, yielding $w_{\mathrm{rms}}$ in (13).

**(2)** At a real maximum $r_p$ of $\gamma_{\mathrm{loc}}(r) = \operatorname{Im}\omega_{\mathrm{loc}}(r)$, we have $\operatorname{Im}\omega_{\mathrm{loc}}'(r_p) = 0$. Expanding $\omega_{\mathrm{loc}}(r) = \omega_{\mathrm{loc}}(r_p) + a (r - r_p) + \frac{1}{2} b (r - r_p)^2 + \dots$ with $a = \operatorname{Re}\omega_{\mathrm{loc}}'(r_p) \in \mathbb{R}\setminus\{0\}$ and $\operatorname{Im}(b) < 0$ (strict local maximum of $\gamma_{\mathrm{loc}}$), the complex stationary point is $r_* - r_p \approx -a/b$, giving $\omega_0(r_*) - \omega_{\mathrm{loc}}(r_p) \approx -a^2/(2b)$, whose imaginary part is $\frac{a^2 \operatorname{Im}(b)}{2|b|^2} < 0$ strictly!

**(3)** Follows immediately from block Gaussian elimination on $M$ partitioned as $(L, \{m\}, R)$ and Cramer's rule $(M^{-1})_{mm} = \det(M_L)\det(M_R)/\det(M)$. The uniform Dirichlet box-mode value evaluates $\sin(\pi/20)$ in `flint.arb`. $\square$

### Verification Against All `1,728` Converged Global Modes & `8` Independent Complex-Saddle Benchmarks

- **Global coverage & fast-ion regime:** `1,728 / 2,160` `(profile, ky, fmode)` modes converge at all `7` $\rho^*$ values; all `432` failures occur at $k_y = 0.15$ where `local_gmax = 0`. Because every profile has $R/L_{nf}(0.5) = 2 A r_0 / w_f^2 = 3/w_f^2 \in \{4.6875, 12.0, 24.4898\}$ (all above the Theorem 2 crossover), **`864/864` (`100%`) have $\gamma_{\mathrm{glob}}^{\mathrm{kin}} > \gamma_{\mathrm{glob}}^{\mathrm{dil}}$ at every $\rho^*$**.
- **Exact $O(\rho^*)$ and $O(\rho^{*-1/2})$ scaling:** $\Delta\gamma(1/3200)/\Delta\gamma(1/6400)$ has median **`1.9941`** (`[1.3493, 2.0523]`; the `1.3493` minimum is explained by the complex-saddle gap below); $w_{\mathrm{rms}}(1/6400)/w_{\mathrm{rms}}(1/3200)$ has median **`1.4134`** (`[1.4128, 1.4136]`, matching $\sqrt{2} = 1.4142$).
- **When local reproduces global:** Number of modes out of `1,728` within `<1%`, `<5%`, `<10%` of `local_gmax`:
  - $\rho^* = 1/100$: `0`, `0`, `0`
  - $\rho^* = 1/200$: `0`, `0`, `733`
  - $\rho^* = 1/400$: `0`, `648`, `1,514`
  - $\rho^* = 1/800$: `0`, `1,512`, `1,728`
  - $\rho^* = 1/1600$: `577`, `1,728`, `1,728`
  - $\rho^* = 1/3200$: `1,486`, `1,728`, `1,728`
  - $\rho^* = 1/6400$: `1,718`, `1,728`, `1,728`
- **8 independent complex-saddle Weber benchmarks at $\rho^* = 1/6400$** (recomputed in `verify.py` directly from (13)):

| Sorted idx | Family | $k_y$ | `fmode` | $r_*$ | `local_gmax` | $\operatorname{Im}\omega_0(r_*)$ | $\operatorname{Im}\omega_1$ | $|\Delta\gamma|$ | $|\Delta\omega_r|$ | $w_{\mathrm{pred}}$ / $w_{\mathrm{num}}$ |
| :---: | --- | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `27` | `ICRH_He3_Maxw` | `0.25` | `dilution` | `0.49895+0.00587i` | `0.425475` | `0.424647` | `-6.2253` | `8.15e-7` | `1.37e-6` | `30.217 / 30.265` |
| `27` | `ICRH_He3_Maxw` | `0.35` | `kinetic` | `0.49791+0.00246i` | `0.661455` | `0.661279` | `-7.5173` | `1.95e-6` | `2.63e-6` | `29.715 / 29.741` |
| `69` | `ICRH_He3_Maxw` | `0.35` | `kinetic` | `0.50243-0.00151i` | `0.338174` | `0.338162` | `-5.3885` | `9.30e-7` | `1.24e-7` | `29.386 / 29.405` |
| `85` | `NBI_D_SD` | `0.35` | `dilution` | `0.49949+0.00156i` | `0.364995` | `0.364936` | `-5.5473` | `1.41e-6` | `4.08e-7` | `29.465 / 29.483` |
| `138` | `NBI_D_SD` | `0.35` | `kinetic` | `0.50011+0.00024i` | `0.641603` | `0.641602` | `-13.9817` | `4.93e-6` | `2.92e-7` | `21.567 / 21.587` |
| `163` | `alpha_SD` | `0.35` | `kinetic` | `0.50030+0.00065i` | `0.643672` | `0.643669` | `-7.4771` | `1.49e-6` | `3.80e-6` | `29.533 / 29.548` |
| `204` | `alpha_SD` | `0.25` | `dilution` | `0.49933+0.00241i` | `0.196434` | `0.196048` | `-8.7602` | `3.13e-6` | `1.55e-6` | `21.970 / 22.009` |
| `204` | `alpha_SD` | `0.35` | `kinetic` | `0.49922+0.00219i` | `0.360198` | `0.359791` | `-10.4498` | `3.91e-6` | `1.33e-6` | `21.534 / 21.571` |

The asymmetric complex-saddle gap at `idx = 27, ky = 0.25, dilution` (`nf0=0.05, wf=0.35, g1=7, wT=0.15, Zf=2`) is `0.425475 - 0.424647 = 0.000828`, lowering its apparent scaling ratio $\Delta\gamma(1/3200)/\Delta\gamma(1/6400)$ from `1.9970` (measured from $\operatorname{Im}\omega_0(r_*)$) to **`1.5383`** (measured from the real-axis `local_gmax`). Distinctly, the minimum apparent scaling ratio **`1.3493`** occurs on the four identical-dilution profiles `idx = 25, 61, 169, 205` at `ky = 0.25, dilution` (`nf0=0.05, wf=0.35, g1=4, wT=0.15, Zf=2`; `r* = 0.49780 + 0.00849i`, `local_gmax = 0.196434`, $\operatorname{Im}\omega_0(r_*) = 0.195075$), whose larger complex-saddle gap of **`0.001359`** shifts the ratio from `1.9988` (from $\operatorname{Im}\omega_0(r_*)$) to `1.3493` (from `local_gmax`). Both are verified directly in `verify.py`.

---

## 5. Theorem 4 — Cauchy–Rouché Certified Dispersion Verification & Dataset Integrity Audit

### Statement (1D Faddeeva Reduction & Cauchy–Rouché Root Certificate)

For any Maxwellian species with $\operatorname{Im}\omega > 0$, substituting $t = \sqrt{m_s/(2\tau_s)}\,v_\parallel$, $u = \sqrt{m_s/(2\tau_s)}\,v_\perp$, $B = 2 k_y \tau_s / Z_s$, $\gamma_t = k_\parallel \sqrt{2\tau_s/m_s}$, $p = \gamma_t/(2B)$, and $q(u) = \omega/B - \frac{1}{2} u^2$ factors the denominator as $-B(t - t_+)(t - t_-)$ with $t_\pm = -p \pm \sqrt{p^2 + q(u)}$, strictly off $\mathbb{R}$ for every real $u \ge 0$ (since $t_\pm \in \mathbb{R} \implies q(u) = -t_\pm^2 - 2pt_\pm \in \mathbb{R}$, contradicting $\operatorname{Im}\omega > 0$). Thus (2) reduces rigorously to a 1D integral evaluated via `flint.acb.integral` and the Faddeeva function $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$, with explicit tail bound for $u \ge 6$:
$$|\Delta S_s(\omega)| \le \frac{e^{-36}}{\operatorname{Im}\omega}\left[\frac{|\omega|}{\tau_s} + \frac{k_y}{Z_s}\bigl(|R/L_{ns}| + 39\,|R/L_{Ts}|\bigr)\right]. \tag{15}$$
For any $D$ holomorphic on $|z - w| \le R$ ($\operatorname{Im} w > R$) with $\sup_{|\zeta-w|=R} |D(\zeta)| \le M$ and $L_1 = (D(w+h)-D(w))/h$ ($0<|h|<R$), Cauchy's integral formula gives $|D'(w) - L_1| \le M|h|/[R(R-|h|)]$ and $|D(z) - D(w) - D'(w)(z-w)| \le M r^2/[R(R-r)]$ on $|z-w|=r<R$. Hence
$$|D(w)| + \left(|L_1 - L_{1,\mathrm{mid}}| + \frac{M|h|}{R(R-|h|)}\right)r + \frac{M r^2}{R(R-r)} < |L_{1,\mathrm{mid}}|\,r \tag{16}$$
certifies by Rouché's theorem a **unique simple root** of $D(z)=0$ inside the open disk $|z - w| < r$.

### Certified Roots ($k_y = 0.3, q = 1.4, R = 10^{-3}, r = 10^{-6}$)

| Case | Certified $\omega$ (`|z-w|<1e-6`) | `solve.cpp` output | Margin `rhs/lhs` | Status |
| --- | :---: | :---: | :---: | :---: |
| Pure ITG ($R/L_{Ti}=9, R/L_{ne}=2, \tau_e=1$) | `0.81323129 + 0.48030601i` | `0.813231 + 0.480306i` | `22.33x` | PASS (`|D(w)|<=3.87e-12`) |
| `ICRH` `dil` ($R/L_{Ti}=10, R/L_{ne}=2, n_f=0.08, R/L_{nf}=0, \tau_e=1.3$) | `0.80047263 + 0.60925254i` | `0.800473 + 0.609252i` | `17.85x` | PASS |
| `ICRH` `adi_true` (same, Boltzmann term restored) | `0.79194808 + 0.58625744i` | *(omitted by bug)* | `18.55x` | PASS (`-3.77%` vs `dil`) |
| `ICRH` `kin` (same, $\tau_f=10, m_f=1.2, Z_f=2$) | `0.80350553 + 0.58542493i` | `0.803506 + 0.585424i` | `18.36x` | PASS (`96.51%` Boltzmann share) |

### Complete Numerical & Code-Audit Findings (Reduced `solve.cpp` Baseline Only)

All four code/parameter/post-processing issues below (`fmode = 2`, Stix $E_c/T_e$, high-$k_y$ truncation, and $Q_{\mathrm{ml}}$) occur solely in **our own reduced `solve.cpp` baseline**, not in published PC-3146 simulations.

1. **Doubled-velocity-grid convergence (`2,268` checks at $k_y = 0.3$):** `(128,96)/(384,160)` vs `(256,192)/(768,320)` agrees to **0.0** printed difference across all `1,348/1,348` checks with $\gamma \ge 0.20$. All `4` `ok`-mismatches sit directly at the $G_{\min} = 0.02$ cutoff (`g2 ∈ [0.02002, 0.02207]`), and the worst relative discrepancy (`17.08%`) occurs at `gamma = 0.02238` due to direct Gauss–Legendre quadrature near the real-axis pole when $\gamma$ is small.
2. **High-$k_y$ truncation (`solve.cpp` baseline):** `5,292 / 18,144` (`29.2%`) pure and `5,206 / 18,144` (`28.7%`) kinetic spectra still have $\gamma(k_y = 1.2) > 0$.
3. **Mixing-length $Q_{\mathrm{ml}}$ pathology (`solve.cpp` baseline):** Weighting by $dk_y / k_y^3$ amplifies $k_y = 0.05$ by `8000x` vs $k_y = 1.0$, and `1,691` negative-$q_i$ entries yield `75` net-negative $Q_{\mathrm{ml}}$ spectra (`kin/dil` down to `-103.9` in `ICRH_He3_Maxw`). `Q_ml` is therefore unreliable as a heat-flux ratio without filtering and nonlinear saturation.
4. **Silent `fmode = 2` (`adiabatic == dilution`) bug (`solve.cpp` baseline):** Confirmed directly across all `18,144/18,144` raw local records (Theorem 1).
5. **Stix $E_c/T_e$ rounding (`solve.cpp` baseline):** `32.1` vs `33.025` (`2.80%`) for alphas; `16.1` vs `16.513` (`2.50%`) for NBI D (Theorem 1).
6. **Non-MeV minority edge case:** `ICRH_He3_Maxw` with $\tau_f = 10$ at $T_i = 10$ keV corresponds to $T_f = 100$ keV (not MeV-range).
7. **Tamper resistance:** `7/7` synthetic corruptions rejected directly by the verifier's real checking routines (`verify_shards` on a corrupt shard file digest; `verify_theorem_1` on a flipped `adi_eq_dil` flag; `sd_moments_cert` ball excluding perturbed `alpha_SD` $\mathcal{G}_f$; `verify_theorem_2` on a mutated `ICRH` $\omega_r > 0$ sign disagreement; `verify_theorem_3` on a mutated global $\rho^*=1/6400$ eigenvalue; `verify_theorem_2` on a violated $R/L_{nf}=0$ $q_f<0$ invariant; and Cauchy–Rouché rejecting a false shifted root disk for pure ITG).

---

## 6. Verified Primary-Source Literature Audit, Novelty Boundary & Gap Matrix

Only bibliographic metadata verified via Crossref and full text directly opened (`arXiv:1801.00664`, `arXiv:2605.10694v1`, `arXiv:2606.15965v1`) are cited in detail; no equation numbers from papers whose full text was not opened (including Citrin & Mantica 2023, whose metadata and abstract were verified via Crossref because automated access to IOPscience returned a non-article Search page) are quoted.

### Positioning Relative to Wilkie et al. (2018), Di Siena et al. (2018, 2019), and Citrin & Mantica (2023)

- **What is already established in prior work:** Wilkie et al. (*Nucl. Fusion* **58**, 082024, 2018; `arXiv:1801.00664v3`, opened HTML) already defines in Sec. 2.1 the effective temperature $T_f^* \equiv -n_f \bigl[\int (\partial F_{0f}/\partial \mathcal{E})\, d^3\mathbf{v}\bigr]^{-1}$ (which matches $T_{\mathrm{eff},f} = T_i \mathcal{G}_f^{-1}$ in Theorem 1(1)), derives in Sec. 3.3 Eq. (14) a high-energy circular-geometry Maxwellian response function $R_{jf}$ (assuming $\omega \ll \omega_{df}$), and derives in Sec. 3.4 Eq. (15) the effective temperature ratio
  $$\tau_{\mathrm{eff}} = \frac{n_e}{n_i}\left(\frac{T_i}{T_e} + Z_f^2 \frac{n_f}{n_e} \frac{T_i}{T_f^*} - R_{0f}\right).$$
  At $R_{0f} = 0$, this equals $(n_e/n_i)\tau_{e,\mathrm{eff}}^{-1}$ and therefore **contains** Theorem 1(2)'s static Boltzmann shift Eq. (6) (with dilution absorbed into $\tau_{\mathrm{eff}}$). Di Siena et al. (2018, `aaaf26`; 2019, `1.5087203`) develop linear and nonlinear gyrokinetic characterization of fast-ion–ITG resonant stabilization in JET-like plasmas (verified via Crossref metadata and, for 2019, Crossref abstract), and Citrin & Mantica (2023, `acab2b`) review experimental observations, gyrokinetic modelling, theoretical understanding, and open questions across fast-ion turbulence stabilization (verified via Crossref metadata and abstract; full text not opened).
- **What is new in this partial-result package (within the reduced electrostatic, uniform-$k_\parallel$, $R/L_{Tf}=0$ baseline `solve.cpp`):**
  1. **Certified enclosures & baseline audit (Theorem 1):** Rigorous `flint.acb.integral` enclosures with explicit $s \ge 8$ analytic tail bounds for the smoothed `erfc` slowing-down $\mathcal{G}_f$ and $T_{\mathrm{eff},f}/T_i$, certified Stix (1972) 50–50 D–T $E_c/T_e$ discrepancy intervals, exact rational quasineutrality counts, and quantification of the silent `fmode = 2` bug in our own `solve.cpp` baseline (Eq. (6) itself is **not** claimed as new beyond Wilkie et al. Eq. (15)).
  2. **Exact finite-$\gamma$ / finite-$k_\parallel$ sign-reversal proofs (Theorem 2):** Without invoking the high-energy $\omega \ll \omega_{df}$ expansion of Wilkie et al. Eq. (14), Theorem 2 proves the finite-$\gamma$ identity (7)–(8), the completed-square paraboloid resonant-surface domain $\omega_r > -k_\parallel^2 Z_f/(4k_y m_f)$, the exact velocity-independent marginal Maxwellian threshold $(R/L_{nf})_{\mathrm{res}}^{\mathrm{Maxw}} = Z_f \omega_r/(k_y \tau_f)$ at $R/L_{Tf}=0$, the slowing-down resonant-band bracket (12) and unimodal bulk bound $2^{-1/3} Z_f (\omega_r/k_y)/E_c$, and exhaustive raw-shard verification explaining both all `65` per-$k_y$ $R/L_{nf}=0$ cases with $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{dil}}$ (reactive shift, `qf < 0`) and the finite-$\gamma$ smearing flip of `90/94` $R/L_{nf}=0, \omega_r<0$ `ICRH` modes.
  3. **Complex-Weber finite-$\rho^*$ asymptotics & complex-saddle gap (Theorem 3):** Explicit $O(\rho^*)$ expansion $\omega_{\mathrm{glob}}(\rho^*) = \omega_0(r_*) - \rho^* D_2 \alpha / D_\omega + O(\rho^{*2})$ ($\operatorname{Re}\alpha > 0$) and RMS width law for the 1D radial-envelope ODE (4), proof and quantitative verification of the non-vanishing asymmetric complex-saddle gap (`0.000828` at `idx=27` and `0.001359` at `idx=25, 61, 169, 205`), and central Schur-complement identity / odd-mode blind spot.
  4. **Certified roots & lossless raw-shard reproducibility (Theorem 4):** Cauchy–Rouché `flint.acb` 1D-Faddeeva uniqueness certificates for four roots, standalone `solve.cpp` + all 16 lossless gzip-9 raw shards + byte-exact `regenerate_summary.py`, and `7/7` tamper tests exercising the verifier directly.

None of these results supersede the richer gyrokinetic physics (full equilibrium geometry, electromagnetic $\beta$, nonlinear zonal flows, $R/L_{Tf}$, pitch-angle anisotropy, and experiment comparisons) established in Wilkie et al. (2018), Di Siena et al. (2018, 2019), and Citrin & Mantica (2023).

| Physics ingredient | Full burning-plasma `PC-003146` literature | `solve.cpp` 16-shard scan |
| --- | --- | --- |
| Electromagnetic $\beta$, $A_\parallel$, $\delta B_\parallel$ | Included; 20–30% EM $\beta$-stabilization in JET D–T #99896 (Di Siena et al. 2025, `adeac0`; Citrin et al. 2013) | **Omitted** (strictly electrostatic) |
| Weak alpha-driven TAEs & nonlinear zonal flows | Primary mechanism yielding up to 25% total $P_\alpha$ enhancement (TAE activity localized at $\rho_{\mathrm{tor}}\approx 0.3$) in SPARC & up to 18% total $P_\alpha$ enhancement (TAE activity at $\rho_{\mathrm{tor}}\approx 0.5$) in ITER (Di Siena et al. 2026b, `2605.10694v1`); ~9× flux drop at $r/a=0.35$ in ARC ($\langle Q_{DT}^c/Q_{GB}\rangle = 1.601 \to 0.171$, Hall et al. 2026, `2606.15965v1` Sec. 4.2) | **Omitted** (linear, no zonal flows, no Alfvén modes) |
| Matched-source / thermalized-alpha controls | Self-consistent alpha heating retained in both runs (GENE–Tango, `2605.10694v1`); artificially thermalized alphas in CGYRO (`2606.15965v1` Sec. 4.2) | Dilution & **buggy** adiabatic (`== dilution`); no thermalized-alpha control |
| Fast-ion $R/L_{Tf}$, slowing-down & pitch angle | Slowing-down moments in `2605.10694v1`; effective Maxwellian in `2606.15965v1` Sec. 4.3 (noting constant alpha $T$-gradient under slowing-down) | Isotropic slowing-down & Maxwellian; $R/L_{Tf} = 0$ identically |
| Magnetic shear, ballooning, trapped electrons | Full equilibrium geometry & kinetic electrons (`adeac0`, `ae46af`, `2605.10694v1`, `2606.15965v1`) | Uniform $k_\parallel R = 1/(2q)$, zero shear, adiabatic electrons |
| Local-vs-global $\rho^* \to 0$ limit | Explicitly flagged as open with fast ions in Hall et al. (2026, `2606.15965v1` Sec. 5, citing Candy et al. 2004); foundational global ITG theory in Romanelli & Zonca (1993) and Connor, Taylor & Wilson (1993) | Solved for 1D radial-envelope ODE (Theorem 3: $O(\rho^*)$ Weber law + complex saddle gap) |

### Verified References

1. M. Yoshida et al., *Transport and confinement physics: Chapter 2 of the special issue: on the path to tokamak burning plasma operation*, Nucl. Fusion **65**, 033001 (2025), [doi:10.1088/1741-4326/ad8ced](https://doi.org/10.1088/1741-4326/ad8ced).
2. A. Di Siena, J. Garcia, G. Merlo, A. Bañón Navarro, F. Sheffield, E. Poli, et al., *Understanding turbulence suppression in JET D–T plasma with highly energetic fast ions via global gyrokinetic GENE simulations*, Nucl. Fusion **65**, 086019 (2025), [doi:10.1088/1741-4326/adeac0](https://doi.org/10.1088/1741-4326/adeac0).
3. A. Di Siena, C. Bourdelle, A. Bañón Navarro, G. Merlo, T. Görler, E. Fransson, et al., *First global gyrokinetic profile predictions of ITER burning plasma*, Nucl. Fusion **66**, 046001 (2026), [doi:10.1088/1741-4326/ae46af](https://doi.org/10.1088/1741-4326/ae46af).
4. A. Di Siena, A. Bañón Navarro, P. Rodriguez-Fernandez, N. T. Howard, X. Wang, J. Wright, et al., *How Fusion-Born Alpha Particles Suppress Microturbulence in Burning Plasmas*, arXiv:2605.10694v1 (2026), <https://arxiv.org/abs/2605.10694>.
5. J. Hall, N. T. Howard, P. Rodriguez-Fernandez, R. A. Tinguely, I. Sfiligoi, J. Ruiz-Ruiz, J. C. Hillesheim, A. Creely, E. A. Belli, and J. Candy, *Impact of energetic alpha particles on core turbulence in an ARC-class fusion power plant*, arXiv:2606.15965v1 (2026), <https://arxiv.org/abs/2606.15965> (Sec. 4.2, Sec. 4.3, Sec. 5 opened directly).
6. J. Citrin, F. Jenko, P. Mantica, D. Told, C. Bourdelle, J. Garcia, J. W. Haverkort, G. M. D. Hogeweij, T. Johnson, and M. J. Pueschel, *Nonlinear Stabilization of Tokamak Microturbulence by Fast Ions*, Phys. Rev. Lett. **111**, 155001 (2013), [doi:10.1103/PhysRevLett.111.155001](https://doi.org/10.1103/PhysRevLett.111.155001).
7. A. Di Siena, T. Görler, H. Doerk, E. Poli, and R. Bilato, *Fast-ion stabilization of tokamak plasma turbulence*, Nucl. Fusion **58**, 054002 (2018), [doi:10.1088/1741-4326/aaaf26](https://doi.org/10.1088/1741-4326/aaaf26).
8. A. Di Siena, T. Görler, E. Poli, R. Bilato, H. Doerk, and A. Zocco, *Resonant interaction of energetic ions with bulk-ion plasma micro-turbulence*, Phys. Plasmas **26**, 052504 (2019), [doi:10.1063/1.5087203](https://doi.org/10.1063/1.5087203).
9. S. Mazzi et al., *Enhanced performance in fusion plasmas through turbulence suppression by megaelectronvolt ions*, Nat. Phys. **18**, 776–782 (2022), [doi:10.1038/s41567-022-01626-8](https://doi.org/10.1038/s41567-022-01626-8).
10. T. H. Stix, *Heating of toroidal plasmas by neutral injection*, Plasma Phys. **14**, 367–384 (1972), [doi:10.1088/0032-1028/14/4/002](https://doi.org/10.1088/0032-1028/14/4/002).
11. F. Romanelli and F. Zonca, *The radial structure of the ion-temperature-gradient-driven mode*, Phys. Fluids B **5**, 4081–4089 (1993), [doi:10.1063/1.860576](https://doi.org/10.1063/1.860576).
12. J. W. Connor, J. B. Taylor, and H. R. Wilson, *Shear damping of drift waves in toroidal plasmas*, Phys. Rev. Lett. **70**, 1803–1805 (1993), [doi:10.1103/PhysRevLett.70.1803](https://doi.org/10.1103/PhysRevLett.70.1803).
13. J. Candy, R. E. Waltz, and W. Dorland, *The local limit of global gyrokinetic simulations*, Phys. Plasmas **11**, L25–L28 (2004), [doi:10.1063/1.1695358](https://doi.org/10.1063/1.1695358).
14. F. Johansson, *Arb: Efficient Arbitrary-Precision Midpoint-Radius Interval Arithmetic*, IEEE Trans. Comput. **66**, 1281–1292 (2017), [doi:10.1109/TC.2017.2690633](https://doi.org/10.1109/TC.2017.2690633).
15. G. J. Wilkie, A. Iantchenko, I. G. Abel, E. Highcock, and I. Pusztai, *First principles of modelling the stabilization of microturbulence by fast ions*, Nucl. Fusion **58**, 082024 (2018), [doi:10.1088/1741-4326/aab727](https://doi.org/10.1088/1741-4326/aab727), [arXiv:1801.00664](https://arxiv.org/abs/1801.00664) (Sec. 2.1, Sec. 3.3 Eq. (14), Sec. 3.4 Eq. (15), and Conclusion opened directly in `v3` HTML).
16. J. Citrin and P. Mantica, *Overview of tokamak turbulence stabilization by fast ions*, Plasma Phys. Control. Fusion **65**, 033001 (2023), [doi:10.1088/1361-6587/acab2b](https://doi.org/10.1088/1361-6587/acab2b) (bibliographic metadata and abstract verified via Crossref; full text not opened because automated IOPscience fetch returned a non-article Search page).
