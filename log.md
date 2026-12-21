# PC-3146 Work Log

## 1. Overlap & Input Harvest
- Confirmed zero overlap for `PC-003146` in `commons_contributions.json` (substring `3146` appeared only in unrelated arXiv IDs) and in public repository issues (`PC-3146`, `PC-003146`, `energetic ions ITG`).
- Read full `PC-003146` specification, `settled` entries, and `still_open` clause from `problem.json` / `commons_founding.json`.
- Harvested all 16 completed production shards (`results_0..15.json`, 52.05 MB raw, `18,144` local points + `216` global profiles = `18,360` items, `2,268` doubled-grid convergence checks, wall time `193.8–284.0 s` per shard, `3,694.8 s` total).
- Executed `solve 0 1 test` baseline checks (verified ion normalization `sumG = 1.00000000`, slowing-down `T_eff/T_i = 66.375` and `26.592`, split invariance, and uniform-profile box-mode `edge = 0.156`).

## 2. Code & Data Audit Findings
- **Critical bug caught (`fmode = 2`):** In `solve.cpp` lines 107 and 127, `mf` is `nullptr` whenever `L.fmode != 0`, disabling the Boltzmann fast-ion term `Z_f^2 n_f sumG`. Verified `adiabatic == dilution` on `18,144 / 18,144` local records. Recomputed true `fmode = 2` across all `3,024` $R/L_{nf}=0$ points at $k_y = 0.3$: static Boltzmann shielding explains a median `94.61%` (`alpha_SD`), `94.19%` (`NBI_D_SD`), and `90.57%` (`ICRH_He3_Maxw`) of the apparent shift vs. dilution, with max `(gd - ga)/gd = 20.94%` (`ICRH`), `12.79%` (`alpha_SD`), and `2.88%` (`NBI_D_SD`).
- **Stix $E_c/T_e$ check:** `solve.cpp` uses `32.1` (`alpha_SD`) and `16.1` (`NBI_D_SD`), matching $14.8 A_f (1/2.5)^{2/3}$ rather than 50–50 D–T $14.8 A_f (5/12)^{2/3}$ (`33.025` and `16.513`; `2.80%` and `2.50%` lower).
- **Quasineutrality audit:** Exact `fractions.Fraction` check found `5,328 / 18,144` points with inverted main-ion density gradient $R/L_{ni} < 0$ and `144` points where dilution destabilizes vs. pure plasma (`dil/pure` up to `1.041301`) by lowering $R/L_{ni}$ and raising $\eta_i$.
- **Convergence & truncation:** All `1,348 / 1,348` doubled-grid checks with $\gamma \ge 0.20$ agree to `0.0` printed difference; all `4` `ok`-mismatches lie at the $G_{\min}=0.02$ cutoff (`g2 ∈ [0.02002, 0.02207]`); max low-$\gamma$ relative error is `17.08%`. High-$k_y$ truncation leaves `5,292` pure and `5,206` kinetic spectra unstable at $k_y = 1.2$; `75` kinetic spectra yield net negative $Q_{\mathrm{ml}}$ due to `1,691` negative-$q_i$ entries and $1/k_y^3$ weighting.
- **Physics-gap audit:** Model is strictly electrostatic, zero-shear, uniform $k_\parallel R = 1/(2q)$, adiabatic-electron, linear, with $R/L_{Tf} = 0$, no EM $\beta$/TAE coupling, no zonal flows, and no flux-matched profile evolution.

## 3. Theorems & Certified Verification
- Proved Theorems 1–4 (`proof.md`), including elementary slowing-down positivity and unimodal bulk bound $2^{-1/3}/E_c$, exact Maxwellian threshold $(R/L_{nf})_{\mathrm{res}}^{\mathrm{Maxw}} = Z_f\omega_r/(k_y\tau_f)$ (`0` disagreements on all $\omega_r>0$ `ICRH_He3_Maxw` kinetic modes; `44,449/44,449` $q_f<0$ at $R/L_{nf}=0, \omega_r>0$; `225,283/225,283` $q_f>0$ at $R/L_{nf}\ge 2$; `65/65` $R/L_{nf}=0$ `per-ky` $\gamma_{\mathrm{kin}}>\gamma_{\mathrm{dil}}$ cases have $q_f<0$), complex Weber $O(\rho^*)$ asymptotics with complex-saddle gap (`0.000828` at `idx=27, ky=0.25, dilution`; max error `4.931e-6` in $\gamma$ and `3.803e-6` in $\omega_r$ at $\rho^*=1/6400$), and 1D Faddeeva Cauchy–Rouché root certification.
- Caught and fixed two implementation details during verification: (a) replaced bounding-box Rouché with a tighter Cauchy–Taylor disk bound (`R=1e-3, r=1e-6`) yielding `17.85x–22.33x` margins; (b) fixed `RLn = 2` to `RLni = 2/0.84` in the certified `ICRH` benchmark check.

## 4. Literature Verification
- Verified Crossref metadata for all 14 cited papers (`ad8ced`, `adeac0`, `ae46af`, Citrin 2013, Di Siena 2018 & 2019, Mazzi 2022, Stix 1972, Romanelli & Zonca 1993, Connor–Taylor–Wilson 1993, Candy–Waltz–Dorland 2004, Johansson 2017). Note: Crossref corrected `10.1063/1.5087203` to article `052504` and `Candy et al. 2004` to `10.1063/1.1695358`.
- Downloaded and directly inspected full HTML of `arXiv:2605.10694v1` and `arXiv:2606.15965v1` (Sec. 4.2, Sec. 4.3, Sec. 5).

## 5. Packaging & Determinism
- Built 5 deterministic (`mtime=0`, `compresslevel=9`) gzipped shards totaling `1.93 MB` in `data/`.
- `sh verify.sh` completed in ~11.7 s with `EXIT=0`, `95` nondegenerate `flint.arb`/`acb` intervals, `7/7` tamper tests rejected, and byte-exact replay (`check_output.txt` SHA-256 `f79ce75901a282c7a05cf2ee65b554d385a46209edadac6e3a8e74930314b787`).
- Privacy, CRLF, and trailing-whitespace scans run on every package file and decompressed `.json.gz` shard.

## 6. Post-Audit Fixes
- Fixed Theorem 2(3) resonant-surface domain by completing the square: $\min_{\mathbf{v}}(\omega_{df} + k_\parallel v_\parallel) = -k_\parallel^2 Z_f/(4k_y m_f)$, so $\Sigma$ is nonempty iff $\omega_r > -k_\parallel^2 Z_f/(4k_y m_f)$ for $k_\parallel \ne 0$ (and $\omega_r > 0$ for $k_\parallel = 0$). Verified empirically across all $\omega_r < 0$ kinetic modes in the 16-shard harvest (`ICRH_He3_Maxw` min margin `+0.064369` over `302`, `alpha_SD` `+0.035435` over `286`, `NBI_D_SD` `+0.041318` over `302`).
- Relabeled Theorem 4 table header `Margin lhs/rhs` $\to$ `Margin rhs/lhs` to match Eq. (16).
- Replaced ambiguous $-\rho^*\sqrt{D_2 D_{rr}/2}/D_\omega$ with $-\rho^* D_2 \alpha / D_\omega$ ($\alpha = \sqrt{D_{rr}/(2D_2)}$, $\operatorname{Re}\alpha > 0$) in `proof.md` and `README.md`.
- Routed tamper tests `T1`, `T2`, and `T5` directly through `verify_shards`, `verify_theorem_1`, and `verify_theorem_3` in `verify.py`.
- Applied all polish items: docstring `"8 modes across 6 diverse profiles"`, equal-Coulomb-logarithm caveat for Stix (1972), bulk-vs-$\operatorname{erfc}$ clarification for Theorem 2(4), tightened `arXiv:2605.10694v1` wording, tighter `[0, u]` tail balls in `sd_moments_cert`, and exact even-$n$ median averaging in `verify_theorem_1` (`NBI_D_SD` `med_rel_gd_ga_pct`: `0.1056` $\to$ `0.1054`).
