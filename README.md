# PC-3146: Certified Dispersion Analysis, Fast-Ion Sign-Reversal Laws, Finite-$\rho^*$ Complex-Weber Asymptotics, and Audit of a 16-Shard Linear Kinetic ITG Scan (Partial Result)

**Problem:** `PC-003146` (*Stabilization of ion-temperature-gradient turbulence by MeV-range fast ions and alpha particles in burning plasmas*, `plasma` / `kinetic-and-dense-plasmas`).
**Claim type:** `partial_result` (rigorous analytical and interval-certified characterization of the reduced electrostatic linear kinetic local + 1D radial-envelope baseline; leaves the full electromagnetic, nonlinear, flux-matched burning-plasma problem open).

## Scope

- **Proved and certified in this package:**
  - **Theorem 1:** Strict positivity and exact effective-temperature enclosures (`flint.acb.integral` with explicit $s \ge 8$ analytic tail bounds) for Maxwellian and smoothed slowing-down distributions (acknowledging Wilkie et al. 2018 Sec. 2.1 defines $T_f^*$ and Sec. 3.4 Eq. (15) contains Eq. (6)'s static Boltzmann shift at $R_{0f}=0$); exact proof and raw-shard quantification of the silent `fmode = 2` (`adiabatic == dilution`) bug in our own reduced `solve.cpp` baseline across all `18,144/18,144` local records; exact Stix (1972) 50–50 D–T $E_c/T_e$ discrepancy; exact rational quasineutrality audit ($R/L_{ni} < 0$ on `5,328/18,144` points; `dil/pure > 1` on `144` points via $\eta_i$ destabilization); and a full `ky = 0.3` $R/L_{nf} = 0$ true-adiabatic audit showing static Boltzmann shielding accounts for a median `94.6%` (`alpha_SD`), `94.2%` (`NBI_D_SD`), and `90.6%` (`ICRH_He3_Maxw`) of the apparent kinetic stabilization.
  - **Theorem 2:** Exact electrostatic ambipolarity $Z_i\Gamma_i + Z_f\Gamma_f = 0$, exact finite-$\gamma$ fast-ion energy-exchange identity, unconditional $k_\parallel = 0$ damping for $R/L_{nf} \le 0$, exact Sokhotski–Plemelj universal threshold $(R/L_{nf})_{\mathrm{res}}^{\mathrm{Maxw}} = Z_f \omega_r / (k_y \tau_f)$ on $\omega_r > \omega_{\min} = -k_\parallel^2 Z_f/(4k_y m_f)$ (verified with `0` disagreements across every $\omega_r > 0$ `ICRH_He3_Maxw` kinetic mode; all `90` $\omega_r < 0$ disagreements sit at $R/L_{nf}=0$ where finite-$\gamma > 0$ smearing across $\Omega > 0$ flips the $\gamma\to 0^+$ positive prediction), exact slowing-down resonant energy band and unimodal bulk bound $2^{-1/3} Z_f (\omega_r/k_y) / E_c$, `0` exceptions across `44,449` ($\omega_r > 0$, $R/L_{nf} = 0$, $q_f < 0$) and `225,283` ($R/L_{nf} \ge 2$, $q_f > 0$) modes, and exact reactive-shift explanation of all `65` `per-ky` $R/L_{nf} = 0$ cases with $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{dil}}$ (`65/65` have $q_f < 0$).
  - **Theorem 3:** Exact complex Weber / saddle-point $O(\rho^*)$ global-to-local asymptotic expansion $\omega_{\mathrm{glob}}(\rho^*) = \omega_0(r_*) - \rho^* D_2 \alpha / D_\omega + O(\rho^{*2})$ (with $\alpha = \sqrt{D_{rr}/(2D_2)}$, $\operatorname{Re}\alpha > 0$) and RMS width $w_{\mathrm{rms}}(\rho^*) = (2\rho^*\operatorname{Re}\alpha)^{-1/2}(1+O(\rho^{*1/2}))$, proof of the non-vanishing complex-saddle gap $\operatorname{Im}\omega_0(r_*) < \max_{r\in\mathbb{R}}\gamma_{\mathrm{loc}}(r)$ for asymmetric fast-ion profiles (`0.000828` at `idx=27, ky=0.25, dilution`, ratio `1.5383` vs `1.9970`; `0.001359` on the four minimum-ratio profiles `idx=25, 61, 169, 205`, ratio `1.3493` vs `1.9988`), central Schur-complement identity and blind spot, exact uniform box-mode edge $\sin(\pi/20)$, and verification against all `1,728/2,160` converged global modes plus `8` independent complex-saddle Weber benchmarks (max `1/6400` error `4.931e-6` in $\gamma$ and `3.803e-6` in $\omega_r$).
  - **Theorem 4:** Cauchy–Rouché certified `flint.acb` 1D-Faddeeva verification of the pure-ITG test root (`0.81323129 + 0.48030601i`, margin `22.33x`) and the worst-case `ICRH_He3_Maxw` (`RLTi=10, RLne=2, nf=0.08, RLnf=0, tau_e=1.3, q=1.4`) triplet (`dil`, `adi_true`, `kin`; margins `17.85x–18.55x`; Boltzmann share `96.51%`), complete `2,268`-item doubled-grid convergence audit (`4` mismatches all inside $\gamma \in [0.020, 0.023)$; `0.0` discrepancy across all `1,348` checks with $\gamma \ge 0.20$), high-$k_y$ truncation (`5,292` pure / `5,206` kinetic still unstable at $k_y = 1.2$), `75` net-negative $Q_{\mathrm{ml}}$ spectra, and `7/7` tamper tests rejected. All four code/parameter/post-processing issues (`fmode=2`, Stix $E_c/T_e$, high-$k_y$ truncation, $Q_{\mathrm{ml}}$) occur solely in our own reduced `solve.cpp` baseline, not in published `PC-3146` simulations.
- **Explicitly left open:** Answering `PC-003146` in full for burning-plasma scenarios (ITER, SPARC, ARC) requires electromagnetic gyrokinetics ($A_\parallel$, $\delta B_\parallel$, finite $\beta$, $\beta'$), nonlinear zonal-flow and TAE cross-scale coupling, trapped kinetic electrons, magnetic shear / ballooning geometry, fast-ion temperature gradients $R/L_{Tf}$ and pitch-angle anisotropy, flux-matched profile evolution with self-consistent alpha self-heating retained in thermalized-alpha controls, and finite-$\rho^*$ global-vs-local gyrokinetic convergence.

## Key Summary Numbers

| Quantity | Value |
| --- | --- |
| Source reduced-baseline scan archived | 16 lossless shards (`data/raw_shards/results_0..15.json.gz`), `9.26 MB` gz9 / `52.05 MB` raw (`18,144` local + `216` global = `18,360` items) |
| Silent `adiabatic == dilution` bug (own `solve.cpp`) | `18,144 / 18,144` local records identical (`mf == nullptr` when `fmode != 0`), verified directly from raw shards |
| True adiabatic Boltzmann share at `ky=0.3`, $R/L_{nf}=0$ | Median `94.61%` (`alpha_SD`), `94.19%` (`NBI_D_SD`), `90.57%` (`ICRH_He3_Maxw`); max `(gd-ga)/gd = 20.94%` |
| Fast-ion $q_f$ sign law ($R/L_{nf}=0$, $\omega_r > 0$) | `44,449 / 44,449` have $q_f < 0$ (`0` exceptions) |
| Fast-ion $q_f$ sign law ($R/L_{nf}\ge 2$) | `225,283 / 225,283` have $q_f > 0$ (`0` exceptions) |
| Maxwellian threshold `sign(qf) == sign(RLnf - 2*wr/(ky*tau_f))` | `0` disagreements across all $\omega_r > 0$ `ICRH_He3_Maxw` kinetic modes (`90` only for $\omega_r < 0$) |
| Global modes converged / failed (`ky=0.15`, `local_gmax=0`) | `1,728 / 432` across `216` profiles; `864/864` have $\gamma_{\mathrm{kin}} > \gamma_{\mathrm{dil}}$ at every $\rho^*$ |
| Global-to-local $\Delta\gamma(1/3200)/\Delta\gamma(1/6400)$ | Median `1.9941` ($O(\rho^*)$ Weber law); $w(1/6400)/w(1/3200)$ median `1.4134` ($\approx\sqrt{2}$) |
| Modes within `<5%` of local (`rho*=1/100, 1/400, 1/800, 1/6400`) | `0/1728`, `648/1728`, `1512/1728`, `1728/1728` |
| Cauchy–Rouché certified pure-ITG & ICRH roots | `4/4` PASS (margins `17.85x–22.33x`, `|D(w)| <= 3.87e-12` on pure ITG) |

## Files

- `proof.md` — full proofs of Theorems 1–4, ruthless `solve.cpp` and dataset audit (clearly scoped to our own reduced baseline), primary-source literature comparison (including Wilkie et al. 2018 and Citrin & Mantica 2023), and honest partial-result scope.
- `solve.cpp` — standalone C++ source of the reduced electrostatic linear kinetic ITG baseline (SHA-256 matches `data/raw_shards_manifest.json.gz`).
- `regenerate_summary.py` — standalone script verifying `solve.cpp` and all 16 lossless raw shards, recomputing `18,144/18,144` `fmode = 2` equality, all Theorem 2 totals, and all $\omega_r - \omega_{\min}$ margins directly from per-$k_y$ records, and regenerating `data/local_summary_18144.json.gz` byte-for-byte (`--write`).
- `verify.py` — standalone verifier using `flint.arb`/`flint.acb` (outward-rounded `arf.man_exp()` $\to$ `Decimal`), `fractions.Fraction`, `numpy`, and `scipy`, invoking `regenerate_summary.py` and including `7/7` tamper-resistance tests.
- `verify.sh` — single-threaded deterministic wrapper around `verify.py`.
- `check_output.txt` — exact stdout of `sh verify.sh` (`EXIT=0`, `SUMMARY_JSON "status": "PASS"`).
- `data/raw_shards/results_0..15.json.gz` — all 16 lossless deterministic (`mtime=0`, gzip-9) raw simulation shards (`9.26 MB` total; uncompressed byte counts and SHA-256 digests match `data/raw_shards_manifest.json.gz`).
- `data/local_summary_18144.json.gz` — deterministic (`mtime=0`) columnar summary of all `18,144` local grid points (`1.25 MB`; byte-exact output of `regenerate_summary.py`).
- `data/global_profiles_216.json.gz` — deterministic lossless bundle of all `216` global profiles (`0.63 MB`).
- `data/conv_checks_2268.json.gz` — deterministic lossless bundle of all `2,268` doubled-grid convergence checks (`37 KB`).
- `data/local_benchmarks_full.json.gz` — full 24-$k_y$ spectra for `23` representative/extreme benchmark records plus `solve.cpp` test baseline values (`11 KB`).
- `data/raw_shards_manifest.json.gz` — byte counts and SHA-256 digests of the 16 raw shards, `solve.cpp`, and `problem.json` (`1.2 KB`).
- `log.md` — factual audit, derivation, and verification log.
- `candidate.json` — structured result summary, shard hashes, and verified primary-source citations.

## Reproduction

```sh
python3 regenerate_summary.py   # optional standalone raw-shard regeneration check (~3.5 s)
sh verify.sh                    # full verifier incl. raw-archive check + Arb + Rouché + 7/7 tamper (~15 s)
```

Requires Python 3 with `python-flint`, `numpy`, and `scipy`. Runs self-contained and single-threaded, printing `SUMMARY_JSON` with `"status": "PASS"` and matching `check_output.txt` byte-for-byte.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
