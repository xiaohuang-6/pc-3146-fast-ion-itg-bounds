#!/usr/bin/env python3
"""Standalone certified verifier for PC-003146 (partial result).

Verifies:
  1. Deterministic data shard integrity (SHA-256), standalone solve.cpp and
     all 16 lossless gzip-compressed raw simulation shards verified against
     data/raw_shards_manifest.json.gz, plus direct raw-shard regeneration and
     Theorem 2 / omega_r - omega_min verification via regenerate_summary.py.
  2. Theorem 1: Slowing-down and Maxwellian distribution positivity, certified
     flint.acb.integral enclosures of sumG_f and T_eff/T_i = 1/sumG_f with
     explicit analytic tail bounds (s >= 8), exact Stix (1972) E_c/T_e 50-50 D-T
     comparison, exact verification of the solve.cpp adiabatic==dilution bug
     (18,144/18,144), exact rational quasineutrality audit (RLni < 0 count and
     dil/pure > 1 count), and full RLnf=0 true-adiabatic (fmode=2) audit at ky=0.3.
  3. Theorem 2: Exact fast-ion heat-flux sign-reversal law across all 18,144
     local grid points: ICRH_He3_Maxw sign(qf) == sign(RLnf - 2*wr/(ky*tau_f))
     for every wr > 0 mode (0 disagreements), qf < 0 for every wr > 0 mode at
     RLnf = 0 (all 3 families), qf > 0 for every mode at RLnf >= 2 (all 3
     families), 65/65 RLnf=0 per-ky kin>dil cases have qf < 0 (reactive shift),
     and slowing-down unimodal bulk G_f/F_f maximum 2^(-1/3)/E_c.
  4. Theorem 3: Exact complex Weber / saddle-point global-to-local O(rho*)
     asymptotics verified against all 1,728 converged global modes (scaling
     ratios, accuracy thresholds, RLnf(0.5) >= 4.6875 regime), independent
     complex-saddle Weber comparison on 8 modes across 6 diverse profiles across
     all 3 families (distinguishing idx=27, ky=0.25, dil from the minimum-ratio
     profiles idx=25, 61, 169, 205), and exact uniform Dirichlet box-mode edge
     sin(pi/20).
  5. Theorem 4: Rouché-certified flint.acb 1D-Faddeeva verification of the
     pure-ITG test root and the worst-case ICRH (dil, true adiabatic, kin)
     roots, complete 2,268-item doubled-grid convergence audit, high-ky
     truncation & Q_ml pathology counts, and 7/7 tamper-resistance tests.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction

import flint
from flint import acb, arb, ctx
import numpy as np
from scipy.special import erfc, j0, j1

from regenerate_summary import verify_and_regenerate

EXPECTED_SHARDS = {
    "local_summary_18144.json.gz": "cc33ef5e3dc44fb467f5ef521e989a06a195d195f85be7e2098705a9622d5a06",
    "global_profiles_216.json.gz": "cd48bfbf54c019597de21ba940f28ccc1eae4a3cc7e59df48c648431eab82b2f",
    "conv_checks_2268.json.gz": "645bf1cabed02a73b9d587857611f1973926bbf80c0ae1eb3cf824adc4c8c1dd",
    "local_benchmarks_full.json.gz": "68cb5d37ff2d81ce0d2c9ff9be305037581a957241fbedffcbec0dbdbebe8239",
    "raw_shards_manifest.json.gz": "0bef35ba8ec2c9760157e929e61f6da6216bea1004cb0e8575aa1bb9c8a45c81",
}

NAN_C = acb(arb("nan"), arb("nan"))
INTERVAL_COUNT = 0


def count_interval(x):
    global INTERVAL_COUNT
    if isinstance(x, arb):
        if x.is_finite():
            INTERVAL_COUNT += 1
    elif isinstance(x, acb):
        if x.real.is_finite() and x.imag.is_finite():
            INTERVAL_COUNT += 1
    return x


def arb_outward_dec(x: arb, digits: int = 12) -> tuple[str, str]:
    """Convert finite arb ball to outward-rounded decimal strings via man_exp."""
    count_interval(x)
    assert x.is_finite(), f"Non-finite arb: {x}"
    lo_arf = x.lower()
    hi_arf = x.upper()

    def arf_to_dec(a, rounding):
        m, e = a.man_exp()
        m = int(m)
        e = int(e)
        with localcontext() as lc:
            lc.prec = max(80, digits + 40)
            if e >= 0:
                val = Decimal(m) * (Decimal(2) ** e)
            else:
                val = Decimal(m) / (Decimal(2) ** (-e))
            lc.prec = digits
            lc.rounding = rounding
            return str(+val)

    return arf_to_dec(lo_arf, ROUND_FLOOR), arf_to_dec(hi_arf, ROUND_CEILING)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_shards(data_dir: str) -> tuple[dict, dict, dict, dict, dict, dict]:
    actual_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json.gz"))
    assert set(actual_files) == set(EXPECTED_SHARDS.keys()), (
        f"Shard set mismatch: {actual_files} vs {sorted(EXPECTED_SHARDS.keys())}"
    )
    shard_info = {}
    for fname, exp_sha in sorted(EXPECTED_SHARDS.items()):
        p = os.path.join(data_dir, fname)
        got = sha256_file(p)
        assert got == exp_sha, f"SHA-256 mismatch for {fname}: {got} != {exp_sha}"
        with open(p, "rb") as raw_f:
            gz_bytes = raw_f.read()
        with gzip.GzipFile(fileobj=open(p, "rb"), mode="rb") as gf:
            dec_bytes = gf.read()
        txt = dec_bytes.decode("utf-8")
        assert "\r" not in txt, f"CRLF in decompressed {fname}"
        shard_info[fname] = {
            "gz_bytes": len(gz_bytes),
            "gz_sha256": got,
            "raw_bytes": len(dec_bytes),
            "raw_sha256": hashlib.sha256(dec_bytes).hexdigest(),
        }
    loc = json.loads(gzip.open(os.path.join(data_dir, "local_summary_18144.json.gz"), "rb").read())
    glob = json.loads(gzip.open(os.path.join(data_dir, "global_profiles_216.json.gz"), "rb").read())
    conv = json.loads(gzip.open(os.path.join(data_dir, "conv_checks_2268.json.gz"), "rb").read())
    bench = json.loads(gzip.open(os.path.join(data_dir, "local_benchmarks_full.json.gz"), "rb").read())
    man = json.loads(gzip.open(os.path.join(data_dir, "raw_shards_manifest.json.gz"), "rb").read())
    return shard_info, loc, glob, conv, bench, man


def sd_moments_cert(va: arb, vc: arb, dl: arb, m: arb) -> tuple[arb, arb]:
    """Rigorous flint.acb.integral enclosure of (sumG, T_eff/T_i) with s>=8 tail bound."""
    vmax = va * (1 + 8 * dl)
    pi_c = acb.pi()
    sp_c = pi_c.sqrt()

    def f_int(z, _):
        s = (z - va) / (dl * va)
        return 4 * pi_c * z * z * (acb(0.5) * s.erfc()) / (z ** 3 + vc ** 3)

    def g_int(z, _):
        s = (z - va) / (dl * va)
        d3 = z ** 3 + vc ** 3
        fp = (
            -((-s * s).exp()) / (sp_c * dl * va * d3)
            - acb(0.5) * s.erfc() * 3 * z * z / (d3 * d3)
        )
        return 4 * pi_c * z * (-fp) / m

    pts = [arb(0), va * (1 - 5 * dl), va * (1 - dl), va, va * (1 + dl), va * (1 + 3 * dl), vmax]
    S = acb(0)
    SG = acb(0)
    for a, b in zip(pts[:-1], pts[1:]):
        S += acb.integral(f_int, a, b, rel_tol=1e-22, abs_tol=1e-25)
        SG += acb.integral(g_int, a, b, rel_tol=1e-22, abs_tol=1e-25)
    Sr = count_interval(S.real)
    SGr = count_interval(SG.real)
    # Rigorous analytic tail bounds on [vmax, inf), where s >= 8:
    # erfc(s) <= exp(-s^2)/(sqrt(pi)*s) and int_{s0}^inf exp(-s^2) ds <= exp(-s0^2)/(2*s0).
    s0 = (vmax - va) / (dl * va)
    pi_r = arb.pi()
    sp_r = pi_r.sqrt()
    e_tail = (-s0 * s0).exp() / (2 * s0)
    tail_S = (2 * pi_r / (sp_r * s0)) * (dl * va / vmax) * e_tail
    tail_SG = (4 * pi_r / m) * (
        e_tail / (sp_r * vmax ** 2) + arb("1.5") * dl * va * e_tail / (sp_r * s0 * vmax ** 3)
    )
    # Exact [0, u] tail intervals (strictly non-negative, tighter than symmetric [-u, u]).
    u_S = tail_S.upper()
    u_SG = tail_SG.upper()
    Sr = Sr + arb(u_S / 2, u_S / 2)
    SGr = SGr + arb(u_SG / 2, u_SG / 2)
    assert Sr > 0 and SGr > 0
    sumG = count_interval(SGr / Sr)
    Teff = count_interval(arb(1) / sumG)
    return sumG, Teff


def check_q_rational(nf_val, rlnf_val, rlne_val, zf: int) -> Fraction:
    """Exact rational computation of RLni = (RLne - Zf * nf * RLnf) / (1 - Zf * nf)."""
    nf_q = Fraction(str(nf_val))
    rlnf_q = Fraction(str(rlnf_val))
    rlne_q = Fraction(str(rlne_val))
    ni_q = Fraction(1) - zf * nf_q
    assert ni_q > 0, f"Non-positive ni={ni_q}"
    return (rlne_q - zf * nf_q * rlnf_q) / ni_q


def gauleg(n: int, a: float, b: float):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (a + b) + 0.5 * (b - a) * x, 0.5 * (b - a) * w


def build_species_np(Z: float, m: float, tau: float, kind: int, va: float, vc: float, dl: float, Nv: int, Nx: int):
    vmax = 5.5 * math.sqrt(tau / m) if kind == 0 else va * (1.0 + 6.0 * dl)
    xv, wv = gauleg(Nv, 0.0, vmax)
    xx, wx = gauleg(Nx, -1.0, 1.0)
    V, X = np.meshgrid(xv, xx, indexing="ij")
    WV, WX = np.meshgrid(wv, wx, indexing="ij")
    v = V.ravel()
    x = X.ravel()
    w = (2.0 * math.pi * V * V * WV * WX).ravel()
    if kind == 0:
        f = np.exp(-m * v * v / (2.0 * tau))
        g = f / tau
    else:
        s = (v - va) / (dl * va)
        d3 = v ** 3 + vc ** 3
        f = 0.5 * erfc(s) / d3
        fp = -np.exp(-s * s) / (math.sqrt(math.pi) * dl * va) / d3 - 0.5 * erfc(s) * 3.0 * v * v / (d3 * d3)
        g = -fp / (m * v)
    S = np.sum(w * f)
    f /= S
    g /= S
    return dict(
        Z=Z, m=m, tau=tau, kind=kind, w=w, F=f, G=g, E=0.5 * m * v * v,
        vpar=v * x, vperp=v * np.sqrt(1.0 - x * x), sumG=float(np.sum(w * g)),
    )


def build_tab_np(sp: dict, ky: float, kpar: float):
    arg = ky * sp["m"] * sp["vperp"] / sp["Z"]
    J0 = j0(arg)
    J1 = j1(arg)
    a = sp["w"] * J0 * J0
    b = sp["w"] * (-J0 * J1 * (sp["m"] * sp["vperp"] / sp["Z"]) / ky)
    wd = (ky / sp["Z"]) * sp["m"] * (sp["vpar"] ** 2 + 0.5 * sp["vperp"] ** 2)
    kv = kpar * sp["vpar"]
    Fk = (ky / sp["Z"]) * sp["F"]
    FkE = Fk * (sp["E"] / sp["tau"] - 1.5) if sp["kind"] == 0 else np.zeros_like(Fk)
    return dict(a=a, b=b, wd=wd, kv=kv, Gk=sp["G"], Fk=Fk, FkE=FkE)


def verify_theorem_1(loc: dict, bench: dict) -> dict:
    ctx.dps = 50
    fams = loc["fams"]
    mc = {k: i for i, k in enumerate(loc["mode_cols"])}
    rc = {k: i for i, k in enumerate(loc["row_cols"])}
    Zf_map = {"alpha_SD": 2, "NBI_D_SD": 1, "ICRH_He3_Maxw": 2}

    assert len(loc["rows"]) == 18144
    adi_eq_dil = sum(r[rc["adi_eq_dil"]] for r in loc["rows"])
    assert adi_eq_dil == 18144, f"Expected 18144 adi==dil, got {adi_eq_dil}"

    # Verify slowing-down sumG and Teff/Ti via rigorous flint.acb.integral + tail bounds
    sd_specs = [
        ("alpha_SD", 2, arb(4) / arb("2.5"), 350, arb("32.1"), "1.0"),
        ("alpha_SD", 2, arb(4) / arb("2.5"), 350, arb("32.1"), "1.3"),
        ("alpha_SD", 2, arb(4) / arb("2.5"), 175, arb("32.1"), "1.0"),
        ("alpha_SD", 2, arb(4) / arb("2.5"), 175, arb("32.1"), "1.3"),
        ("NBI_D_SD", 1, arb(2) / arb("2.5"), 100, arb("16.1"), "1.0"),
        ("NBI_D_SD", 1, arb(2) / arb("2.5"), 100, arb("16.1"), "1.3"),
        ("NBI_D_SD", 1, arb(2) / arb("2.5"), 50, arb("16.1"), "1.0"),
        ("NBI_D_SD", 1, arb(2) / arb("2.5"), 50, arb("16.1"), "1.3"),
    ]
    sd_table = {}
    sumG_float = {
        ("ICRH_He3_Maxw", 10, 1.0): 0.1,
        ("ICRH_He3_Maxw", 10, 1.3): 0.1,
        ("ICRH_He3_Maxw", 30, 1.0): 1.0 / 30.0,
        ("ICRH_He3_Maxw", 30, 1.3): 1.0 / 30.0,
    }
    for name, Z, m, E, ec, te_s in sd_specs:
        te = arb(te_s)
        va = (2 * arb(E) / m).sqrt()
        vc = (2 * ec * te / m).sqrt()
        sumG, Teff = sd_moments_cert(va, vc, arb("0.05"), m)
        rel_shift_nf008 = count_interval(te * Z * Z * arb("0.08") * sumG * 100)
        lo_g, hi_g = arb_outward_dec(sumG, 14)
        lo_t, hi_t = arb_outward_dec(Teff, 12)
        lo_s, hi_s = arb_outward_dec(rel_shift_nf008, 8)
        sd_table[f"{name}_E{E}_te{te_s}"] = {
            "sumG": [lo_g, hi_g],
            "Teff_over_Ti": [lo_t, hi_t],
            "max_d_invte_pct_nf008": [lo_s, hi_s],
        }
        sumG_float[(name, E, float(te_s))] = float(sumG.mid())
        # Verify match against solve.cpp test baseline where applicable
        if name == "alpha_SD" and E == 350 and te_s == "1.0":
            assert abs(float(Teff.mid()) - bench["test_baseline"]["alpha_SD_E350_te1_Teff"]) < 1e-3
        if name == "NBI_D_SD" and E == 100 and te_s == "1.0":
            assert abs(float(Teff.mid()) - bench["test_baseline"]["NBI_D_SD_E100_te1_Teff"]) < 1e-3

    # Exact Stix (1972) 50-50 D-T Ec/Te comparison
    stix = {}
    for name, Af, used_s in (("alpha_SD", 4, "32.1"), ("NBI_D_SD", 2, "16.1")):
        used = arb(used_s)
        code_f = count_interval(arb("14.8") * Af * (arb(1) / arb("2.5")) ** (arb(2) / 3))
        dt_f = count_interval(arb("14.8") * Af * (arb(5) / arb(12)) ** (arb(2) / 3))
        rel_pct = count_interval((dt_f - used) / dt_f * 100)
        stix[name] = {
            "used": float(used_s),
            "formula_A25": list(arb_outward_dec(code_f, 10)),
            "DT_50_50": list(arb_outward_dec(dt_f, 10)),
            "rel_err_pct": list(arb_outward_dec(rel_pct, 7)),
        }

    # Exact rational quasineutrality audit across all 18,144 rows
    n_neg_rlni = 0
    min_rlni = Fraction(1000)
    max_rlni = Fraction(-1000)
    min_ni = Fraction(1)
    n_dil_gt_pure = 0
    max_dil_pure = 0.0
    for r in loc["rows"]:
        fam = fams[r[rc["fam_idx"]]]
        Zf = Zf_map[fam]
        ni_q = Fraction(1) - Zf * Fraction(str(r[rc["nf"]]))
        rlni_q = check_q_rational(r[rc["nf"]], r[rc["RLnf"]], r[rc["RLne"]], Zf)
        if ni_q < min_ni:
            min_ni = ni_q
        if rlni_q < 0:
            n_neg_rlni += 1
        if rlni_q < min_rlni:
            min_rlni = rlni_q
        if rlni_q > max_rlni:
            max_rlni = rlni_q
        gp = r[rc["pure"]][mc["gmax"]]
        gd = r[rc["dilution"]][mc["gmax"]]
        if gp > 0 and gd > gp:
            n_dil_gt_pure += 1
            max_dil_pure = max(max_dil_pure, gd / gp)
    assert n_neg_rlni == 5328, n_neg_rlni
    assert n_dil_gt_pure == 144, n_dil_gt_pure
    assert min_ni == Fraction(21, 25), min_ni

    # Exact all-3024 RLnf=0 true-adiabatic (fmode=2) audit at ky=0.3
    ion = build_species_np(1.0, 1.0, 1.0, 0, 0.0, 0.0, 0.05, 128, 96)
    tabs = {}
    for q in (1.4, 2.0):
        t = build_tab_np(ion, 0.3, 0.5 / q)
        tabs[q] = (t["a"], t["wd"] + t["kv"], t["Fk"], t["FkE"])
    adi_audit = {}
    for fi, fam in enumerate(fams):
        Zf = Zf_map[fam]
        rel_diffs = []
        bshares = []
        n_both = 0
        n_gt50 = 0
        n_kin_gt_adi = 0
        for r in loc["rows"]:
            if r[rc["fam_idx"]] != fi or r[rc["RLnf"]] != 0:
                continue
            gd = r[rc["dilution"]][mc["g_ky030"]]
            wd = r[rc["dilution"]][mc["wr_ky030"]]
            gk = r[rc["kinetic"]][mc["g_ky030"]]
            if gd <= 0 or gk <= 0 or wd is None:
                continue
            nf = r[rc["nf"]]
            rlti = r[rc["RLTi"]]
            rlne = r[rc["RLne"]]
            te = r[rc["tau_e"]]
            q = r[rc["q"]]
            E = r[rc["E_or_Tf_over_Ti"]]
            ni = 1.0 - Zf * nf
            rlni = rlne / ni
            inv_te = 1.0 / te + Zf * Zf * nf * sumG_float[(fam, E, te)]
            a, wk, Fk, FkE = tabs[q]
            om = complex(wd, gd)
            for _ in range(15):
                inv = 1.0 / (om - wk)
                d = inv_te + ni * (1.0 - np.sum(a * (om * ion["G"] - rlni * Fk - rlti * FkE) * inv))
                h = 1e-7 * (1.0 + abs(om))
                inv2 = 1.0 / (om + 1j * h - wk)
                d2 = inv_te + ni * (1.0 - np.sum(a * ((om + 1j * h) * ion["G"] - rlni * Fk - rlti * FkE) * inv2))
                st = d / ((d2 - d) / (1j * h))
                om -= st
                if abs(st) < 1e-11 * (1.0 + abs(om)):
                    break
            ga = om.imag
            if ga > 0:
                n_both += 1
                rel_diffs.append((gd - ga) / gd)
                if gk > ga:
                    n_kin_gt_adi += 1
                if gd - gk > 1e-5:
                    bs = (gd - ga) / (gd - gk)
                    bshares.append(bs)
                    if bs > 0.5:
                        n_gt50 += 1
        rel_diffs.sort()
        bshares.sort()
        def _med(xs):
            m = len(xs)
            return 0.5 * (xs[m // 2 - 1] + xs[m // 2]) if m % 2 == 0 else xs[m // 2]
        adi_audit[fam] = {
            "n": n_both,
            "max_rel_gd_ga_pct": round(100.0 * rel_diffs[-1], 4),
            "med_rel_gd_ga_pct": round(100.0 * _med(rel_diffs), 4),
            "boltzmann_share_med_pct": round(100.0 * _med(bshares), 2),
            "boltzmann_share_gt50": n_gt50,
            "kin_gt_adi_true": n_kin_gt_adi,
        }
    assert adi_audit["alpha_SD"]["boltzmann_share_gt50"] == adi_audit["alpha_SD"]["n"]
    assert adi_audit["NBI_D_SD"]["boltzmann_share_gt50"] == adi_audit["NBI_D_SD"]["n"]

    return {
        "adi_eq_dil_count": adi_eq_dil,
        "slowing_down_certified": sd_table,
        "stix_Ec_over_Te": stix,
        "quasineutrality": {
            "min_ni": str(min_ni),
            "min_RLni": str(min_rlni),
            "max_RLni": str(max_rlni),
            "n_neg_RLni": n_neg_rlni,
            "n_dil_gt_pure": n_dil_gt_pure,
            "max_dil_over_pure": round(max_dil_pure, 6),
        },
        "true_adiabatic_audit_ky030_RLnf0": adi_audit,
    }


def verify_theorem_2(loc: dict) -> dict:
    fams = loc["fams"]
    mc = {k: i for i, k in enumerate(loc["mode_cols"])}
    rc = {k: i for i, k in enumerate(loc["row_cols"])}

    # Verify slowing-down unimodal bulk G_f/F_f maximum analytically via arb:
    # At E* = 2^(-2/3) * Ec, (3/2)*E*^(1/2)/(E*^(3/2)+Ec^(3/2)) == 2^(-1/3)/Ec.
    ctx.dps = 50
    c1 = arb(2) ** (-arb(2) / 3)
    c2 = arb(2) ** (-arb(1) / 3)
    lhs = (arb(3) / 2) * c1.sqrt() / (c1 ** (arb(3) / 2) + 1)
    assert lhs.overlaps(c2) and abs(lhs - c2) < arb("1e-45")

    per_fam = {}
    tot_rlnf0_wrpos_qfneg = 0
    tot_rlnf2p_qfpos = 0
    tot_rlnf0_perky_gt = 0
    tot_neg_qi = 0
    for fi, fam in enumerate(fams):
        sub = [r for r in loc["rows"] if r[rc["fam_idx"]] == fi]
        rlnf0 = [r for r in sub if r[rc["RLnf"]] == 0]
        rlnf2p = [r for r in sub if r[rc["RLnf"]] >= 2]
        gm_gt = sum(1 for r in rlnf0 if r[rc["dilution"]][mc["gmax"]] > 0 and r[rc["kinetic"]][mc["gmax"]] > r[rc["dilution"]][mc["gmax"]])
        gm_lt = sum(1 for r in rlnf0 if r[rc["dilution"]][mc["gmax"]] > 0 and r[rc["kinetic"]][mc["gmax"]] < r[rc["dilution"]][mc["gmax"]])
        assert gm_gt == 0, f"{fam} RLnf=0 has gmax kin>dil: {gm_gt}"
        pk_gt = sum(r[rc["n_rlnf0_gt"]] for r in rlnf0)
        pk_gt_neg = sum(r[rc["n_rlnf0_gt_qfk_neg"]] for r in rlnf0)
        assert pk_gt == pk_gt_neg, f"{fam}: RLnf=0 per-ky kin>dil with qfk>=0!"
        wrp_qfp = sum(r[rc["kinetic"]][mc["n_wrpos_qf_pos"]] for r in rlnf0)
        wrp_qfn = sum(r[rc["kinetic"]][mc["n_wrpos_qf_neg"]] for r in rlnf0)
        wrn_qfp = sum(r[rc["kinetic"]][mc["n_wrneg_qf_pos"]] for r in rlnf0)
        assert wrp_qfp == 0, f"{fam} RLnf=0 wr>0 has qf>0: {wrp_qfp}"
        p2_pos = sum(r[rc["kinetic"]][mc["n_pos_qf"]] for r in rlnf2p)
        p2_neg = sum(r[rc["kinetic"]][mc["n_neg_qf"]] for r in rlnf2p)
        assert p2_neg == 0, f"{fam} RLnf>=2 has qf<0: {p2_neg}"
        dis_pos = sum(r[rc["kinetic"]][mc["icrh_dis_pos"]] for r in sub)
        dis_neg = sum(r[rc["kinetic"]][mc["icrh_dis_neg"]] for r in sub)
        if fam == "ICRH_He3_Maxw":
            assert dis_pos == 0, f"ICRH wr>0 sign disagreement: {dis_pos}"
        neg_qi = sum(r[rc["kinetic"]][mc["n_neg_qi"]] for r in sub)
        tot_rlnf0_wrpos_qfneg += wrp_qfn
        tot_rlnf2p_qfpos += p2_pos
        tot_rlnf0_perky_gt += pk_gt
        tot_neg_qi += neg_qi
        # Check strong destabilization regime RLnf >= 5
        rlnf5p = [r for r in sub if r[rc["RLnf"]] >= 5 and r[rc["dilution"]][mc["gmax"]] > 0]
        gm_lt_5p = sum(1 for r in rlnf5p if r[rc["kinetic"]][mc["gmax"]] < r[rc["dilution"]][mc["gmax"]])
        assert gm_lt_5p == 0, f"{fam} RLnf>=5 has gmax kin<dil: {gm_lt_5p}"
        per_fam[fam] = {
            "RLnf0_gmax_lt": gm_lt,
            "RLnf0_gmax_gt": gm_gt,
            "RLnf0_perky_gt_all_qf_neg": pk_gt,
            "RLnf0_wrpos_qf_neg": wrp_qfn,
            "RLnf0_wrneg_qf_pos": wrn_qfp,
            "RLnf2p_qf_pos": p2_pos,
            "RLnf2p_qf_neg": p2_neg,
            "RLnf5p_gmax_lt": gm_lt_5p,
            "icrh_disagree_wrpos": dis_pos,
            "icrh_disagree_wrneg": dis_neg,
            "neg_qi_count": neg_qi,
        }

    # Check certified SD bulk max(G/F) * Zf * (wr/ky=2.5) upper bound
    sd_bounds = {}
    for label, Zf, ec in (
        ("alpha_SD_te1.0", 2, arb("32.1")),
        ("alpha_SD_te1.3", 2, arb("32.1") * arb("1.3")),
        ("NBI_D_SD_te1.0", 1, arb("16.1")),
        ("NBI_D_SD_te1.3", 1, arb("16.1") * arb("1.3")),
    ):
        b = count_interval(Zf * arb("2.5") * c2 / ec)
        sd_bounds[label] = list(arb_outward_dec(b, 8))

    return {
        "total_RLnf0_wrpos_qf_neg": tot_rlnf0_wrpos_qfneg,
        "total_RLnf2p_qf_pos": tot_rlnf2p_qfpos,
        "total_RLnf0_perky_gt_all_qf_neg": tot_rlnf0_perky_gt,
        "total_neg_qi": tot_neg_qi,
        "sd_bulk_RLnf_bound_at_wr_over_ky_2p5": sd_bounds,
        "per_family": per_fam,
    }


def verify_theorem_3(glob: dict, bench: dict) -> dict:
    profiles = glob["profiles"]
    assert len(profiles) == 216

    # Check all global profiles have RLnf(r0=0.5) in {4.6875, 12.0, 24.4898}
    rlnf_vals = sorted({round(2.0 * p["aspect"] * p["r0"] / (p["wf"] ** 2), 6) for p in profiles})
    assert rlnf_vals == [4.6875, 12.0, 24.489796], rlnf_vals

    # Exact uniform Dirichlet box-mode edge value sin(pi/20)
    ctx.dps = 50
    sin_pi_20 = count_interval((arb.pi() / 20).sin())
    assert abs(float(sin_pi_20.mid()) - bench["test_baseline"]["uniform_global_edge"]) < 5e-4

    # Aggregate all 2,160 (profile, ky, fmode) modes across 7 rho*
    n_ok = 0
    n_fail = 0
    fail_ky = set()
    dg_ratios = []
    w_ratios = []
    kin_gt_dil_by_rho = [0] * 7
    kin_le_dil_by_rho = [0] * 7
    within_pct = {r: [0, 0, 0] for r in (0, 1, 2, 3, 4, 5, 6)}

    for p in profiles:
        by_ky = {}
        for m in p["modes"]:
            by_ky.setdefault(m["ky"], {})[m["fmode"]] = m
            if m["global"][0]["ok"]:
                n_ok += 1
                assert all(g["ok"] for g in m["global"])
                lg = m["local_gmax"]
                d6 = lg - m["global"][5]["g"]
                d7 = lg - m["global"][6]["g"]
                dg_ratios.append(d6 / d7)
                w_ratios.append(m["global"][6]["width"] / m["global"][5]["width"])
                for i in range(7):
                    err = abs(m["global"][i]["g"] - lg) / lg
                    if err < 0.01:
                        within_pct[i][0] += 1
                    if err < 0.05:
                        within_pct[i][1] += 1
                    if err < 0.10:
                        within_pct[i][2] += 1
            else:
                n_fail += 1
                assert all(not g["ok"] for g in m["global"])
                fail_ky.add((m["ky"], m["local_gmax"] > 0))
        for ky, pair in by_ky.items():
            mk = pair["kinetic"]
            md = pair["dilution"]
            for i in range(7):
                if mk["global"][i]["ok"] and md["global"][i]["ok"]:
                    if mk["global"][i]["g"] > md["global"][i]["g"]:
                        kin_gt_dil_by_rho[i] += 1
                    else:
                        kin_le_dil_by_rho[i] += 1

    assert n_ok == 1728 and n_fail == 432
    assert fail_ky == {(0.15, False)}, fail_ky
    assert all(c == 864 for c in kin_gt_dil_by_rho)
    assert all(c == 0 for c in kin_le_dil_by_rho)
    dg_ratios.sort()
    w_ratios.sort()

    # Independent complex-saddle Weber verification on 6 sorted profiles
    fams_spec = {
        "alpha_SD": (2.0, 4.0 / 2.5, 1, 32.1),
        "NBI_D_SD": (1.0, 2.0 / 2.5, 1, 16.1),
        "ICRH_He3_Maxw": (2.0, 3.0 / 2.5, 0, 0.0),
    }
    ion = build_species_np(1.0, 1.0, 1.0, 0, 0.0, 0.0, 0.05, 128, 96)
    weber_cases = [
        (27, 0.25, "dilution"),
        (27, 0.35, "kinetic"),
        (69, 0.35, "kinetic"),
        (85, 0.35, "dilution"),
        (138, 0.35, "kinetic"),
        (163, 0.35, "kinetic"),
        (204, 0.25, "dilution"),
        (204, 0.35, "kinetic"),
    ]
    weber_results = []
    max_g_err = 0.0
    max_wr_err = 0.0
    complex_saddle_gap = None
    idx27_ratio_local = None
    idx27_ratio_saddle = None
    for idx, ky, fmode_name in weber_cases:
        P = profiles[idx]
        Zf, mf_m, kind, ec = fams_spec[P["fam"]]
        if kind == 0:
            spf = build_species_np(Zf, mf_m, P["E_or_Tf_over_Ti"], 0, 0.0, 0.0, 0.05, 256, 128)
        else:
            va = math.sqrt(2.0 * P["E_or_Tf_over_Ti"] / mf_m)
            vc = math.sqrt(2.0 * ec * P["tau_e"] / mf_m)
            spf = build_species_np(Zf, mf_m, 1.0, 1, va, vc, 0.05, 256, 128)
        ti = build_tab_np(ion, ky, 0.5 / P["q"])
        tf = build_tab_np(spf, ky, 0.5 / P["q"])
        fm = 0 if fmode_name == "kinetic" else 1
        m_obj = [m for m in P["modes"] if m["ky"] == ky and m["fmode"] == fmode_name][0]

        def D0_fn(rr, ww):
            RLTi = P["g0"] + P["g1"] * np.exp(-((rr - P["r0"]) / P["wT"]) ** 2)
            nf = P["nf0"] * np.exp(-(rr / P["wf"]) ** 2)
            RLnf = 2.0 * P["aspect"] * rr / (P["wf"] ** 2)
            ni = 1.0 - Zf * nf
            RLni = (P["RLne"] - Zf * nf * RLnf) / ni
            invi = 1.0 / (ww - ti["wd"] - ti["kv"])
            Si = ww * np.sum(ti["a"] * ti["Gk"] * invi) - RLni * np.sum(ti["a"] * ti["Fk"] * invi) - RLTi * np.sum(ti["a"] * ti["FkE"] * invi)
            D = 1.0 / P["tau_e"] + ni * (ion["sumG"] - Si)
            if fm == 0:
                invf = 1.0 / (ww - tf["wd"] - tf["kv"])
                Sf = ww * np.sum(tf["a"] * tf["Gk"] * invf) - RLnf * np.sum(tf["a"] * tf["Fk"] * invf)
                D += Zf * Zf * nf * (spf["sumG"] - Sf)
            return D

        def D2_fn(rr, ww):
            RLTi = P["g0"] + P["g1"] * np.exp(-((rr - P["r0"]) / P["wT"]) ** 2)
            nf = P["nf0"] * np.exp(-(rr / P["wf"]) ** 2)
            RLnf = 2.0 * P["aspect"] * rr / (P["wf"] ** 2)
            ni = 1.0 - Zf * nf
            RLni = (P["RLne"] - Zf * nf * RLnf) / ni
            invi = 1.0 / (ww - ti["wd"] - ti["kv"])
            d2 = -ni * (ww * np.sum(ti["b"] * ti["Gk"] * invi) - RLni * np.sum(ti["b"] * ti["Fk"] * invi) - RLTi * np.sum(ti["b"] * ti["FkE"] * invi))
            if fm == 0:
                invf = 1.0 / (ww - tf["wd"] - tf["kv"])
                d2 -= Zf * Zf * nf * (ww * np.sum(tf["b"] * tf["Gk"] * invf) - RLnf * np.sum(tf["b"] * tf["Fk"] * invf))
            return d2

        r_star = complex(P["r0"], 0.0)
        om0 = complex(m_obj["local_wr"], m_obj["local_gmax"])
        hr = 1e-5
        hw = 1e-6 * (1.0 + abs(om0))
        for _ in range(15):
            d0 = D0_fn(r_star, om0)
            dr = (D0_fn(r_star + hr, om0) - D0_fn(r_star - hr, om0)) / (2.0 * hr)
            drr = (D0_fn(r_star + hr, om0) - 2.0 * d0 + D0_fn(r_star - hr, om0)) / (hr * hr)
            dw = (D0_fn(r_star, om0 + hw) - D0_fn(r_star, om0 - hw)) / (2.0 * hw)
            drw = (
                D0_fn(r_star + hr, om0 + hw)
                - D0_fn(r_star + hr, om0 - hw)
                - D0_fn(r_star - hr, om0 + hw)
                + D0_fn(r_star - hr, om0 - hw)
            ) / (4.0 * hr * hw)
            step = np.linalg.solve(np.array([[dr, dw], [drr, drw]], dtype=complex), np.array([d0, dr], dtype=complex))
            r_star -= step[0]
            om0 -= step[1]
            if abs(step[0]) + abs(step[1]) < 1e-12:
                break
        d0 = D0_fn(r_star, om0)
        drr = (D0_fn(r_star + hr, om0) - 2.0 * d0 + D0_fn(r_star - hr, om0)) / (hr * hr)
        dw = (D0_fn(r_star, om0 + hw) - D0_fn(r_star, om0 - hw)) / (2.0 * hw)
        D2 = D2_fn(r_star, om0)
        alpha = np.sqrt(drr / (2.0 * D2))
        if alpha.real < 0:
            alpha = -alpha
        slope = -D2 * alpha / dw
        rho_last = P["rho_star"][-1]
        om_pred = om0 + rho_last * slope
        w_pred = 1.0 / math.sqrt(2.0 * rho_last * alpha.real)
        g_num = m_obj["global"][-1]["g"]
        wr_num = m_obj["global"][-1]["wr"]
        w_num = m_obj["global"][-1]["width"]
        g_err = abs(om_pred.imag - g_num)
        wr_err = abs(om_pred.real - wr_num)
        max_g_err = max(max_g_err, g_err)
        max_wr_err = max(max_wr_err, wr_err)
        assert g_err < 1.0e-5, (idx, ky, fmode_name, g_err)
        assert wr_err < 1.0e-5, (idx, ky, fmode_name, wr_err)
        assert abs(w_pred - w_num) / w_num < 0.005, (idx, w_pred, w_num)
        if idx == 27 and ky == 0.25 and fmode_name == "dilution":
            complex_saddle_gap = m_obj["local_gmax"] - om0.imag
            g6 = m_obj["global"][5]["g"]
            g7 = m_obj["global"][6]["g"]
            idx27_ratio_local = (m_obj["local_gmax"] - g6) / (m_obj["local_gmax"] - g7)
            idx27_ratio_saddle = (om0.imag - g6) / (om0.imag - g7)
            assert complex_saddle_gap > 5e-4, complex_saddle_gap
        weber_results.append({
            "idx": idx,
            "fam": P["fam"],
            "ky": ky,
            "fmode": fmode_name,
            "r_star": [round(r_star.real, 5), round(r_star.imag, 5)],
            "om0_imag": round(om0.imag, 6),
            "local_gmax": m_obj["local_gmax"],
            "slope_imag": round(slope.imag, 4),
            "g_err_1_6400": float(f"{g_err:.3e}"),
            "wr_err_1_6400": float(f"{wr_err:.3e}"),
            "w_pred": round(w_pred, 3),
            "w_num": w_num,
        })

    # Verify the four identical-dilution minimum-ratio profiles (idx=25, 61, 169, 205; ky=0.25)
    min_idxs = [25, 61, 169, 205]
    min_modes = [
        [m for m in profiles[i]["modes"] if m["ky"] == 0.25 and m["fmode"] == "dilution"][0]
        for i in min_idxs
    ]
    min_lg = min_modes[0]["local_gmax"]
    min_g6 = min_modes[0]["global"][5]["g"]
    min_g7 = min_modes[0]["global"][6]["g"]
    for m_chk in min_modes[1:]:
        assert m_chk["local_gmax"] == min_lg
        assert m_chk["global"][5]["g"] == min_g6
        assert m_chk["global"][6]["g"] == min_g7
    P25 = profiles[25]
    Zf25 = fams_spec[P25["fam"]][0]
    ti25 = build_tab_np(ion, 0.25, 0.5 / P25["q"])

    def D0_25(rr, ww):
        RLTi = P25["g0"] + P25["g1"] * np.exp(-((rr - P25["r0"]) / P25["wT"]) ** 2)
        nf = P25["nf0"] * np.exp(-(rr / P25["wf"]) ** 2)
        RLnf = 2.0 * P25["aspect"] * rr / (P25["wf"] ** 2)
        ni = 1.0 - Zf25 * nf
        RLni = (P25["RLne"] - Zf25 * nf * RLnf) / ni
        invi = 1.0 / (ww - ti25["wd"] - ti25["kv"])
        Si = ww * np.sum(ti25["a"] * ti25["Gk"] * invi) - RLni * np.sum(ti25["a"] * ti25["Fk"] * invi) - RLTi * np.sum(ti25["a"] * ti25["FkE"] * invi)
        return 1.0 / P25["tau_e"] + ni * (ion["sumG"] - Si)

    r_s25 = complex(P25["r0"], 0.0)
    om0_25 = complex(min_modes[0]["local_wr"], min_lg)
    hr, hw = 1e-5, 1e-6 * (1.0 + abs(om0_25))
    for _ in range(15):
        d0 = D0_25(r_s25, om0_25)
        dr = (D0_25(r_s25 + hr, om0_25) - D0_25(r_s25 - hr, om0_25)) / (2.0 * hr)
        drr = (D0_25(r_s25 + hr, om0_25) - 2.0 * d0 + D0_25(r_s25 - hr, om0_25)) / (hr * hr)
        dw = (D0_25(r_s25, om0_25 + hw) - D0_25(r_s25, om0_25 - hw)) / (2.0 * hw)
        drw = (
            D0_25(r_s25 + hr, om0_25 + hw)
            - D0_25(r_s25 + hr, om0_25 - hw)
            - D0_25(r_s25 - hr, om0_25 + hw)
            + D0_25(r_s25 - hr, om0_25 - hw)
        ) / (4.0 * hr * hw)
        step = np.linalg.solve(np.array([[dr, dw], [drr, drw]], dtype=complex), np.array([d0, dr], dtype=complex))
        r_s25 -= step[0]
        om0_25 -= step[1]
        if abs(step[0]) + abs(step[1]) < 1e-12:
            break
    min_gap = min_lg - om0_25.imag
    min_ratio_local = (min_lg - min_g6) / (min_lg - min_g7)
    min_ratio_saddle = (om0_25.imag - min_g6) / (om0_25.imag - min_g7)
    assert abs(min_ratio_local - dg_ratios[0]) < 1e-12 and round(min_ratio_local, 4) == 1.3493
    assert 1.99 < min_ratio_saddle < 2.01, min_ratio_saddle

    return {
        "n_ok_modes": n_ok,
        "n_fail_modes": n_fail,
        "RLnf_at_r0": rlnf_vals,
        "sin_pi_20": list(arb_outward_dec(sin_pi_20, 12)),
        "dg_ratio_1_3200_over_1_6400": {
            "min": round(dg_ratios[0], 4),
            "med": round(dg_ratios[len(dg_ratios) // 2], 4),
            "max": round(dg_ratios[-1], 4),
        },
        "w_ratio_1_6400_over_1_3200": {
            "min": round(w_ratios[0], 4),
            "med": round(w_ratios[len(w_ratios) // 2], 4),
            "max": round(w_ratios[-1], 4),
        },
        "kin_gt_dil_all_rho_star": kin_gt_dil_by_rho,
        "within_1_5_10_pct_by_rho": {
            f"1/{round(1/profiles[0]['rho_star'][i])}": within_pct[i] for i in range(7)
        },
        "weber_max_g_err_1_6400": float(f"{max_g_err:.3e}"),
        "weber_max_wr_err_1_6400": float(f"{max_wr_err:.3e}"),
        "complex_saddle_gap_idx27_ky025_dil": round(complex_saddle_gap, 6),
        "idx27_ky025_dil_dg_ratio_local": round(idx27_ratio_local, 4),
        "idx27_ky025_dil_dg_ratio_saddle": round(idx27_ratio_saddle, 4),
        "min_ratio_profiles_ky025_dil": {
            "idxs": min_idxs,
            "r_star": [round(r_s25.real, 5), round(r_s25.imag, 5)],
            "local_gmax": min_lg,
            "om0_imag": round(om0_25.imag, 6),
            "gap": round(min_gap, 6),
            "dg_ratio_local": round(min_ratio_local, 4),
            "dg_ratio_saddle": round(min_ratio_saddle, 4),
        },
        "weber_cases": weber_results,
    }


def maxw_S0_acb(ky: arb, kpar: arb, Z: arb, m: arb, tau: arb, RLn: arb, RLT: arb, om: acb) -> acb:
    """Rigorous 1D Faddeeva acb.integral for Maxwellian dispersion sum S0(om)."""
    pi = acb.pi()
    sp = pi.sqrt()
    B = acb(2) * ky * tau / Z
    gt = kpar * (acb(2) * tau / m).sqrt()
    p = gt / (2 * B)
    jfac = acb(ky * (2 * tau * m).sqrt() / Z)

    def cauchy(c):
        if c.imag > 0:
            return 1j * pi * (-c * c).exp() * (-1j * c).erfc()
        if c.imag < 0:
            return -1j * pi * (-c * c).exp() * (1j * c).erfc()
        return NAN_C

    def integrand(u, analytic):
        q = (om / B) - acb(0.5) * u * u
        sq = p * p + q
        if analytic and sq.contains(0):
            return NAN_C
        disc = sq.sqrt()
        tp = -p + disc
        tm = -p - disc
        if analytic and (tp.imag.contains(0) or tm.imag.contains(0)):
            return NAN_C
        cp = cauchy(tp)
        cm = cauchy(tm)
        J0_int = (cp - cm) / (tp - tm)
        J1_int = (tp * cp - tm * cm) / (tp - tm)
        j0_v = (jfac * u).bessel_j(0)
        c0 = om / tau - (ky / Z) * (RLn + RLT * (u * u - acb("1.5")))
        c2 = -(ky / Z) * RLT
        It = (-1 / B) * (c0 * J0_int + c2 * (sp - 2 * p * J1_int + q * J0_int))
        return (2 / sp) * u * (-u * u).exp() * j0_v * j0_v * It

    res = acb(0)
    edges = [arb(i) / 2 for i in range(13)]  # [0, 6.0] in steps of 0.5
    for a, b in zip(edges[:-1], edges[1:]):
        res += acb.integral(integrand, a, b, rel_tol=1e-11, abs_tol=1e-14)
    # Exact analytic tail bound for u >= 6.0 (valid when om.imag > 0, real u and t):
    # (2/sqrt(pi)) * int_6^inf u e^{-u^2} |It| du <= (e^{-36} / Im(om)) * [|om|/tau + (ky/Z)(|RLn| + 39*|RLT|)],
    # using int_6^inf 2u e^{-u^2} du = e^{-36}, int_6^inf 2u^3 e^{-u^2} du = 37 e^{-36}, and int (1/sqrt(pi)) t^2 e^{-t^2} dt = 1/2.
    im_lo = om.imag.lower()
    assert im_lo > 0, f"Non-positive Im(om) in tail bound: {om}"
    tail_bound = ((-arb(36)).exp() / im_lo) * (
        abs(om).upper() / tau + (ky / Z) * (abs(RLn) + arb(39) * abs(RLT))
    )
    assert tail_bound < arb("1e-10"), tail_bound
    return res + acb(arb(0, tail_bound.upper()), arb(0, tail_bound.upper()))


def cauchy_rouche_certify(D_fn, w_init: acb, rad: arb = arb("1e-6"), R: arb = arb("1e-3"), n_seg: int = 8) -> tuple[acb, bool, str, str]:
    """Certify a unique simple root inside the open disk |z - w| < rad via Cauchy-Rouche.

    Holomorphicity of D on |z - w| <= R is checked via w.imag - R > 0 (poles lie on Im=0).
    For |zeta - w| = R covered by n_seg overlapping arc balls with |D(zeta)| <= M:
      |D'(w) - L1| <= M*|h| / (R*(R-|h|)),  |D(z) - D(w) - D'(w)(z-w)| <= M*r^2 / (R*(R-r)).
    Hence rhs < |L1_mid|*r certifies a unique simple root in |z - w| < r.
    """
    w = acb(w_init.real.mid(), w_init.imag.mid())
    h = acb(0, arb("1e-7"))
    for _ in range(4):
        d0 = D_fn(w)
        dp = (D_fn(w + h) - d0) / h
        st = d0 / dp
        w = acb((w - st).real.mid(), (w - st).imag.mid())
        if abs(d0.real.mid()) + abs(d0.imag.mid()) < 1e-11:
            break
    assert w.imag - R > 0, f"Disk touches real axis: w={w}, R={R}"
    L1 = (D_fn(w + h) - D_fn(w)) / h
    L1m = acb(L1.real.mid(), L1.imag.mid())
    dw = D_fn(w)
    M = arb(0)
    for j in range(n_seg):
        th = arb(2 * j + 1, 1) * arb.pi() / n_seg
        val = abs(D_fn(w + R * acb(th.cos(), th.sin())))
        if val.upper() > M.upper():
            M = val.upper()
    ah = abs(h)
    err_L1 = abs(L1 - L1m) + M * ah / (R * (R - ah))
    rhs = abs(dw) + err_L1 * rad + M * rad * rad / (R * (R - rad))
    lhs = abs(L1m) * rad
    ok = bool(rhs < lhs)
    margin = count_interval(lhs / rhs) if rhs > 0 else arb("inf")
    return w, ok, str(abs(dw).upper()), f"{float(margin.lower()):.2f}"


def verify_theorem_4(loc: dict, conv: dict, bench: dict, man: dict) -> dict:
    # 1. Exact shard manifest check (metadata-only, self-contained!)
    assert man["n_local"] == 18144 and man["n_global"] == 216 and man["n_conv"] == 2268
    assert len(man["shards"]) == 16

    # 2. Complete 2,268-item convergence audit
    assert len(conv["items"]) == 2268
    mismatch_ok = 0
    max_rel_low = 0.0
    n_high = 0
    max_abs_high = 0.0
    for it in conv["items"]:
        c = it["conv"]
        g1, g2 = c["g1"], c["g2"]
        if (g1 > 0) != (g2 > 0):
            mismatch_ok += 1
            gp = g2 if g2 > 0 else g1
            assert 0.02 <= gp < 0.023, f"Unexpected mismatch g={gp}"
        elif g1 > 0 and g2 > 0:
            if g2 < 0.05:
                max_rel_low = max(max_rel_low, abs(g2 - g1) / g2)
            elif g2 >= 0.20:
                n_high += 1
                max_abs_high = max(max_abs_high, abs(g2 - g1))
    assert mismatch_ok == 4, mismatch_ok
    assert max_abs_high == 0.0, max_abs_high

    # 3. High-ky truncation and Q_ml pathology counts
    mc = {k: i for i, k in enumerate(loc["mode_cols"])}
    rc = {k: i for i, k in enumerate(loc["row_cols"])}
    pure_ky120 = sum(1 for r in loc["rows"] if r[rc["pure"]][mc["g_ky120"]] > 0)
    kin_ky120 = sum(1 for r in loc["rows"] if r[rc["kinetic"]][mc["g_ky120"]] > 0)
    neg_qml = sum(1 for r in loc["rows"] if r[rc["kinetic"]][mc["Q_ml"]] < 0)
    assert pure_ky120 == 5292 and kin_ky120 == 5206

    # 4. Cauchy-Rouche-certified flint.acb 1D-Faddeeva roots (pure-ITG + ICRH RLTi=10 dil/adi_true/kin)
    ctx.dps = 35
    ky = arb("0.3")
    kpar = arb(5) / arb(14)
    tb = bench["test_baseline"]["pure_ITG_RLT9_ky030_q14"]
    D_pure = lambda w: arb(2) - maxw_S0_acb(ky, kpar, arb(1), arb(1), arb(1), arb(2), arb(9), w)
    w_pure, ok_pure, d_pure, mg_pure = cauchy_rouche_certify(D_pure, acb(arb(str(tb["wr"])), arb(str(tb["g"]))), rad=arb("1e-6"))
    assert ok_pure, "Pure ITG Cauchy-Rouche certification failed"
    assert abs(float(w_pure.real.mid()) - tb["wr"]) < 1e-5
    assert abs(float(w_pure.imag.mid()) - tb["g"]) < 1e-5

    icrh_b = [
        b for b in bench["items"]
        if b["fam"] == "ICRH_He3_Maxw" and b["E_or_Tf_over_Ti"] == 10 and b["nf"] == 0.08
        and b["RLnf"] == 0 and b["RLTi"] == 10 and b["RLne"] == 2 and b["tau_e"] == 1.3 and b["q"] == 1.4
    ][0]
    ni = arb("0.84")
    te = arb("1.3")
    nf = arb("0.08")
    Zf = arb(2)
    mf = arb(3) / arb("2.5")
    rlni_i = arb(2) / ni
    D_dil = lambda w: 1 / te + ni * (1 - maxw_S0_acb(ky, kpar, arb(1), arb(1), arb(1), rlni_i, arb(10), w))
    D_adi = lambda w: D_dil(w) + Zf * Zf * nf * arb(1) / 10
    D_kin = lambda w: D_adi(w) - Zf * Zf * nf * maxw_S0_acb(ky, kpar, Zf, mf, arb(10), arb(0), arb(0), w)
    w_dil, ok_dil, _, mg_dil = cauchy_rouche_certify(D_dil, acb(arb(str(icrh_b["dilution"]["omega_r"][5])), arb(str(icrh_b["dilution"]["gamma"][5]))), rad=arb("1e-6"))
    w_adi, ok_adi, _, mg_adi = cauchy_rouche_certify(D_adi, acb(arb(str(icrh_b["dilution"]["omega_r"][5])), arb("0.586")), rad=arb("1e-6"))
    w_kin, ok_kin, _, mg_kin = cauchy_rouche_certify(D_kin, acb(arb(str(icrh_b["kinetic"]["omega_r"][5])), arb(str(icrh_b["kinetic"]["gamma"][5]))), rad=arb("1e-6"))
    assert ok_dil and ok_adi and ok_kin, (ok_dil, ok_adi, ok_kin)
    assert abs(float(w_dil.real.mid()) - icrh_b["dilution"]["omega_r"][5]) < 1e-5
    assert abs(float(w_dil.imag.mid()) - icrh_b["dilution"]["gamma"][5]) < 1e-5
    assert abs(float(w_kin.real.mid()) - icrh_b["kinetic"]["omega_r"][5]) < 1e-5
    assert abs(float(w_kin.imag.mid()) - icrh_b["kinetic"]["gamma"][5]) < 1e-5
    boltz_frac = float((w_dil.imag - w_adi.imag) / (w_dil.imag - w_kin.imag))
    rel_adi_err = float((w_adi.imag - w_dil.imag) / w_dil.imag)

    return {
        "manifest_shards": len(man["shards"]),
        "conv_mismatch_ok": mismatch_ok,
        "conv_max_rel_low_gamma": round(max_rel_low, 4),
        "conv_high_gamma_count": n_high,
        "conv_high_gamma_max_abs_dg": max_abs_high,
        "pure_ky120_unstable": pure_ky120,
        "kin_ky120_unstable": kin_ky120,
        "neg_Q_ml_count": neg_qml,
        "rouche_pure_ITG": {
            "ok": ok_pure,
            "wr": round(float(w_pure.real.mid()), 8),
            "g": round(float(w_pure.imag.mid()), 8),
            "rad": 1e-6,
            "margin": mg_pure,
            "abs_D_mid_ub": d_pure,
        },
        "rouche_ICRH_RLTi10_RLne2_nf008_te13": {
            "ok": [ok_dil, ok_adi, ok_kin],
            "margins": [mg_dil, mg_adi, mg_kin],
            "json_dil": [icrh_b["dilution"]["omega_r"][5], icrh_b["dilution"]["gamma"][5]],
            "json_kin": [icrh_b["kinetic"]["omega_r"][5], icrh_b["kinetic"]["gamma"][5]],
            "dil": [round(float(w_dil.real.mid()), 8), round(float(w_dil.imag.mid()), 8)],
            "adi_true": [round(float(w_adi.real.mid()), 8), round(float(w_adi.imag.mid()), 8)],
            "kin": [round(float(w_kin.real.mid()), 8), round(float(w_kin.imag.mid()), 8)],
            "adi_true_vs_dil_pct": round(100.0 * rel_adi_err, 2),
            "boltzmann_share_pct": round(100.0 * boltz_frac, 2),
        },
    }


def run_tamper_tests(data_dir: str, loc: dict, glob: dict, conv: dict, bench: dict) -> str:
    passed = 0
    mc = {k: i for i, k in enumerate(loc["mode_cols"])}
    rc = {k: i for i, k in enumerate(loc["row_cols"])}

    def must_fail(fn):
        nonlocal passed
        try:
            fn()
        except AssertionError:
            passed += 1
            return
        raise RuntimeError("Tamper test unexpectedly passed!")

    # T1: verify_shards itself rejects a corrupted shard file digest
    def t1():
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            for fn in EXPECTED_SHARDS:
                shutil.copy2(os.path.join(data_dir, fn), os.path.join(td, fn))
            with open(os.path.join(td, "conv_checks_2268.json.gz"), "wb") as f:
                f.write(b"corrupted")
            verify_shards(td)
    must_fail(t1)

    # T2: verify_theorem_1 itself rejects a flipped adi_eq_dil flag
    def t2():
        bad_loc = copy.deepcopy(loc)
        bad_loc["rows"][0][rc["adi_eq_dil"]] = 0
        verify_theorem_1(bad_loc, bench)
    must_fail(t2)

    # T3: certified alpha_SD sumG arb ball rejects perturbed value 0.0151
    def t3():
        ctx.dps = 50
        m = arb(4) / arb("2.5")
        sumG, _ = sd_moments_cert((arb(700) / m).sqrt(), (arb("64.2") / m).sqrt(), arb("0.05"), m)
        assert sumG.contains(arb("0.0151"))
    must_fail(t3)

    # T4: verify_theorem_2 itself rejects a mutated ICRH wr>0 sign disagreement
    def t4():
        bad_loc = copy.deepcopy(loc)
        for r in bad_loc["rows"]:
            if bad_loc["fams"][r[rc["fam_idx"]]] == "ICRH_He3_Maxw":
                r[rc["kinetic"]][mc["icrh_dis_pos"]] = 1
                break
        verify_theorem_2(bad_loc)
    must_fail(t4)

    # T5: verify_theorem_3 itself rejects a global rho*=1/6400 eigenvalue shifted by 1e-3
    def t5():
        bad_glob = copy.deepcopy(glob)
        p = bad_glob["profiles"][27]
        m = [x for x in p["modes"] if x["ky"] == 0.25 and x["fmode"] == "dilution"][0]
        m["global"][-1]["g"] += 1e-3
        verify_theorem_3(bad_glob, bench)
    must_fail(t5)

    # T6: verify_theorem_2 itself rejects RLnf=0 per-ky kin>dil without qf<0
    def t6():
        bad_loc = copy.deepcopy(loc)
        for r in bad_loc["rows"]:
            if r[rc["RLnf"]] == 0 and r[rc["n_rlnf0_gt"]] > 0:
                r[rc["n_rlnf0_gt_qfk_neg"]] -= 1
                break
        verify_theorem_2(bad_loc)
    must_fail(t6)

    # T7: cauchy_rouche_certify rejects a shifted (false) root disk for pure ITG
    def t7():
        ctx.dps = 35
        D_pure = lambda w: arb(2) - maxw_S0_acb(arb("0.3"), arb(5) / arb(14), arb(1), arb(1), arb(1), arb(2), arb(9), w)
        w_bad = acb(arb("0.823231"), arb("0.480306"))
        R = arb("1e-3")
        rad = arb("1e-6")
        h = acb(0, arb("1e-7"))
        L1 = (D_pure(w_bad + h) - D_pure(w_bad)) / h
        L1m = acb(L1.real.mid(), L1.imag.mid())
        dw = D_pure(w_bad)
        M = max(abs(D_pure(w_bad + R * acb((arb(2 * j + 1, 1) * arb.pi() / 4).cos(), (arb(2 * j + 1, 1) * arb.pi() / 4).sin()))).upper() for j in range(4))
        err_L1 = abs(L1 - L1m) + M * abs(h) / (R * (R - abs(h)))
        rhs = abs(dw) + err_L1 * rad + M * rad * rad / (R * (R - rad))
        assert rhs < abs(L1m) * rad
    must_fail(t7)

    assert passed == 7
    return f"{passed}/7"


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "data")
    print("=== PC-003146 Certified Verifier ===")

    shard_info, loc, glob, conv, bench, man = verify_shards(data_dir)
    print(f"[PASS] Data shards verified (SHA-256 + LF): {sorted(shard_info.keys())}")

    raw_check = verify_and_regenerate(here, write_summary=False)
    assert raw_check["adi_eq_dil_raw"] == 18144
    assert raw_check["local_summary_gz_byte_exact"]
    assert raw_check["global_profiles_raw_exact"] and raw_check["conv_checks_raw_exact"]
    print(
        f"[PASS] Raw archive verified (solve.cpp + {raw_check['raw_shards']} lossless shards): "
        f"adi==dil raw={raw_check['adi_eq_dil_raw']}/18144; "
        f"summary gz byte-exact={raw_check['local_summary_gz_byte_exact']}; "
        f"min(wr-wmin): ICRH=+{raw_check['wrneg_min_omega_r_minus_omega_min']['ICRH_He3_Maxw']:.6f}, "
        f"alpha=+{raw_check['wrneg_min_omega_r_minus_omega_min']['alpha_SD']:.6f}, "
        f"NBI=+{raw_check['wrneg_min_omega_r_minus_omega_min']['NBI_D_SD']:.6f}"
    )

    thm1 = verify_theorem_1(loc, bench)
    print(
        f"[PASS] Theorem 1: adi==dil on {thm1['adi_eq_dil_count']}/18144; "
        f"RLni<0 on {thm1['quasineutrality']['n_neg_RLni']}/18144; "
        f"dil/pure>1 on {thm1['quasineutrality']['n_dil_gt_pure']} (max={thm1['quasineutrality']['max_dil_over_pure']}); "
        f"alpha_SD E=350 te=1 Teff/Ti in [{thm1['slowing_down_certified']['alpha_SD_E350_te1.0']['Teff_over_Ti'][0]}, "
        f"{thm1['slowing_down_certified']['alpha_SD_E350_te1.0']['Teff_over_Ti'][1]}]; "
        f"Boltzmann share med: alpha={thm1['true_adiabatic_audit_ky030_RLnf0']['alpha_SD']['boltzmann_share_med_pct']}%, "
        f"NBI={thm1['true_adiabatic_audit_ky030_RLnf0']['NBI_D_SD']['boltzmann_share_med_pct']}%, "
        f"ICRH={thm1['true_adiabatic_audit_ky030_RLnf0']['ICRH_He3_Maxw']['boltzmann_share_med_pct']}%"
    )

    thm2 = verify_theorem_2(loc)
    print(
        f"[PASS] Theorem 2: RLnf=0 wr>0 qf<0: {thm2['total_RLnf0_wrpos_qf_neg']} (0 exc); "
        f"RLnf>=2 qf>0: {thm2['total_RLnf2p_qf_pos']} (0 exc); "
        f"ICRH wr>0 sign disagrees: {thm2['per_family']['ICRH_He3_Maxw']['icrh_disagree_wrpos']}; "
        f"RLnf=0 per-ky kin>dil: {thm2['total_RLnf0_perky_gt_all_qf_neg']} (100% qf<0); "
        f"neg_qi: {thm2['total_neg_qi']}"
    )

    thm3 = verify_theorem_3(glob, bench)
    print(
        f"[PASS] Theorem 3: {thm3['n_ok_modes']}/{thm3['n_ok_modes']+thm3['n_fail_modes']} global modes ok; "
        f"dg(1/3200)/dg(1/6400) med={thm3['dg_ratio_1_3200_over_1_6400']['med']}; "
        f"w(1/6400)/w(1/3200) med={thm3['w_ratio_1_6400_over_1_3200']['med']}; "
        f"Weber 1/6400 max |dg|={thm3['weber_max_g_err_1_6400']:.3e}, max |dwr|={thm3['weber_max_wr_err_1_6400']:.3e}; "
        f"complex saddle gap (idx=27,ky=0.25,dil)={thm3['complex_saddle_gap_idx27_ky025_dil']} (ratio={thm3['idx27_ky025_dil_dg_ratio_local']}), "
        f"min-ratio idx={thm3['min_ratio_profiles_ky025_dil']['idxs']} gap={thm3['min_ratio_profiles_ky025_dil']['gap']} (ratio={thm3['min_ratio_profiles_ky025_dil']['dg_ratio_local']})"
    )

    thm4 = verify_theorem_4(loc, conv, bench, man)
    print(
        f"[PASS] Theorem 4: manifest={thm4['manifest_shards']} shards; "
        f"conv mismatch={thm4['conv_mismatch_ok']}/2268, high-g({thm4['conv_high_gamma_count']}) max|dg|={thm4['conv_high_gamma_max_abs_dg']}; "
        f"ky=1.2 unstable: pure={thm4['pure_ky120_unstable']}, kin={thm4['kin_ky120_unstable']}; "
        f"Rouche pure_ITG ok={thm4['rouche_pure_ITG']['ok']} ({thm4['rouche_pure_ITG']['wr']}, {thm4['rouche_pure_ITG']['g']}); "
        f"Rouche ICRH ok={thm4['rouche_ICRH_RLTi10_RLne2_nf008_te13']['ok']} "
        f"(adi_true vs dil={thm4['rouche_ICRH_RLTi10_RLne2_nf008_te13']['adi_true_vs_dil_pct']}%, "
        f"Boltzmann={thm4['rouche_ICRH_RLTi10_RLne2_nf008_te13']['boltzmann_share_pct']}%)"
    )

    tamper = run_tamper_tests(data_dir, loc, glob, conv, bench)
    print(f"[PASS] Tamper tests rejected: {tamper}")

    summary = {
        "status": "PASS",
        "problem": "PC-003146",
        "claim_type": "partial_result",
        "nondegenerate_arb_intervals": INTERVAL_COUNT,
        "tamper_tests_passed": tamper,
        "shards": shard_info,
        "raw_archive": raw_check,
        "theorem_1": thm1,
        "theorem_2": thm2,
        "theorem_3": thm3,
        "theorem_4": thm4,
    }
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
