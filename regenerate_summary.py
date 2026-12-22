#!/usr/bin/env python3
"""Regenerate and verify PC-003146 summary data directly from the 16 raw shards.

Verifies:
  1. solve.cpp and all 16 lossless gzip-compressed raw simulation shards
     (data/raw_shards/results_0..15.json.gz) against the uncompressed byte counts
     and SHA-256 digests recorded in data/raw_shards_manifest.json.gz.
  2. Direct full-spectrum adiabatic == dilution equality on all 18,144/18,144 local
     records (without reading pre-aggregated summary flags).
  3. Dataset-wide Theorem 2 totals and finite-k_parallel paraboloid margins
     (omega_r - omega_min, with omega_min = -k_par^2 * Z_f / (4 * k_y * m_f)) for
     every omega_r < 0 kinetic mode across all three energetic-ion families.
  4. Byte-exact regeneration of data/local_summary_18144.json.gz (and exact match
     of data/global_profiles_216.json.gz and data/conv_checks_2268.json.gz).

Usage:
  python3 regenerate_summary.py           # verify only (no files modified)
  python3 regenerate_summary.py --write   # rewrite data/local_summary_18144.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys

FAMS = ["alpha_SD", "NBI_D_SD", "ICRH_He3_Maxw"]
FAM_INDEX = {f: i for i, f in enumerate(FAMS)}
ZF_MAP = {"alpha_SD": 2.0, "NBI_D_SD": 1.0, "ICRH_He3_Maxw": 2.0}
MF_MAP = {"alpha_SD": 4.0 / 2.5, "NBI_D_SD": 2.0 / 2.5, "ICRH_He3_Maxw": 3.0 / 2.5}

MODE_COLS = [
    "gmax",
    "chi_ml",
    "Q_ml",
    "ky_pk",
    "wr_pk",
    "g_ky005",
    "g_ky120",
    "g_ky030",
    "wr_ky030",
    "qi_ky030",
    "qf_ky030",
    "n_pos",
    "n_neg_qi",
    "n_neg_wr",
    "n_pos_wr",
    "n_pos_qf",
    "n_neg_qf",
    "n_wrpos_qf_pos",
    "n_wrpos_qf_neg",
    "n_wrneg_qf_pos",
    "icrh_dis_pos",
    "icrh_dis_neg",
]

ROW_COLS = [
    "fam_idx",
    "E_or_Tf_over_Ti",
    "nf",
    "RLnf",
    "RLTi",
    "RLne",
    "tau_e",
    "q",
    "adi_eq_dil",
    "n_rlnf0_gt",
    "n_rlnf0_gt_qfk_neg",
    "kinetic",
    "dilution",
    "pure",
]


def summarize_mode(sp: dict, kys: list[float], fam: str, E_or_Tf: float, RLnf: float, check_icrh: bool) -> list:
    g = sp["gamma"]
    wr = sp["omega_r"]
    qi = sp["qi"]
    qf = sp["qf"]
    gmax = sp["gmax"]
    ky_pk = -1.0
    wr_pk = None
    if gmax > 0:
        best_i = max(range(len(kys)), key=lambda i: g[i])
        ky_pk = kys[best_i]
        wr_pk = wr[best_i]
    ik030 = kys.index(0.3)
    n_pos = 0
    n_neg_qi = 0
    n_neg_wr = 0
    n_pos_wr = 0
    n_pos_qf = 0
    n_neg_qf = 0
    n_wrpos_qf_pos = 0
    n_wrpos_qf_neg = 0
    n_wrneg_qf_pos = 0
    icrh_dis_pos = 0
    icrh_dis_neg = 0
    for i, ky in enumerate(kys):
        gi = g[i]
        if gi <= 0:
            continue
        wri = wr[i]
        qii = qi[i]
        qfi = qf[i]
        n_pos += 1
        if qii < 0:
            n_neg_qi += 1
        if wri is not None:
            if wri < 0:
                n_neg_wr += 1
                if qfi > 0:
                    n_wrneg_qf_pos += 1
            elif wri > 0:
                n_pos_wr += 1
                if qfi > 0:
                    n_wrpos_qf_pos += 1
                elif qfi < 0:
                    n_wrpos_qf_neg += 1
        if qfi > 0:
            n_pos_qf += 1
        elif qfi < 0:
            n_neg_qf += 1
        if check_icrh and fam == "ICRH_He3_Maxw" and wri is not None:
            rhs = RLnf - 2.0 * wri / (ky * E_or_Tf)
            if abs(rhs) > 1e-12 and (qfi > 0) != (rhs > 0):
                if wri > 0:
                    icrh_dis_pos += 1
                elif wri < 0:
                    icrh_dis_neg += 1
    return [
        gmax,
        sp["chi_ml"],
        sp["Q_ml"],
        ky_pk,
        wr_pk,
        g[0],
        g[-1],
        g[ik030],
        wr[ik030],
        qi[ik030],
        qf[ik030],
        n_pos,
        n_neg_qi,
        n_neg_wr,
        n_pos_wr,
        n_pos_qf,
        n_neg_qf,
        n_wrpos_qf_pos,
        n_wrpos_qf_neg,
        n_wrneg_qf_pos,
        icrh_dis_pos,
        icrh_dis_neg,
    ]


def verify_and_regenerate(repo_dir: str, write_summary: bool = False) -> dict:
    data_dir = os.path.join(repo_dir, "data")
    raw_dir = os.path.join(data_dir, "raw_shards")
    man = json.loads(gzip.open(os.path.join(data_dir, "raw_shards_manifest.json.gz"), "rb").read())

    # 1. Verify standalone solve.cpp against manifest
    solve_path = os.path.join(repo_dir, "solve.cpp")
    with open(solve_path, "rb") as f:
        solve_bytes = f.read()
    solve_sha = hashlib.sha256(solve_bytes).hexdigest()
    assert len(solve_bytes) == man["source_code"]["bytes"], (len(solve_bytes), man["source_code"]["bytes"])
    assert solve_sha == man["source_code"]["sha256"], (solve_sha, man["source_code"]["sha256"])

    # 2. Verify all 16 lossless gzip-9 raw shards and collect items
    raw_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".json.gz"))
    expected_files = sorted(s["file"] + ".gz" for s in man["shards"])
    assert raw_files == expected_files, f"Raw shard set mismatch: {raw_files}"

    local_items = []
    global_items = []
    conv_items = []
    kys = None
    global_ky = None
    grid = None
    total_raw_bytes = 0
    total_gz_bytes = 0

    # Independent direct per-ky accumulators (never reading summary flags)
    adi_eq_dil_raw = 0
    rlnf0_gmax_lt = {f: 0 for f in FAMS}
    rlnf0_gmax_gt = {f: 0 for f in FAMS}
    rlnf5p_gmax_lt = {f: 0 for f in FAMS}
    rlnf0_wrpos_qf_neg = {f: 0 for f in FAMS}
    rlnf0_wrpos_qf_pos = {f: 0 for f in FAMS}
    rlnf0_wrneg_qf_pos = {f: 0 for f in FAMS}
    rlnf0_wrneg_qf_neg = {f: 0 for f in FAMS}
    rlnf2p_qf_pos = {f: 0 for f in FAMS}
    rlnf2p_qf_neg = {f: 0 for f in FAMS}
    rlnf0_perky_gt = {f: 0 for f in FAMS}
    rlnf0_perky_gt_qfk_neg = {f: 0 for f in FAMS}
    icrh_dis_pos = 0
    icrh_dis_neg = 0
    icrh_dis_neg_rlnf0 = 0
    icrh_wrneg_rlnf2p_qfpos = 0
    icrh_wrneg_rlnf2p_total = 0
    neg_qi_by_fam = {f: 0 for f in FAMS}
    neg_qi_non_kin = 0
    pure_ky120_unstable = 0
    kin_ky120_unstable = 0
    neg_qml_count = 0
    wrneg_count = {f: 0 for f in FAMS}
    wrneg_min_margin = {f: float("inf") for f in FAMS}
    wrneg_rlnf0_qfpos_gammas = []
    wrneg_rlnf0_qfneg_gammas = []
    min_qml_ratio = float("inf")

    for s in sorted(man["shards"], key=lambda x: x["task"]):
        gz_path = os.path.join(raw_dir, s["file"] + ".gz")
        with open(gz_path, "rb") as f:
            gz_bytes = f.read()
        total_gz_bytes += len(gz_bytes)
        dec = gzip.decompress(gz_bytes)
        total_raw_bytes += len(dec)
        assert len(dec) == s["bytes"], f"Byte mismatch for {s['file']}: {len(dec)} != {s['bytes']}"
        got_sha = hashlib.sha256(dec).hexdigest()
        assert got_sha == s["sha256"], f"SHA-256 mismatch for {s['file']}: {got_sha} != {s['sha256']}"
        obj = json.loads(dec)
        assert len(obj["items"]) == s["n_items"], (s["file"], len(obj["items"]), s["n_items"])
        if kys is None:
            kys = obj["ky"]
            global_ky = obj["global_ky"]
            grid = obj["grid"]
        else:
            assert obj["ky"] == kys
            assert obj["global_ky"] == global_ky
            assert obj["grid"] == grid

        for it in obj["items"]:
            if it["type"] == "global":
                global_items.append(it)
                continue
            assert it["type"] == "local"
            local_items.append(it)
            fam = it["fam"]
            Zf = ZF_MAP[fam]
            mf = MF_MAP[fam]
            kpar = 0.5 / it["q"]
            kin = it["kinetic"]
            dil = it["dilution"]
            adi = it["adiabatic"]
            pur = it["pure"]

            if adi == dil:
                adi_eq_dil_raw += 1

            if pur["gamma"][-1] > 0:
                pure_ky120_unstable += 1
            if kin["gamma"][-1] > 0:
                kin_ky120_unstable += 1
            if kin["Q_ml"] < 0:
                neg_qml_count += 1
                if dil["Q_ml"] > 0:
                    min_qml_ratio = min(min_qml_ratio, kin["Q_ml"] / dil["Q_ml"])

            if it["RLnf"] == 0 and dil["gmax"] > 0:
                if kin["gmax"] < dil["gmax"]:
                    rlnf0_gmax_lt[fam] += 1
                elif kin["gmax"] > dil["gmax"]:
                    rlnf0_gmax_gt[fam] += 1
            if it["RLnf"] >= 5 and dil["gmax"] > 0 and kin["gmax"] < dil["gmax"]:
                rlnf5p_gmax_lt[fam] += 1

            for i, ky in enumerate(kys):
                gk = kin["gamma"][i]
                gd = dil["gamma"][i]
                if it["RLnf"] == 0 and gd > 0 and gk > gd:
                    rlnf0_perky_gt[fam] += 1
                    if kin["qf"][i] < 0:
                        rlnf0_perky_gt_qfk_neg[fam] += 1
                if dil["qi"][i] < 0 or adi["qi"][i] < 0 or pur["qi"][i] < 0:
                    neg_qi_non_kin += 1
                if gk <= 0:
                    continue
                wr = kin["omega_r"][i]
                qi = kin["qi"][i]
                qf = kin["qf"][i]
                if qi < 0:
                    neg_qi_by_fam[fam] += 1
                if wr < 0:
                    wrneg_count[fam] += 1
                    wmin = -(kpar * kpar * Zf) / (4.0 * ky * mf)
                    margin = wr - wmin
                    if margin < wrneg_min_margin[fam]:
                        wrneg_min_margin[fam] = margin
                if it["RLnf"] == 0:
                    if wr > 0:
                        if qf < 0:
                            rlnf0_wrpos_qf_neg[fam] += 1
                        elif qf > 0:
                            rlnf0_wrpos_qf_pos[fam] += 1
                    elif wr < 0:
                        if qf > 0:
                            rlnf0_wrneg_qf_pos[fam] += 1
                            if fam == "ICRH_He3_Maxw":
                                wrneg_rlnf0_qfpos_gammas.append(gk)
                        elif qf < 0:
                            rlnf0_wrneg_qf_neg[fam] += 1
                            if fam == "ICRH_He3_Maxw":
                                wrneg_rlnf0_qfneg_gammas.append(gk)
                if it["RLnf"] >= 2:
                    if qf > 0:
                        rlnf2p_qf_pos[fam] += 1
                    elif qf < 0:
                        rlnf2p_qf_neg[fam] += 1
                if fam == "ICRH_He3_Maxw":
                    rhs = it["RLnf"] - 2.0 * wr / (ky * it["E_or_Tf_over_Ti"])
                    if wr < 0 and it["RLnf"] >= 2:
                        icrh_wrneg_rlnf2p_total += 1
                        if qf > 0:
                            icrh_wrneg_rlnf2p_qfpos += 1
                    if abs(rhs) > 1e-12 and (qf > 0) != (rhs > 0):
                        if wr > 0:
                            icrh_dis_pos += 1
                        elif wr < 0:
                            icrh_dis_neg += 1
                            if it["RLnf"] == 0:
                                icrh_dis_neg_rlnf0 += 1

            if "conv" in it:
                conv_items.append(
                    {
                        "E": it["E_or_Tf_over_Ti"],
                        "RLTi": it["RLTi"],
                        "RLne": it["RLne"],
                        "RLnf": it["RLnf"],
                        "conv": it["conv"],
                        "fam": fam,
                        "nf": it["nf"],
                        "q": it["q"],
                        "tau_e": it["tau_e"],
                    }
                )

    assert len(local_items) == man["n_local"] == 18144
    assert len(global_items) == man["n_global"] == 216
    assert len(conv_items) == man["n_conv"] == 2268
    assert adi_eq_dil_raw == 18144, adi_eq_dil_raw
    assert sum(rlnf0_wrpos_qf_pos.values()) == 0
    assert sum(rlnf2p_qf_neg.values()) == 0
    assert sum(rlnf0_gmax_gt.values()) == 0
    assert sum(rlnf5p_gmax_lt.values()) == 0
    assert rlnf0_perky_gt == rlnf0_perky_gt_qfk_neg
    assert icrh_dis_pos == 0 and icrh_dis_neg == 90 and icrh_dis_neg_rlnf0 == 90
    assert icrh_wrneg_rlnf2p_total == 208 and icrh_wrneg_rlnf2p_qfpos == 208
    assert neg_qi_non_kin == 0
    assert all(m > 0 for m in wrneg_min_margin.values())

    # 3. Regenerate local_summary_18144.json.gz deterministically
    local_items.sort(
        key=lambda it: (
            it["fam"],
            it["E_or_Tf_over_Ti"],
            it["nf"],
            it["RLnf"],
            it["RLTi"],
            it["RLne"],
            it["tau_e"],
            it["q"],
        )
    )
    rows = []
    for it in local_items:
        fam = it["fam"]
        kin = it["kinetic"]
        dil = it["dilution"]
        adi = it["adiabatic"]
        pur = it["pure"]
        n_gt = 0
        n_gt_neg = 0
        if it["RLnf"] == 0:
            for i in range(len(kys)):
                if dil["gamma"][i] > 0 and kin["gamma"][i] > dil["gamma"][i]:
                    n_gt += 1
                    if kin["qf"][i] < 0:
                        n_gt_neg += 1
        rows.append(
            [
                FAM_INDEX[fam],
                it["E_or_Tf_over_Ti"],
                it["nf"],
                it["RLnf"],
                it["RLTi"],
                it["RLne"],
                it["tau_e"],
                it["q"],
                1 if adi == dil else 0,
                n_gt,
                n_gt_neg,
                summarize_mode(kin, kys, fam, it["E_or_Tf_over_Ti"], it["RLnf"], True),
                summarize_mode(dil, kys, fam, it["E_or_Tf_over_Ti"], it["RLnf"], False),
                summarize_mode(pur, kys, fam, it["E_or_Tf_over_Ti"], it["RLnf"], False),
            ]
        )

    loc_obj = {
        "fams": FAMS,
        "grid": grid,
        "ky": kys,
        "mode_cols": MODE_COLS,
        "row_cols": ROW_COLS,
        "rows": rows,
        "schema": "PC-3146-local-summary-v1",
    }
    loc_raw = json.dumps(loc_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    loc_gz = gzip.compress(loc_raw, compresslevel=9, mtime=0)
    loc_path = os.path.join(data_dir, "local_summary_18144.json.gz")
    if write_summary:
        with open(loc_path, "wb") as f:
            f.write(loc_gz)
    with open(loc_path, "rb") as f:
        existing_gz = f.read()
    existing_raw = gzip.decompress(existing_gz)
    assert loc_raw == existing_raw, "Regenerated local_summary_18144 JSON bytes differ from archived file!"
    loc_gz_exact = loc_gz == existing_gz

    # 4. Cross-check global_profiles_216.json.gz and conv_checks_2268.json.gz directly vs raw shards
    global_items.sort(
        key=lambda it: (
            it["fam"],
            it["E_or_Tf_over_Ti"],
            it["nf0"],
            it["wf"],
            it["g1"],
            it["wT"],
        )
    )
    glob_obj = {"global_ky": global_ky, "grid": grid, "profiles": global_items, "schema": "PC-3146-global-profiles-v1"}
    glob_raw = json.dumps(glob_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    existing_glob_raw = gzip.decompress(open(os.path.join(data_dir, "global_profiles_216.json.gz"), "rb").read())
    assert glob_raw == existing_glob_raw, "Regenerated global_profiles_216 JSON bytes differ from archived file!"

    conv_items.sort(
        key=lambda it: (it["fam"], it["E"], it["nf"], it["RLnf"], it["RLTi"], it["RLne"], it["tau_e"], it["q"])
    )
    conv_obj = {
        "grid_base": grid,
        "grid_doubled": {"fast": [2 * grid["fast"][0], 2 * grid["fast"][1]], "ion": [2 * grid["ion"][0], 2 * grid["ion"][1]]},
        "items": conv_items,
        "ky": 0.3,
        "schema": "PC-3146-conv-checks-v1",
    }
    conv_raw = json.dumps(conv_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    existing_conv_raw = gzip.decompress(open(os.path.join(data_dir, "conv_checks_2268.json.gz"), "rb").read())
    assert conv_raw == existing_conv_raw, "Regenerated conv_checks_2268 JSON bytes differ from archived file!"

    return {
        "raw_shards": len(raw_files),
        "raw_total_bytes": total_raw_bytes,
        "raw_gz_total_bytes": total_gz_bytes,
        "solve_cpp_sha256": solve_sha,
        "local_summary_raw_sha256": hashlib.sha256(loc_raw).hexdigest(),
        "local_summary_gz_sha256": hashlib.sha256(existing_gz).hexdigest(),
        "local_summary_gz_byte_exact": loc_gz_exact,
        "global_profiles_raw_exact": True,
        "conv_checks_raw_exact": True,
        "adi_eq_dil_raw": adi_eq_dil_raw,
        "total_RLnf0_wrpos_qf_neg": sum(rlnf0_wrpos_qf_neg.values()),
        "total_RLnf0_wrneg_qf_pos": sum(rlnf0_wrneg_qf_pos.values()),
        "total_RLnf0_wrneg_qf_neg": sum(rlnf0_wrneg_qf_neg.values()),
        "total_RLnf2p_qf_pos": sum(rlnf2p_qf_pos.values()),
        "total_RLnf0_perky_gt_all_qf_neg": sum(rlnf0_perky_gt.values()),
        "total_neg_qi": sum(neg_qi_by_fam.values()),
        "neg_qi_by_fam": neg_qi_by_fam,
        "rlnf0_gmax_lt_by_fam": rlnf0_gmax_lt,
        "rlnf0_wrpos_qf_neg_by_fam": rlnf0_wrpos_qf_neg,
        "rlnf2p_qf_pos_by_fam": rlnf2p_qf_pos,
        "rlnf0_perky_gt_by_fam": rlnf0_perky_gt,
        "icrh_disagree_wrpos": icrh_dis_pos,
        "icrh_disagree_wrneg": icrh_dis_neg,
        "icrh_disagree_wrneg_all_rlnf0": icrh_dis_neg_rlnf0 == icrh_dis_neg,
        "icrh_wrneg_rlnf2p_qfpos": [icrh_wrneg_rlnf2p_qfpos, icrh_wrneg_rlnf2p_total],
        "icrh_wrneg_rlnf0_qfpos_gamma_range": [round(min(wrneg_rlnf0_qfpos_gammas), 5), round(max(wrneg_rlnf0_qfpos_gammas), 5)],
        "icrh_wrneg_rlnf0_qfneg_gamma_range": [round(min(wrneg_rlnf0_qfneg_gammas), 5), round(max(wrneg_rlnf0_qfneg_gammas), 5)],
        "pure_ky120_unstable": pure_ky120_unstable,
        "kin_ky120_unstable": kin_ky120_unstable,
        "neg_Q_ml_count": neg_qml_count,
        "min_Q_ml_kin_over_dil": round(min_qml_ratio, 1),
        "wrneg_counts": wrneg_count,
        "wrneg_min_omega_r_minus_omega_min": {f: round(wrneg_min_margin[f], 6) for f in FAMS},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate and verify PC-003146 summary data from 16 raw shards.")
    ap.add_argument("--write", action="store_true", help="Rewrite data/local_summary_18144.json.gz deterministically.")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    res = verify_and_regenerate(here, write_summary=args.write)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
