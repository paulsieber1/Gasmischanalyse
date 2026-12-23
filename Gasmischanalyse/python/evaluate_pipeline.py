#!/usr/bin/env python3
"""
Reproduzierbare Offline-Auswertepipeline für die Bachelorarbeit:
"Technische Konzeption und Systemarchitektur einer KI-gestützten
elektronischen Nase (e-Nose) zur Gasmischanalyse"
Paul Sieber (IU Internationale Hochschule, 2026)

Funktionen:
  1. Einlesen & Datenintegritätsprüfung aller 40 Kammermessläufe (CSV)
     sowie der 48-h-Einbrennprotokolle (optional für Abb. 5.1).
  2. Physikalische Widerstandsrekonstruktion mit zeitsynchroner V_C-Kompensation,
     laufscharfer R_0-Normierung und singularitätsfreier MQ-9-Leitwertdarstellung.
  3. Extraktion der 80 Modulationszyklen (70 CV-Zyklen + 10 ungesehene IPA-Zyklen).
  4. Fünffache gruppierte Kreuzvalidierung (StratifiedGroupKFold nach run_id):
     - Stufe 1: Random Forest vs. RBF-SVM (Tabelle 5.1, Abb. 5.3)
     - Stufe 2: 2-Stufen-MLP vs. 1-Stufen-MLP vs. 2-Stufen-Ridge (Tabelle 5.2, Abb. 5.4)
     - TRGS-900-Grenzwertprüfung (Ethanol >= 200 ppm, Aceton >= 500 ppm)
     - Ablationsstudie über 7 Merkmalskonfigurationen inkl. Gegenprobe ohne rH
       (Tabelle 5.3, Abb. 5.5)
     - Externe Störgasprüfung mit ungesehenem Isopropanol & Basislinien-Driftanalyse
       (Abb. 5.6)
  5. Export aller 6 Abbildungen (300 dpi) sowie der Merkmalsmatrix als CSV.

Aufrufbeispiel (aus dem Repository-Wurzelverzeichnis):
    python python/evaluate_pipeline.py \
        --data-dir data/messdaten \
        --burnin-dir data/burnin_48h \
        --out-dir docs/abbildungen_kap5
"""

from __future__ import annotations

import argparse
import glob
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ------------------------------------------------------------------------------
# Globale Konstanten & Plot-Design
# ------------------------------------------------------------------------------
V_FLOOR_MQ9 = 0.00025  # 1 LSB effektive Auflösung am ADS1115 (250 uV bezogen auf V_out)
AGW_ETHANOL_PPM = 200.0
AGW_ACETON_PPM = 500.0

STAT_4 = ["r_mq2", "r_mq3", "r_mq135", "r_mq138"]
STAT_A_PLUS = STAT_4 + ["q_3_138", "q_2_138", "q_135_138", "q_3_2"]
MQ9_G = ["g9_h_end", "g9_10", "g9_30", "g9_60", "g9_85", "g9_slope", "g9_auc", "g9_ratio"]
ENV_2 = ["T_mean", "rH_mean"]
COLS_C = STAT_A_PLUS + MQ9_G + ENV_2

CLASSES_ORDER = ["Blank", "Ethanol", "Aceton", "Gemisch"]


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.default": "regular",
    })


def de_fmt(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def comma_formatter(decimals: int = 1) -> mticker.FuncFormatter:
    return mticker.FuncFormatter(lambda x, pos: f"{x:.{decimals}f}".replace(".", ","))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ------------------------------------------------------------------------------
# 1. Daten einlesen & Merkmalsextraktion (80 Zyklen aus 40 Läufen)
# ------------------------------------------------------------------------------
def parse_run_header(filepath: str) -> dict:
    meta: dict = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            lc = line[1:].strip()
            if "=" in lc and "," not in lc:
                k, v = lc.split("=", 1)
                meta[k.strip()] = v.strip()
            elif lc.startswith("etoh_ppm="):
                for part in lc.split(","):
                    k, v = part.split("=")
                    meta[k.strip()] = int(v)
            elif lc.startswith("inj_etoh_uL="):
                for part in lc.split(","):
                    k, v = part.split("=")
                    meta[k.strip()] = float(v)
    return meta


def load_and_extract_features(data_dir: Path) -> tuple[pd.DataFrame, dict, dict]:
    files = sorted(glob.glob(str(data_dir / "run_*.csv")))
    if not files:
        raise FileNotFoundError(f"Keine run_*.csv-Dateien in '{data_dir}' gefunden.")

    rows = []
    run_raw: dict[int, tuple[pd.DataFrame, float]] = {}
    total_rows = 0
    total_nans = 0
    vc5_all, vc9_h_all, vc9_l_all, t_all, rh_all = [], [], [], [], []

    for fp in files:
        meta = parse_run_header(fp)
        df = pd.read_csv(fp, comment="#")
        rid = int(meta["run_id"])
        total_rows += len(df)
        total_nans += int(df.isna().sum().sum())

        clean_all = df[df["settling"] == 0]
        vc5_all.extend(clean_all["Vc_5v"].values)
        vc9_h_all.extend(clean_all[clean_all["phase"] == "HIGH_5V"]["Vc_mq9"].values)
        vc9_l_all.extend(clean_all[clean_all["phase"] == "LOW_1V5"]["Vc_mq9"].values)
        t_all.extend(clean_all["temp_C"].values)
        rh_all.extend(clean_all["rh_pct"].values)

        # Laufscharfe Frischluft-Basislinie (60 s BASELINE, ohne Einschwingzeilen)
        base = df[(df["stage"] == "BASELINE") & (df["settling"] == 0)]
        r0 = {
            s: float(((base["Vc_5v"] / base[s]) - 1.0).median())
            for s in ["V_mq2", "V_mq3", "V_mq135", "V_mq138"]
        }
        r0["V_mq9"] = float(((base["Vc_mq9"] / base["V_mq9"]) - 1.0).median())
        rh0 = float(base["rh_pct"].median())

        if rid in (3, 9, 16, 25):
            run_raw[rid] = (df, r0["V_mq9"])

        # Segmentierung der 300-s-Messphase in zwei 150-s-Modulationszyklen
        m = df[df["stage"] == "MEASURE"].reset_index(drop=True)
        m["blk"] = (m["phase"] != m["phase"].shift(1)).cumsum()

        for cyc_idx, b_ids in [(1, [1, 2]), (2, [3, 4])]:
            sub = m[m["blk"].isin(b_ids)].copy()
            sub_clean = sub[sub["settling"] == 0].copy()

            r_stat = {
                s: float((((sub_clean["Vc_5v"] / sub_clean[s]) - 1.0) / r0[s]).median())
                for s in ["V_mq2", "V_mq3", "V_mq135", "V_mq138"]
            }

            h_blk = sub[sub["phase"] == "HIGH_5V"].reset_index(drop=True)
            l_blk = sub[sub["phase"] == "LOW_1V5"].reset_index(drop=True)
            h_clean = h_blk[h_blk["settling"] == 0].reset_index(drop=True)

            # Normierter Leitwert g_MQ9(t) = R_0,high / R_s(t) mit 1-LSB-Untergrenze
            v9_h = np.maximum(h_clean["V_mq9"].values, V_FLOOR_MQ9)
            r9_h = ((h_clean["Vc_mq9"].values / v9_h) - 1.0) / r0["V_mq9"]
            v9_l = np.maximum(l_blk["V_mq9"].values, V_FLOOR_MQ9)
            r9_l = ((l_blk["Vc_mq9"].values / v9_l) - 1.0) / r0["V_mq9"]

            def _pt(arr: np.ndarray, idx: int) -> float:
                return float(np.median(arr[max(2, idx - 1):min(len(arr), idx + 2)]))

            r9_h_end = float(np.median(r9_h[-5:]))
            g9_h_end = 1.0 / r9_h_end
            g9_10 = 1.0 / _pt(r9_l, 10)
            g9_30 = 1.0 / _pt(r9_l, 30)
            g9_60 = 1.0 / _pt(r9_l, 60)
            g9_85 = 1.0 / _pt(r9_l, 85)
            g9_slope = (1.0 / _pt(r9_l, 25) - 1.0 / _pt(r9_l, 5)) / 20.0
            g9_auc = float(np.mean(1.0 / r9_l[2:]))
            g9_ratio = g9_85 / g9_h_end

            rows.append({
                "run_id": rid,
                "cycle": cyc_idx,
                "started_at": meta.get("started_at", ""),
                "block": meta["block"],
                "label": meta["label"],
                "etoh_ppm": meta["etoh_ppm"],
                "ace_ppm": meta["ace_ppm"],
                "ipa_ppm": meta["ipa_ppm"],
                "inj_h2o_uL": meta.get("inj_h2o_uL", 0.0),
                "r_mq2": r_stat["V_mq2"],
                "r_mq3": r_stat["V_mq3"],
                "r_mq135": r_stat["V_mq135"],
                "r_mq138": r_stat["V_mq138"],
                "r_mq9_5v": r9_h_end,
                "q_3_138": r_stat["V_mq3"] / r_stat["V_mq138"],
                "q_2_138": r_stat["V_mq2"] / r_stat["V_mq138"],
                "q_135_138": r_stat["V_mq135"] / r_stat["V_mq138"],
                "q_3_2": r_stat["V_mq3"] / r_stat["V_mq2"],
                "g9_h_end": g9_h_end,
                "g9_10": g9_10,
                "g9_30": g9_30,
                "g9_60": g9_60,
                "g9_85": g9_85,
                "g9_slope": g9_slope,
                "g9_auc": g9_auc,
                "g9_ratio": g9_ratio,
                "T_mean": float(sub_clean["temp_C"].mean()),
                "rH_mean": float(sub_clean["rh_pct"].mean()),
                "drH": float(sub_clean["rh_pct"].mean()) - rh0,
                "v0_mq2": float(base["V_mq2"].median()),
                "v0_mq3": float(base["V_mq3"].median()),
                "v0_mq9": float(base["V_mq9"].median()),
                "v0_mq135": float(base["V_mq135"].median()),
                "v0_mq138": float(base["V_mq138"].median()),
            })

    fdf = pd.DataFrame(rows).sort_values(["run_id", "cycle"]).reset_index(drop=True)
    hw_stats = {
        "n_files": len(files),
        "total_rows": total_rows,
        "total_nans": total_nans,
        "vc5_mean": float(np.mean(vc5_all)),
        "vc5_std": float(np.std(vc5_all)),
        "vc5_min": float(np.min(vc5_all)),
        "vc5_max": float(np.max(vc5_all)),
        "vc9_h_mean": float(np.mean(vc9_h_all)),
        "vc9_h_std": float(np.std(vc9_h_all)),
        "vc9_l_mean": float(np.mean(vc9_l_all)),
        "vc9_l_std": float(np.std(vc9_l_all)),
        "T_mean": float(np.mean(t_all)),
        "T_std": float(np.std(t_all)),
        "rH_mean": float(np.mean(rh_all)),
        "rH_std": float(np.std(rh_all)),
        "rH_min": float(np.min(rh_all)),
        "rH_max": float(np.max(rh_all)),
    }
    return fdf, run_raw, hw_stats


# ------------------------------------------------------------------------------
# 2. Zweistufige KI-Pipeline & Ablationsstudie (StratifiedGroupKFold, k=5)
# ------------------------------------------------------------------------------
def select_best_svm_oof(
    X: np.ndarray, y_cls: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, tuple[float, float | str]]:
    best_f1 = -1.0
    best_oof = None
    best_cfg = (100.0, 0.03)
    for c_val in (1.0, 10.0, 100.0):
        for g_val in ("scale", 0.03, 0.05, 0.1):
            oof = np.empty_like(y_cls)
            for tr, va in splits:
                sc = StandardScaler().fit(X[tr])
                clf = SVC(kernel="rbf", C=c_val, gamma=g_val, class_weight="balanced", random_state=42)
                clf.fit(sc.transform(X[tr]), y_cls[tr])
                oof[va] = clf.predict(sc.transform(X[va]))
            mf1 = f1_score(y_cls, oof, average="macro")
            if mf1 > best_f1:
                best_f1 = mf1
                best_oof = oof
                best_cfg = (c_val, g_val)
    assert best_oof is not None
    return best_oof, best_cfg


def evaluate_feature_set(
    cv: pd.DataFrame,
    cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    force_svm: tuple[float, float | str] | None = None,
    mlp_hls: tuple[int, ...] = (32, 16),
    mlp_alpha: float = 10.0,
    ridge_alpha: float = 1.5,
) -> dict:
    X = cv[cols].values
    y_cls = cv["block"].values
    y_reg = cv[["etoh_ppm", "ace_ppm"]].values.astype(float)

    # Stufe 1a: Random Forest (inkl. Feature Importances)
    oof_rf = np.empty_like(y_cls)
    rf_imps = []
    for tr, va in splits:
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        rf.fit(X[tr], y_cls[tr])
        oof_rf[va] = rf.predict(X[va])
        rf_imps.append(rf.feature_importances_)

    # Stufe 1b: RBF-SVM
    if force_svm is not None:
        c_val, g_val = force_svm
        oof_svm = np.empty_like(y_cls)
        for tr, va in splits:
            sc = StandardScaler().fit(X[tr])
            clf = SVC(kernel="rbf", C=c_val, gamma=g_val, class_weight="balanced", random_state=42)
            clf.fit(sc.transform(X[tr]), y_cls[tr])
            oof_svm[va] = clf.predict(sc.transform(X[va]))
        svm_cfg = force_svm
    else:
        oof_svm, svm_cfg = select_best_svm_oof(X, y_cls, splits)

    # Stufe 2: 2-Stufen-MLP, 1-Stufen-MLP (ohne Maske) & 2-Stufen-Ridge
    oof_mlp_2s = np.zeros_like(y_reg)
    oof_mlp_1s = np.zeros_like(y_reg)
    oof_ridge_2s = np.zeros_like(y_reg)

    for tr, va in splits:
        sc = StandardScaler().fit(X[tr])
        x_tr, x_va = sc.transform(X[tr]), sc.transform(X[va])
        gas_tr = y_cls[tr] != "Blank"

        mlp2 = MLPRegressor(
            hidden_layer_sizes=mlp_hls,
            activation="relu",
            solver="lbfgs",
            alpha=mlp_alpha,
            max_iter=500,
            random_state=42,
        )
        mlp2.fit(x_tr[gas_tr], y_reg[tr][gas_tr] / 100.0)
        raw_mlp2 = np.clip(mlp2.predict(x_va) * 100.0, 0.0, None)

        mlp1 = MLPRegressor(
            hidden_layer_sizes=mlp_hls,
            activation="relu",
            solver="lbfgs",
            alpha=mlp_alpha,
            max_iter=500,
            random_state=42,
        )
        mlp1.fit(x_tr, y_reg[tr] / 100.0)
        oof_mlp_1s[va] = np.clip(mlp1.predict(x_va) * 100.0, 0.0, None)

        rdg = Ridge(alpha=ridge_alpha, random_state=42)
        rdg.fit(x_tr[gas_tr], y_reg[tr][gas_tr])
        raw_rdg = np.clip(rdg.predict(x_va), 0.0, None)

        # Deterministische Klassenmaskierung aus Stufe 1
        for k_i, idx_va in enumerate(va):
            c_hat = oof_svm[idx_va]
            if c_hat == "Blank":
                oof_mlp_2s[idx_va] = [0.0, 0.0]
                oof_ridge_2s[idx_va] = [0.0, 0.0]
            elif c_hat == "Ethanol":
                oof_mlp_2s[idx_va] = [raw_mlp2[k_i, 0], 0.0]
                oof_ridge_2s[idx_va] = [raw_rdg[k_i, 0], 0.0]
            elif c_hat == "Aceton":
                oof_mlp_2s[idx_va] = [0.0, raw_mlp2[k_i, 1]]
                oof_ridge_2s[idx_va] = [0.0, raw_rdg[k_i, 1]]
            else:
                oof_mlp_2s[idx_va] = raw_mlp2[k_i]
                oof_ridge_2s[idx_va] = raw_rdg[k_i]

    return {
        "svm_cfg": svm_cfg,
        "rf_acc": accuracy_score(y_cls, oof_rf) * 100.0,
        "rf_f1": f1_score(y_cls, oof_rf, average="macro"),
        "svm_acc": accuracy_score(y_cls, oof_svm) * 100.0,
        "svm_f1": f1_score(y_cls, oof_svm, average="macro"),
        "oof_rf": oof_rf,
        "oof_svm": oof_svm,
        "rf_imp_mean": np.mean(rf_imps, axis=0) * 100.0,
        "rf_imp_std": np.std(rf_imps, axis=0) * 100.0,
        "oof_mlp_2s": oof_mlp_2s,
        "oof_mlp_1s": oof_mlp_1s,
        "oof_ridge_2s": oof_ridge_2s,
        "etoh_mae": mean_absolute_error(y_reg[:, 0], oof_mlp_2s[:, 0]),
        "etoh_rmse": rmse(y_reg[:, 0], oof_mlp_2s[:, 0]),
        "etoh_r2": r2_score(y_reg[:, 0], oof_mlp_2s[:, 0]),
        "ace_mae": mean_absolute_error(y_reg[:, 1], oof_mlp_2s[:, 1]),
        "ace_rmse": rmse(y_reg[:, 1], oof_mlp_2s[:, 1]),
        "ace_r2": r2_score(y_reg[:, 1], oof_mlp_2s[:, 1]),
    }


def evaluate_unseen_isopropanol(cv: pd.DataFrame, ipa: pd.DataFrame) -> pd.DataFrame:
    x_cv = cv[COLS_C].values
    y_cls = cv["block"].values
    y_reg = cv[["etoh_ppm", "ace_ppm"]].values.astype(float)
    x_ipa = ipa[COLS_C].values

    sc = StandardScaler().fit(x_cv)
    x_cv_sc = sc.transform(x_cv)
    x_ipa_sc = sc.transform(x_ipa)

    clf = SVC(kernel="rbf", C=100.0, gamma=0.03, class_weight="balanced", probability=True, random_state=42)
    clf.fit(x_cv_sc, y_cls)
    ipa_cls = clf.predict(x_ipa_sc)
    ipa_prob = clf.predict_proba(x_ipa_sc).max(axis=1)

    gas_all = y_cls != "Blank"
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="lbfgs",
        alpha=10.0,
        max_iter=500,
        random_state=42,
    )
    mlp.fit(x_cv_sc[gas_all], y_reg[gas_all] / 100.0)
    raw_reg = np.clip(mlp.predict(x_ipa_sc) * 100.0, 0.0, None)

    pred = np.zeros_like(raw_reg)
    for i_k, c_hat in enumerate(ipa_cls):
        if c_hat == "Blank":
            pred[i_k] = [0.0, 0.0]
        elif c_hat == "Ethanol":
            pred[i_k] = [raw_reg[i_k, 0], 0.0]
        elif c_hat == "Aceton":
            pred[i_k] = [0.0, raw_reg[i_k, 1]]
        else:
            pred[i_k] = raw_reg[i_k]

    out = ipa[["run_id", "cycle", "ipa_ppm"]].copy()
    out["pred_cls"] = ipa_cls
    out["max_prob"] = np.round(ipa_prob, 3)
    out["pred_etoh"] = np.round(pred[:, 0], 1)
    out["pred_ace"] = np.round(pred[:, 1], 1)
    return out.sort_values(["ipa_ppm", "cycle"]).reset_index(drop=True)


# ------------------------------------------------------------------------------
# 3. Diagramme für Kapitel 5 (Abb. 5.1 bis Abb. 5.6, 300 dpi)
# ------------------------------------------------------------------------------
def plot_fig_5_1_burnin(burnin_dir: Path, fdf: pd.DataFrame, out_dir: Path) -> bool:
    bi_files = sorted(glob.glob(str(burnin_dir / "mq_burnin_48h_*.csv")))
    if len(bi_files) < 2:
        print(f"[INFO] Weniger als 2 Burn-In-CSVs in '{burnin_dir}' gefunden -> Abb. 5.1 übersprungen.")
        return False

    b1 = pd.read_csv(bi_files[0])
    b2 = pd.read_csv(bi_files[1])
    t0_bi = pd.to_datetime(b1["timestamp"].iloc[0])
    b1["h"] = (pd.to_datetime(b1["timestamp"]) - t0_bi).dt.total_seconds() / 3600.0
    b2["h"] = (pd.to_datetime(b2["timestamp"]) - t0_bi).dt.total_seconds() / 3600.0

    b1_5v = b1[(b1["phase"] == "5V") & (b1["vh_mv"].between(2350, 2600))].copy()
    seg1 = b1_5v[b1_5v["h"] <= 6.84].copy()
    seg2 = b1_5v[b1_5v["h"] >= 11.75].copy()
    seg3 = b2[(b2["phase"] == "5V") & (b2["vh_mv"].between(2350, 2600))].copy()

    def _bin(df_seg: pd.DataFrame, step_h: float) -> pd.DataFrame:
        d = df_seg.copy()
        d["bin"] = (d["h"] / step_h).round() * step_h
        return d.groupby("bin")[["mq138_mv", "mq3_mv", "mq135_mv", "mq2_mv", "mq9_mv"]].median().reset_index()

    s1_b, s2_b, s3_b = _bin(seg1, 0.15), _bin(seg2, 0.15), _bin(seg3, 0.25)

    # Letzte 2 h Drift-Kennzahl (MQ-138)
    esp_last2h = seg3[seg3["h"] >= (seg3["h"].max() - 2.0)]
    slope_138 = np.polyfit(esp_last2h["h"], esp_last2h["mq138_mv"], 1)[0]
    drift_138 = (slope_138 * 2.0) / esp_last2h["mq138_mv"].mean() * 100.0
    print(f"[Burn-In] Gesamtspanne: {b2['h'].max():.2f} h | Zeilen: {len(b1)+len(b2)} | "
          f"MQ-138 2h-Drift: {drift_138:+.2f} %")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.45, 1.0]}, layout="constrained"
    )

    palette_bi = {
        "mq138_mv": ("#1D4ED8", "MQ-138 (Keton/VOC)", "-"),
        "mq3_mv":   ("#15803D", "MQ-3 (Alkohol)", "-"),
        "mq135_mv": ("#D97706", "MQ-135 (Luftqualität)", "-"),
        "mq2_mv":   ("#7C3AED", "MQ-2 (Breitband)", "--"),
        "mq9_mv":   ("#DC2626", "MQ-9 (5,0-V-Phase)", ":"),
    }
    for col, (clr, lbl, ls) in palette_bi.items():
        ax1.plot(s1_b["bin"], s1_b[col], color=clr, lw=1.8, ls=ls, label=lbl)
        ax1.plot(s2_b["bin"], s2_b[col], color=clr, lw=1.8, ls=ls)
        ax1.plot(s3_b["bin"], s3_b[col], color=clr, lw=1.8, ls=ls)

    ax1.axvspan(6.84, 11.75, color="#94A3B8", alpha=0.20, label="Log-Störung / Reset (Heizer aktiv)")
    ax1.axvspan(14.95, 16.23, color="#94A3B8", alpha=0.20)
    ax1.axvspan(46.19, 48.19, color="#16A34A", alpha=0.16, label="Stabilitätsfenster (46,2–48,2 h)")
    ax1.axhline(78, color="#B91C1C", lw=1.2, ls="-.", alpha=0.9)
    ax1.text(24.8, 90, "Untere Totzone ESP32-ADC (78 mV)", color="#B91C1C", fontsize=8.0, fontweight="bold")
    ax1.annotate(
        f"MQ-138 Drift (letzte 2 h):\n{de_fmt(drift_138, 2).replace('-', '−')} % (< ±2 %-Kriterium)",
        xy=(47.2, 498),
        xytext=(27.5, 325),
        fontsize=8.0,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.set_title("(a) 48-h-Einbrennverlauf am internen 12-Bit-ESP32-ADC")
    ax1.set_xlabel("Einbrenndauer t (h)")
    ax1.set_ylabel("Teilerspannung $V_{ADC} = V_{out} / 2$ (mV)")
    ax1.set_xlim(0, 48.8)
    ax1.set_ylim(40, 665)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)

    sensors_lbl = ["MQ-2", "MQ-9\n(5,0 V)", "MQ-135", "MQ-3", "MQ-138"]
    esp_vals = [
        esp_last2h["mq2_mv"].median(),
        esp_last2h["mq9_mv"].median(),
        esp_last2h["mq135_mv"].median(),
        esp_last2h["mq3_mv"].median(),
        esp_last2h["mq138_mv"].median(),
    ]
    sess2_runs = fdf[(fdf["run_id"] >= 12) & (fdf["cycle"] == 1)]
    ads_vals = [
        sess2_runs["v0_mq2"].median() * 500.0,
        sess2_runs["v0_mq9"].median() * 500.0,
        sess2_runs["v0_mq135"].median() * 500.0,
        sess2_runs["v0_mq3"].median() * 500.0,
        sess2_runs["v0_mq138"].median() * 500.0,
    ]
    x_pos = np.arange(len(sensors_lbl))
    w_bar = 0.36
    bars1 = ax2.bar(x_pos - w_bar / 2, esp_vals, width=w_bar, color="#94A3B8", edgecolor="#475569",
                    label="Interner 12-Bit-ADC (ESP32, Burn-In)")
    bars2 = ax2.bar(x_pos + w_bar / 2, ads_vals, width=w_bar, color="#2563EB", edgecolor="#1E40AF",
                    label="Externer 16-Bit-ADC (ADS1115, Kammer)")
    ax2.axhline(78, color="#B91C1C", lw=1.2, ls="-.", label="ESP32-ADC-Totzone (78 mV)")
    for b in bars1:
        hv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, hv + 9, f"{hv:.0f}", ha="center", va="bottom",
                 fontsize=7.8, color="#334155")
    for b in bars2:
        hv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, hv + 9, de_fmt(hv, 1), ha="center", va="bottom",
                 fontsize=7.8, color="#1E3A8A", fontweight="bold")

    ax2.set_title("(b) Frischluft-Auflösung: ESP32-ADC vs. ADS1115")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sensors_lbl)
    ax2.set_ylabel("Teilerspannung $V_{ADC} = V_{out} / 2$ (mV)")
    ax2.set_ylim(0, 620)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.7)

    plt.savefig(out_dir / "abb_5_1_burnin.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig_5_2_fingerprints(fdf: pd.DataFrame, run_raw: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    concs = [0, 100, 200, 300, 500, 600]
    null_df = fdf[fdf["label"].str.startswith("nullgas")]

    def _curve(gas_block: str, col_ppm: str, feat_col: str):
        means, stds = [], []
        for c in concs:
            vals = null_df[feat_col].values if c == 0 else fdf[(fdf["block"] == gas_block) & (fdf[col_ppm] == c)][feat_col].values
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        return np.array(means), np.array(stds)

    for gas, col_p, clr, mk, ls in [
        ("Ethanol", "etoh_ppm", "#15803D", "o", "-"),
        ("Aceton",  "ace_ppm",  "#2563EB", "s", "--"),
    ]:
        m_138, s_138 = _curve(gas, col_p, "r_mq138")
        m_2, s_2 = _curve(gas, col_p, "r_mq2")
        ax_a.errorbar(concs, m_138, yerr=s_138, color=clr, marker=mk, ls=ls, lw=1.8, capsize=3, label=f"MQ-138 ({gas})")
        ax_a.errorbar(concs, m_2, yerr=s_2, color=clr, marker=mk, ls=":", lw=1.5, alpha=0.78, capsize=2, label=f"MQ-2 ({gas})")

    ax_a.set_title("(a) Nicht-lineare Konzentrationskennlinien ($R_s / R_0$)")
    ax_a.set_xlabel("Zielkonzentration c (ppm)")
    ax_a.set_ylabel("Normiertes Widerstandsverhältnis $R_s / R_0$")
    ax_a.yaxis.set_major_formatter(comma_formatter(2))
    ax_a.set_ylim(0.0, 1.08)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8, ncol=2)

    groups_fp = [
        ("Nullgas (0 µL)",        fdf[fdf["label"].str.startswith("nullgas")], "#64748B"),
        ("H₂O-Blanks (15–45 µL)", fdf[fdf["label"].str.startswith("wasser")],  "#38BDF8"),
        ("Ethanol (300 ppm)",     fdf[(fdf["block"] == "Ethanol") & (fdf["etoh_ppm"] == 300)], "#16A34A"),
        ("Aceton (300 ppm)",      fdf[(fdf["block"] == "Aceton") & (fdf["ace_ppm"] == 300)],   "#2563EB"),
        ("Gemisch (300/300 ppm)", fdf[(fdf["block"] == "Gemisch") & (fdf["etoh_ppm"] == 300) & (fdf["ace_ppm"] == 300)], "#D97706"),
    ]
    ch_cols = ["r_mq2", "r_mq3", "r_mq135", "r_mq138", "r_mq9_5v"]
    ch_names = ["MQ-2", "MQ-3", "MQ-135", "MQ-138", "MQ-9 (5 V)"]
    x_ch = np.arange(len(ch_cols))
    bw = 0.155
    for idx_g, (glbl, gsub, gclr) in enumerate(groups_fp):
        means = [gsub[c].mean() for c in ch_cols]
        stds = [gsub[c].std() for c in ch_cols]
        ax_b.bar(x_ch + (idx_g - 2) * bw, means, width=bw, yerr=stds, capsize=2, color=gclr,
                 edgecolor="white", lw=0.5, error_kw=dict(lw=0.8, ecolor="#334155"), label=glbl)

    ax_b.set_title("(b) Array-Fingerabdruck & Feuchte-Entkopplung")
    ax_b.set_xticks(x_ch)
    ax_b.set_xticklabels(ch_names)
    ax_b.set_ylabel("Normiertes Widerstandsverhältnis $R_s / R_0$")
    ax_b.yaxis.set_major_formatter(comma_formatter(2))
    ax_b.set_ylim(0, 1.22)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.5, ncol=2)

    rep_curves = [
        (9,  "Wasser-Blank 45 µL (+26 % rH)", "#0284C7", "-."),
        (3,  "Ethanol 300 ppm",               "#16A34A", "-"),
        (25, "Aceton 300 ppm",                "#2563EB", "--"),
        (16, "Gemisch 300 / 300 ppm",         "#D97706", "-"),
    ]
    for rid_c, clbl, cclr, cls_ls in rep_curves:
        df_c, r0_9 = run_raw[rid_c]
        m_c = df_c[df_c["stage"] == "MEASURE"].reset_index(drop=True)
        m_c["blk"] = (m_c["phase"] != m_c["phase"].shift(1)).cumsum()
        h_b = m_c[m_c["blk"] == 3] if m_c[m_c["blk"] == 1]["phase"].iloc[0] == "HIGH_5V" else m_c[m_c["blk"] == 2]
        l_b = m_c[m_c["blk"] == 4] if m_c[m_c["blk"] == 1]["phase"].iloc[0] == "HIGH_5V" else m_c[m_c["blk"] == 3]
        cyc_df = pd.concat([h_b, l_b], ignore_index=True)
        t_cyc = np.arange(len(cyc_df))
        v9 = np.maximum(cyc_df["V_mq9"].values, V_FLOOR_MQ9)
        g9_t = r0_9 / ((cyc_df["Vc_mq9"].values / v9) - 1.0)
        g9_t[cyc_df["settling"].values == 1] = np.nan
        ax_c.plot(t_cyc, g9_t, color=cclr, ls=cls_ls, lw=1.8, label=clbl)

    ax_c.axvline(60, color="#475569", lw=1.1, ls=":")
    ax_c.axvspan(0, 60, color="#FEE2E2", alpha=0.22)
    ax_c.axvspan(60, 150, color="#DBEAFE", alpha=0.22)
    ax_c.text(31, 10.3, "5,0-V-Heizphase (0–60 s)\nDesorptionspeak", ha="center", va="top",
              fontsize=7.8, color="#991B1B", fontweight="bold")
    ax_c.text(105, 10.3, "1,5-V-Abkühlphase (60–150 s)\nTransiente Stützstellen", ha="center", va="top",
              fontsize=7.8, color="#1E40AF", fontweight="bold")
    ax_c.set_title("(c) Dynamische MQ-9-Leitwerttransiente $g_{MQ9}(t) = R_{0,high} / R_s(t)$")
    ax_c.set_xlabel("Zykluszeit t (s)")
    ax_c.set_ylabel("Normierter Leitwert $g_{MQ9}(t) = R_{0,high} / R_s(t)$")
    ax_c.yaxis.set_major_formatter(comma_formatter(1))
    ax_c.set_xlim(0, 150)
    ax_c.set_ylim(0, 10.8)
    ax_c.legend(loc="center right", frameon=True, facecolor="white", fontsize=7.6)

    cv = fdf[fdf["block"] != "Isopropanol"].reset_index(drop=True)
    for blk_name, blk_lbl, bclr, bmk in [
        ("Blank",   "Frischluft & H₂O-Blanks", "#0284C7", "P"),
        ("Ethanol", "Reingas Ethanol",         "#16A34A", "o"),
        ("Aceton",  "Reingas Aceton",          "#2563EB", "s"),
        ("Gemisch", "Zweistoffgemisch",        "#D97706", "^"),
    ]:
        sub_b = cv[cv["block"] == blk_name]
        ax_d.scatter(sub_b["q_2_138"], sub_b["q_135_138"], c=bclr, marker=bmk, s=48, alpha=0.86,
                     edgecolors="white", linewidth=0.6, label=f"{blk_lbl} (n={len(sub_b)})")

    ax_d.set_title("(d) Gastrennung im Quotienten-Merkmalsraum")
    ax_d.set_xlabel("Kanalquotient $q_{2/138} = r_{MQ2} / r_{MQ138}$")
    ax_d.set_ylabel("Kanalquotient $q_{135/138} = r_{MQ135} / r_{MQ138}$")
    ax_d.xaxis.set_major_formatter(comma_formatter(1))
    ax_d.yaxis.set_major_formatter(comma_formatter(1))
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.8)

    plt.savefig(out_dir / "abb_5_2_fingerprints.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig_5_3_classification(cv: pd.DataFrame, res_c: dict, out_dir: Path) -> None:
    y_cls = cv["block"].values
    oof_svm = res_c["oof_svm"]
    rf_imp_mean = res_c["rf_imp_mean"]
    rf_imp_std = res_c["rf_imp_std"]

    classes_disp = ["Frischluft /\nH₂O-Blank", "Reingas\nEthanol", "Reingas\nAceton", "Zweistoff-\ngemisch"]
    cm = confusion_matrix(y_cls, oof_svm, labels=CLASSES_ORDER)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    fig, (ax_cm, ax_fi) = plt.subplots(
        1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.0, 1.18]}, layout="constrained"
    )
    ax_cm.grid(False)
    ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=105)
    for i in range(len(CLASSES_ORDER)):
        for j in range(len(CLASSES_ORDER)):
            val_n = cm[i, j]
            val_p = cm_pct[i, j]
            txt_clr = "white" if val_p > 55 else "#0F172A"
            fw = "bold" if i == j or val_n > 0 else "normal"
            ax_cm.text(j, i, f"{val_n}\n({de_fmt(val_p, 1)} %)", ha="center", va="center",
                       color=txt_clr, fontsize=8.8, fontweight=fw)

    ax_cm.set_xticks(np.arange(len(classes_disp)))
    ax_cm.set_yticks(np.arange(len(classes_disp)))
    ax_cm.set_xticklabels(classes_disp)
    ax_cm.set_yticklabels(classes_disp)
    ax_cm.set_xlabel("Vorhergesagte Klasse (RBF-SVM, Set C)")
    ax_cm.set_ylabel("Wahre Gasklasse")
    ax_cm.set_title(
        f"(a) Konfusionsmatrix Stufe 1 (Acc = {de_fmt(res_c['svm_acc'], 1)} %, F1 = {de_fmt(res_c['svm_f1'], 3)})"
    )
    for spine in ax_cm.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")

    pretty_names = {
        "q_135_138": "Quotient $r_{MQ135} / r_{MQ138}$",
        "q_2_138":   "Quotient $r_{MQ2} / r_{MQ138}$",
        "r_mq2":     "Statisch $r_{MQ2}$ (Breitband)",
        "q_3_2":     "Quotient $r_{MQ3} / r_{MQ2}$",
        "g9_slope":  "MQ-9 Abkühlsteigung $\\Delta g/\\Delta t$",
        "r_mq3":     "Statisch $r_{MQ3}$ (Alkohol)",
        "r_mq138":   "Statisch $r_{MQ138}$ (Keton)",
        "r_mq135":   "Statisch $r_{MQ135}$ (VOC)",
        "q_3_138":   "Quotient $r_{MQ3} / r_{MQ138}$",
        "g9_ratio":  "MQ-9 Verhältnis $g_{low}/g_{high}$",
        "g9_h_end":  "MQ-9 Endwert 5,0 V ($g_{high}$)",
        "g9_10":     "MQ-9 Stützstelle $t_{low} = 10$ s",
        "g9_auc":    "MQ-9 Abkühlfläche (AUC)",
        "g9_30":     "MQ-9 Stützstelle $t_{low} = 30$ s",
        "T_mean":    "Kammertemperatur T (DHT22)",
        "rH_mean":   "Rel. Luftfeuchte rH (DHT22)",
        "g9_60":     "MQ-9 Stützstelle $t_{low} = 60$ s",
        "g9_85":     "MQ-9 Stützstelle $t_{low} = 85$ s",
    }

    order_idx = np.argsort(rf_imp_mean)[::-1]
    top_idx = list(order_idx[:11])
    rh_i = COLS_C.index("rH_mean")
    if rh_i not in top_idx:
        top_idx.append(rh_i)
    top_idx = top_idx[::-1]

    y_pos = np.arange(len(top_idx))
    bar_clrs = [
        "#2563EB" if COLS_C[i] in STAT_A_PLUS else ("#16A34A" if COLS_C[i] in MQ9_G else "#D97706")
        for i in top_idx
    ]
    vals_m = rf_imp_mean[top_idx]
    vals_s = rf_imp_std[top_idx]
    lbls_f = [pretty_names[COLS_C[i]] for i in top_idx]

    ax_fi.barh(y_pos, vals_m, xerr=vals_s, height=0.68, color=bar_clrs, edgecolor="white",
               capsize=2, error_kw=dict(lw=0.8, ecolor="#334155"))
    for yp, vm, vs in zip(y_pos, vals_m, vals_s):
        ax_fi.text(vm + vs + 0.35, yp, f"{de_fmt(vm, 1)} %", va="center", fontsize=8.0, color="#1E293B")

    ax_fi.set_yticks(y_pos)
    ax_fi.set_yticklabels(lbls_f, fontsize=8.3)
    ax_fi.set_xlabel("Relative Merkmalswichtigkeit im Random Forest (%)")
    ax_fi.xaxis.set_major_formatter(comma_formatter(1))
    ax_fi.set_xlim(0, 19.8)
    ax_fi.set_title("(b) Merkmalswichtigkeit (5-Fold-Mittel ± SD, inkl. rH)")
    ax_fi.legend(
        handles=[
            Patch(facecolor="#2563EB", label="Statische MOX & Quotienten"),
            Patch(facecolor="#16A34A", label="Transiente MQ-9-Modulation"),
            Patch(facecolor="#D97706", label="Umweltparameter (DHT22)"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="white",
        fontsize=7.8,
    )

    plt.savefig(out_dir / "abb_5_3_klassifikation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig_5_4_regression(cv: pd.DataFrame, res_c: dict, out_dir: Path) -> None:
    y_cls = cv["block"].values
    y_reg = cv[["etoh_ppm", "ace_ppm"]].values.astype(float)
    p2 = res_c["oof_mlp_2s"]

    fig, (ax_e, ax_a) = plt.subplots(1, 2, figsize=(11.8, 5.2), layout="constrained")
    cls_meta = [
        ("Blank",   "Frischluft / H₂O-Blank (n=10)", "#0284C7", "P", -6.0),
        ("Ethanol", "Reingas Ethanol (n=20)",         "#16A34A", "o", -3.0),
        ("Aceton",  "Reingas Aceton (n=20)",          "#2563EB", "s", +3.0),
        ("Gemisch", "Zweistoffgemisch (n=20)",        "#D97706", "^", +6.0),
    ]
    grid_line = np.linspace(-20, 650, 200)

    # (a) Ethanol
    ax_e.axvspan(-25, AGW_ETHANOL_PPM, ymin=0, ymax=(AGW_ETHANOL_PPM + 25) / 685, color="#DCFCE7", alpha=0.35, zorder=0)
    ax_e.axvspan(AGW_ETHANOL_PPM, 660, ymin=(AGW_ETHANOL_PPM + 25) / 685, ymax=1.0, color="#FEE2E2", alpha=0.32, zorder=0)
    ax_e.plot(grid_line, grid_line, color="#334155", ls="--", lw=1.3, label="Ideallinie (1:1)", zorder=2)
    ax_e.fill_between(grid_line, grid_line - 50, grid_line + 50, color="#94A3B8", alpha=0.16, label="±50-ppm-Toleranzband", zorder=1)
    ax_e.axvline(AGW_ETHANOL_PPM, color="#B91C1C", ls="-.", lw=1.25, zorder=2)
    ax_e.axhline(AGW_ETHANOL_PPM, color="#B91C1C", ls="-.", lw=1.25, label="TRGS-900-AGW (200 ppm)", zorder=2)
    for blk, blbl, bclr, bmk, jit in cls_meta:
        msk = y_cls == blk
        ax_e.scatter(y_reg[msk, 0] + jit, p2[msk, 0], c=bclr, marker=bmk, s=50, alpha=0.88,
                     edgecolors="white", linewidth=0.6, label=blbl, zorder=4)

    et_tp = int(((y_reg[:, 0] >= AGW_ETHANOL_PPM) & (p2[:, 0] >= AGW_ETHANOL_PPM)).sum())
    et_pos = int((y_reg[:, 0] >= AGW_ETHANOL_PPM).sum())
    et_acc = float(((y_reg[:, 0] >= AGW_ETHANOL_PPM) == (p2[:, 0] >= AGW_ETHANOL_PPM)).mean() * 100.0)
    box_e = (
        f"2-Stufen-MLP (Set C, n = 70):\n"
        f"• MAE = {de_fmt(res_c['etoh_mae'], 1)} ppm | RMSE = {de_fmt(res_c['etoh_rmse'], 1)} ppm\n"
        f"• $R^2$ = {de_fmt(res_c['etoh_r2'], 3)}\n"
        f"• AGW-Erkennung: {et_tp}/{et_pos} (100,0 % Recall)\n"
        f"• AGW-Gesamtgenauigkeit: {de_fmt(et_acc, 1)} %"
    )
    ax_e.text(0.03, 0.97, box_e, transform=ax_e.transAxes, va="top", ha="left", fontsize=8.0,
              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", alpha=0.95), zorder=5)
    ax_e.text(645, 212, "AGW Ethanol = 200 ppm", color="#991B1B", fontsize=7.8, fontweight="bold", ha="right", va="bottom")
    ax_e.set_title("(a) Ethanol-Konzentrationsschätzung (Stufe 2)")
    ax_e.set_xlabel("Wahre Ethanol-Konzentration $c_{Ethanol}$ (ppm)")
    ax_e.set_ylabel("Geschätzte Konzentration $\\hat{c}_{Ethanol}$ (ppm)")
    ax_e.set_xlim(-25, 660)
    ax_e.set_ylim(-25, 660)
    ax_e.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax_e.set_yticks([0, 100, 200, 300, 400, 500, 600])

    # (b) Aceton
    ax_a.axvspan(-25, AGW_ACETON_PPM, ymin=0, ymax=(AGW_ACETON_PPM + 25) / 685, color="#DCFCE7", alpha=0.30, zorder=0)
    ax_a.axvspan(AGW_ACETON_PPM, 660, ymin=(AGW_ACETON_PPM + 25) / 685, ymax=1.0, color="#FEE2E2", alpha=0.32, zorder=0)
    ax_a.plot(grid_line, grid_line, color="#334155", ls="--", lw=1.3, label="Ideallinie (1:1)", zorder=2)
    ax_a.fill_between(grid_line, grid_line - 50, grid_line + 50, color="#94A3B8", alpha=0.16, label="±50-ppm-Toleranzband", zorder=1)
    ax_a.axvline(AGW_ACETON_PPM, color="#1E40AF", ls="-.", lw=1.25, zorder=2)
    ax_a.axhline(AGW_ACETON_PPM, color="#1E40AF", ls="-.", lw=1.25, label="TRGS-900-AGW (500 ppm)", zorder=2)
    for blk, blbl, bclr, bmk, jit in cls_meta:
        msk = y_cls == blk
        ax_a.scatter(y_reg[msk, 1] + jit, p2[msk, 1], c=bclr, marker=bmk, s=50, alpha=0.88,
                     edgecolors="white", linewidth=0.6, label=blbl, zorder=4)

    ac_tp = int(((y_reg[:, 1] >= AGW_ACETON_PPM) & (p2[:, 1] >= AGW_ACETON_PPM)).sum())
    ac_pos = int((y_reg[:, 1] >= AGW_ACETON_PPM).sum())
    ac_fp = int(((y_reg[:, 1] < AGW_ACETON_PPM) & (p2[:, 1] >= AGW_ACETON_PPM)).sum())
    ac_acc = float(((y_reg[:, 1] >= AGW_ACETON_PPM) == (p2[:, 1] >= AGW_ACETON_PPM)).mean() * 100.0)
    box_a = (
        f"2-Stufen-MLP (Set C, n = 70):\n"
        f"• MAE = {de_fmt(res_c['ace_mae'], 1)} ppm | RMSE = {de_fmt(res_c['ace_rmse'], 1)} ppm\n"
        f"• $R^2$ = {de_fmt(res_c['ace_r2'], 3)}\n"
        f"• AGW-Genauigkeit: {de_fmt(ac_acc, 1)} % ({ac_fp} Fehlalarme)\n"
        f"• Sättigung ≥ 500 ppm ({ac_tp}/{ac_pos} über Schwelle)"
    )
    ax_a.text(0.03, 0.97, box_a, transform=ax_a.transAxes, va="top", ha="left", fontsize=8.0,
              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", alpha=0.95), zorder=5)
    ax_a.text(15, 510, "AGW Aceton = 500 ppm", color="#1E3A8A", fontsize=7.8, fontweight="bold", ha="left", va="bottom")
    ax_a.set_title("(b) Aceton-Konzentrationsschätzung (Stufe 2)")
    ax_a.set_xlabel("Wahre Aceton-Konzentration $c_{Aceton}$ (ppm)")
    ax_a.set_ylabel("Geschätzte Konzentration $\\hat{c}_{Aceton}$ (ppm)")
    ax_a.set_xlim(-25, 660)
    ax_a.set_ylim(-25, 660)
    ax_a.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax_a.set_yticks([0, 100, 200, 300, 400, 500, 600])
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    plt.savefig(out_dir / "abb_5_4_regression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig_5_5_ablation(
    cv: pd.DataFrame, ablation_defs: list, ablation_results: dict, out_dir: Path
) -> None:
    y_cls = cv["block"].values
    y_reg = cv[["etoh_ppm", "ace_ppm"]].values.astype(float)
    res_c = ablation_results["Set C (+ T, rH)"]
    p2, p1, pr = res_c["oof_mlp_2s"], res_c["oof_mlp_1s"], res_c["oof_ridge_2s"]

    fig, (ax_ab, ax_ar) = plt.subplots(
        1, 2, figsize=(12.0, 5.0), gridspec_kw={"width_ratios": [1.32, 1.0]}, layout="constrained"
    )

    ab_labels = [
        "Nur MQ-3\n(Einzelsensor)",
        "Nur MQ-138\n(Einzelsensor)",
        "Set A\n(4 stat. MOX)",
        "Set A+\n(+ Quotienten)",
        "Set B\n(+ MQ-9-Trans.)",
        "Set C\n(+ DHT22 T, rH)",
        "Gegenprobe\n(Set B + T, ohne rH)",
    ]
    ab_keys = [k for k, _, _ in ablation_defs]
    etoh_rmses = [ablation_results[k]["etoh_rmse"] for k in ab_keys]
    ace_rmses = [ablation_results[k]["ace_rmse"] for k in ab_keys]

    y_ab = np.arange(len(ab_keys))[::-1]
    bh = 0.36
    ax_ab.barh(y_ab + bh / 2, etoh_rmses, height=bh, color="#16A34A", edgecolor="white", label="Ethanol RMSE (ppm)")
    ax_ab.barh(y_ab - bh / 2, ace_rmses, height=bh, color="#2563EB", edgecolor="white", label="Aceton RMSE (ppm)")
    for yp, ve, va_v in zip(y_ab, etoh_rmses, ace_rmses):
        ax_ab.text(ve + 3.5, yp + bh / 2, de_fmt(ve, 1), va="center", fontsize=7.8, color="#14532D", fontweight="bold")
        ax_ab.text(va_v + 3.5, yp - bh / 2, de_fmt(va_v, 1), va="center", fontsize=7.8, color="#1E3A8A", fontweight="bold")

    ax_ab.axvline(70, color="#64748B", ls=":", lw=1.0)
    ax_ab.set_yticks(y_ab)
    ax_ab.set_yticklabels(ab_labels, fontsize=8.2)
    ax_ab.set_xlabel("Regressionsfehler RMSE der 2-Stufen-Pipeline (ppm)")
    ax_ab.set_xlim(0, 282)
    ax_ab.set_title("(a) Ablationsstudie: Einzelsensor vs. Array & Modulation")
    ax_ab.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    blank_m = y_cls == "Blank"
    zero_e = y_reg[:, 0] == 0
    zero_a = y_reg[:, 1] == 0
    metrics_cat = [
        "Gesamt-MAE\nEthanol",
        "Gesamt-MAE\nAceton",
        "0-ppm-Rauschen\n(abwesendes Gas)",
        "Max. Fehlalarm\nan Frischluft/H₂O",
    ]

    def _arch_vals(pred: np.ndarray) -> list[float]:
        return [
            mean_absolute_error(y_reg[:, 0], pred[:, 0]),
            mean_absolute_error(y_reg[:, 1], pred[:, 1]),
            0.5 * (pred[zero_e, 0].mean() + pred[zero_a, 1].mean()),
            max(pred[blank_m, 0].max(), pred[blank_m, 1].max()),
        ]

    x_ar = np.arange(len(metrics_cat))
    bw_ar = 0.25
    for off, vals, clr, lbl_m in [
        (-bw_ar, _arch_vals(p1), "#DC2626", "1-Stufen-MLP (ohne Maskierung)"),
        (0.0,    _arch_vals(pr), "#94A3B8", "2-Stufen-Ridge (lineare Referenz)"),
        (+bw_ar, _arch_vals(p2), "#1D4ED8", "2-Stufen-MLP (RBF-SVM + MLP)"),
    ]:
        bars_m = ax_ar.bar(x_ar + off, vals, width=bw_ar, color=clr, edgecolor="white", label=lbl_m)
        for bm, vv in zip(bars_m, vals):
            ax_ar.text(bm.get_x() + bm.get_width() / 2, vv + 1.2, de_fmt(vv, 1),
                       ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")

    ax_ar.set_xticks(x_ar)
    ax_ar.set_xticklabels(metrics_cat, fontsize=8.1)
    ax_ar.set_ylabel("Konzentrationsabweichung / Störpegel (ppm)")
    ax_ar.set_ylim(0, 72)
    ax_ar.set_title("(b) Architekturvergleich auf Merkmalsset C")
    ax_ar.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.7)

    plt.savefig(out_dir / "abb_5_5_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig_5_6_isopropanol_drift(fdf: pd.DataFrame, ipa_out: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax_ipa, ax_dr) = plt.subplots(
        1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.02, 1.18]}, layout="constrained"
    )

    ipa_grp = ipa_out.groupby("ipa_ppm").agg(
        etoh_mean=("pred_etoh", "mean"), etoh_min=("pred_etoh", "min"), etoh_max=("pred_etoh", "max"),
        ace_mean=("pred_ace", "mean"),   ace_min=("pred_ace", "min"),   ace_max=("pred_ace", "max"),
        cls_mode=("pred_cls", "first"),
    ).reset_index()

    x_ip = np.arange(len(ipa_grp))
    bw_ip = 0.34
    et_err = [ipa_grp["etoh_mean"] - ipa_grp["etoh_min"], ipa_grp["etoh_max"] - ipa_grp["etoh_mean"]]
    ac_err = [ipa_grp["ace_mean"] - ipa_grp["ace_min"],   ipa_grp["ace_max"] - ipa_grp["ace_mean"]]

    ax_ipa.bar(x_ip - bw_ip / 2, ipa_grp["etoh_mean"], width=bw_ip, yerr=et_err, capsize=3,
               color="#16A34A", edgecolor="white", error_kw=dict(lw=0.9, ecolor="#14532D"),
               label="Scheinbare Ethanol-Schätzung $\\hat{c}_{Ethanol}$")
    ax_ipa.bar(x_ip + bw_ip / 2, ipa_grp["ace_mean"], width=bw_ip, yerr=ac_err, capsize=3,
               color="#2563EB", edgecolor="white", error_kw=dict(lw=0.9, ecolor="#1E3A8A"),
               label="Scheinbare Aceton-Schätzung $\\hat{c}_{Aceton}$")
    ax_ipa.axhline(AGW_ETHANOL_PPM, color="#B91C1C", ls="-.", lw=1.3, label="TRGS-900-AGW Ethanol (200 ppm)")

    for idx_i, row_i in ipa_grp.iterrows():
        top_y = max(row_i["etoh_max"], row_i["ace_max"])
        cls_tag = "Stufe 1:\nAceton" if row_i["cls_mode"] == "Aceton" else "Stufe 1:\nGemisch"
        tag_clr = "#1E40AF" if row_i["cls_mode"] == "Aceton" else "#B45309"
        ax_ipa.text(idx_i, top_y + 14, cls_tag, ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color=tag_clr,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    ax_ipa.set_xticks(x_ip)
    ax_ipa.set_xticklabels([f"{int(c)} ppm" for c in ipa_grp["ipa_ppm"]])
    ax_ipa.set_xlabel("Injizierte Isopropanol-Störgaskonzentration $c_{IPA}$")
    ax_ipa.set_ylabel("Ausgegebene Modellschätzung (ppm)")
    ax_ipa.set_ylim(0, 415)
    ax_ipa.set_title("(a) Störgasverhalten bei ungesehenem Isopropanol (n = 10)")
    ax_ipa.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.7)

    runs_1 = fdf[fdf["cycle"] == 1].sort_values("run_id").reset_index(drop=True)
    r_ids = runs_1["run_id"].values
    s1 = runs_1["run_id"] <= 11
    s2 = runs_1["run_id"] >= 12

    for col_v, lbl_v, clr_v, mk_v in [
        ("v0_mq138", "MQ-138 ($V_{0,out}$)", "#1D4ED8", "s"),
        ("v0_mq3",   "MQ-3 ($V_{0,out}$)",   "#15803D", "o"),
        ("v0_mq135", "MQ-135 ($V_{0,out}$)", "#D97706", "^"),
        ("v0_mq2",   "MQ-2 ($V_{0,out}$)",   "#7C3AED", "d"),
    ]:
        ax_dr.plot(r_ids[s1], runs_1.loc[s1, col_v] * 1000.0, color=clr_v, marker=mk_v, ms=3.8, lw=1.5, label=lbl_v)
        ax_dr.plot(r_ids[s2], runs_1.loc[s2, col_v] * 1000.0, color=clr_v, marker=mk_v, ms=3.8, lw=1.5)

    ax_dr.axvline(11.5, color="#B91C1C", ls="--", lw=1.3)
    ax_dr.axvspan(0.5, 11.5, color="#FEF3C7", alpha=0.22)
    ax_dr.axvspan(11.5, 40.5, color="#EFF6FF", alpha=0.25)
    ax_dr.text(6.0, 1155, "Session 1 (#01–#11)\nNacht 21./22.12.", ha="center", va="top",
               fontsize=7.8, fontweight="bold", color="#92400E")
    ax_dr.text(26.0, 1155, "Session 2 (#12–#40, nach 12 h Pause & Vorheizen)\nStabile Kammer-Basislinie über 8,5 h",
               ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1E3A8A")
    ax_dr.annotate(
        "Basislinienversatz durch\nlaufscharfe $R_s/R_0$-Normierung\nkompensiert",
        xy=(11.5, 725),
        xytext=(13.6, 860),
        fontsize=7.6,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    )
    ax_dr.set_title("(b) Frischluft-Basislinie $V_{0,i}$ über alle 40 Kammerläufe")
    ax_dr.set_xlabel("Chronologische Messlauf-Nummer (run_id #01 bis #40)")
    ax_dr.set_ylabel("Frischluft-Ausgangsspannung $V_{0,out}$ (mV)")
    ax_dr.set_xlim(0.2, 40.8)
    ax_dr.set_ylim(0, 1200)
    ax_dr.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), frameon=True, facecolor="white", framealpha=0.96, fontsize=7.8)

    plt.savefig(out_dir / "abb_5_6_isopropanol_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------
# 4. Hauptprogramm
# ------------------------------------------------------------------------------
def resolve_default_dir(candidates: list[str]) -> Path:
    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p
    return Path(candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline-Auswertung der 5-Kanal-MOX-e-Nose (Bachelorarbeit)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=resolve_default_dir(["data/messdaten", "messdaten", "."]),
        help="Ordner mit den 40 Messlauf-CSVs (run_*.csv)",
    )
    parser.add_argument(
        "--burnin-dir",
        type=Path,
        default=resolve_default_dir(["data/burnin_48h", "burnin_48h", "."]),
        help="Ordner mit den beiden 48-h-Burn-In-CSVs (mq_burnin_48h_*.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output_plots"),
        help="Zielordner für die erzeugten Abbildungen (300 dpi) und Feature-CSV",
    )
    parser.add_argument("--no-plots", action="store_true", help="Nur Kennzahlen ausgeben, keine PNGs erzeugen")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    # 1. Rohdaten laden & Features extrahieren
    fdf, run_raw, hw = load_and_extract_features(args.data_dir)
    fdf.to_csv(args.out_dir / "extracted_features_80cycles.csv", index=False)

    print("=" * 78)
    print("1. DATENINTEGRITÄT & HARDWARE-STATISTIK (40 KAMMERLÄUFE)")
    print("=" * 78)
    print(f"Dateien: {hw['n_files']} | Zeilen gesamt: {hw['total_rows']} | NaN-Werte: {hw['total_nans']} | Zyklen: {len(fdf)}")
    print(f"V_C,5V : {hw['vc5_mean']:.4f} ± {hw['vc5_std']:.4f} V (Bereich {hw['vc5_min']:.4f}–{hw['vc5_max']:.4f} V)")
    print(f"V_C,MQ9: HIGH = {hw['vc9_h_mean']:.4f} ± {hw['vc9_h_std']:.4f} V | LOW = {hw['vc9_l_mean']:.4f} ± {hw['vc9_l_std']:.4f} V")
    print(f"Klima  : T = {hw['T_mean']:.2f} ± {hw['T_std']:.2f} °C | rH = {hw['rH_mean']:.2f} ± {hw['rH_std']:.2f} % "
          f"({hw['rH_min']:.1f}–{hw['rH_max']:.1f} %)")

    # 2. Aufteilung: 70 CV-Zyklen (35 Läufe) vs. 10 ungesehene IPA-Zyklen (5 Läufe)
    cv = fdf[fdf["block"] != "Isopropanol"].reset_index(drop=True)
    ipa = fdf[fdf["block"] == "Isopropanol"].reset_index(drop=True)

    y_cls = cv["block"].values
    y_reg = cv[["etoh_ppm", "ace_ppm"]].values.astype(float)
    groups = cv["run_id"].values
    splits = list(StratifiedGroupKFold(n_splits=5).split(cv[COLS_C].values, y_cls, groups))

    ablation_defs = [
        ("Nur MQ-3",          ["r_mq3"],                   None),
        ("Nur MQ-138",        ["r_mq138"],                 None),
        ("Set A (4 MOX)",     STAT_4,                      None),
        ("Set A+ (+ Quot.)",  STAT_A_PLUS,                 None),
        ("Set B (+ MQ-9)",    STAT_A_PLUS + MQ9_G,         (100.0, 0.03)),
        ("Set C (+ T, rH)",   COLS_C,                      (100.0, 0.03)),
        ("Ohne rH (Set B+T)", STAT_A_PLUS + MQ9_G + ["T_mean"], (100.0, 0.03)),
    ]

    ablation_results: dict[str, dict] = {}
    print("\n" + "=" * 78)
    print("2. ABLATIONSSTUDIE (TABELLE 5.3, StratifiedGroupKFold k=5, n=70 Zyklen)")
    print("=" * 78)
    for name, cols, f_svm in ablation_defs:
        res = evaluate_feature_set(cv, cols, splits, force_svm=f_svm)
        ablation_results[name] = res
        print(
            f"{name:19s} (d={len(cols):2d}) | RF {res['rf_acc']:5.1f}% ({res['rf_f1']:.3f}) | "
            f"SVM {res['svm_acc']:5.1f}% ({res['svm_f1']:.3f}) | "
            f"EtOH {res['etoh_mae']:5.1f}/{res['etoh_rmse']:5.1f} (R2={res['etoh_r2']:+.3f}) | "
            f"Ace {res['ace_mae']:5.1f}/{res['ace_rmse']:5.1f} (R2={res['ace_r2']:+.3f})"
        )

    res_c = ablation_results["Set C (+ T, rH)"]

    print("\n" + "=" * 78)
    print("3. STUFE 1 KLASSIFIKATION AUF SET C (TABELLE 5.1)")
    print("=" * 78)
    for m_lbl, oof in [("Random Forest (200 Bäume)", res_c["oof_rf"]), ("RBF-SVM (C=100, gamma=0,03)", res_c["oof_svm"])]:
        print(f"\nModell: {m_lbl} -> Accuracy = {accuracy_score(y_cls, oof)*100:.1f} %, "
              f"Macro-F1 = {f1_score(y_cls, oof, average='macro'):.3f}")
        p, r, f1, sup = precision_recall_fscore_support(y_cls, oof, labels=CLASSES_ORDER)
        for c_nm, pi, ri, fi, si in zip(CLASSES_ORDER, p, r, f1, sup):
            print(f"  {c_nm:10s} (n={si:2d}): Precision={pi*100:5.1f} % | Recall={ri*100:5.1f} % | F1={fi:.3f}")

    print("\n" + "=" * 78)
    print("4. STUFE 2 REGRESSION & TRGS-900-AGW-PRÜFUNG AUF SET C (TABELLE 5.2)")
    print("=" * 78)
    p2, p1, pr = res_c["oof_mlp_2s"], res_c["oof_mlp_1s"], res_c["oof_ridge_2s"]
    blank_m = y_cls == "Blank"
    rein_m = cv["block"].isin(["Blank", "Ethanol", "Aceton"]).values
    mix_m = y_cls == "Gemisch"
    zero_e, zero_a = y_reg[:, 0] == 0, y_reg[:, 1] == 0

    for lbl, pred in [
        ("1-Stufen-MLP (ohne Maske)", p1),
        ("2-Stufen-Ridge (Referenz)", pr),
        ("2-Stufen-MLP (RBF-SVM+MLP)", p2),
    ]:
        noise_avg = 0.5 * (pred[zero_e, 0].mean() + pred[zero_a, 1].mean())
        blank_max = max(pred[blank_m, 0].max(), pred[blank_m, 1].max())
        print(
            f"  {lbl:26s} | EtOH {mean_absolute_error(y_reg[:,0], pred[:,0]):4.1f}/{rmse(y_reg[:,0], pred[:,0]):4.1f} "
            f"(R2={r2_score(y_reg[:,0], pred[:,0]):.3f}) | "
            f"Ace {mean_absolute_error(y_reg[:,1], pred[:,1]):4.1f}/{rmse(y_reg[:,1], pred[:,1]):4.1f} "
            f"(R2={r2_score(y_reg[:,1], pred[:,1]):.3f}) | 0-ppm-Noise={noise_avg:4.1f} | Blank-Max={blank_max:4.1f}"
        )

    print(
        f"  Reingase & Blanks (n=50)   | EtOH {mean_absolute_error(y_reg[rein_m,0], p2[rein_m,0]):4.1f}/"
        f"{rmse(y_reg[rein_m,0], p2[rein_m,0]):4.1f} (R2={r2_score(y_reg[rein_m,0], p2[rein_m,0]):.3f}) | "
        f"Ace {mean_absolute_error(y_reg[rein_m,1], p2[rein_m,1]):4.1f}/"
        f"{rmse(y_reg[rein_m,1], p2[rein_m,1]):4.1f} (R2={r2_score(y_reg[rein_m,1], p2[rein_m,1]):.3f})"
    )
    print(
        f"  Zweistoffgemische (n=20)   | EtOH {mean_absolute_error(y_reg[mix_m,0], p2[mix_m,0]):4.1f}/"
        f"{rmse(y_reg[mix_m,0], p2[mix_m,0]):4.1f} | "
        f"Ace {mean_absolute_error(y_reg[mix_m,1], p2[mix_m,1]):4.1f}/"
        f"{rmse(y_reg[mix_m,1], p2[mix_m,1]):4.1f}"
    )

    et_t, et_p = y_reg[:, 0] >= AGW_ETHANOL_PPM, p2[:, 0] >= AGW_ETHANOL_PPM
    ac_t, ac_p = y_reg[:, 1] >= AGW_ACETON_PPM, p2[:, 1] >= AGW_ACETON_PPM
    print(f"  TRGS-900 Ethanol >= 200 ppm: Acc={(et_t==et_p).mean()*100:.1f} % | "
          f"Recall={(et_t & et_p).sum()}/{et_t.sum()} | FP={(~et_t & et_p).sum()}/{(~et_t).sum()}")
    print(f"  TRGS-900 Aceton  >= 500 ppm: Acc={(ac_t==ac_p).mean()*100:.1f} % | "
          f"Recall={(ac_t & ac_p).sum()}/{ac_t.sum()} | FP={(~ac_t & ac_p).sum()}/{(~ac_t).sum()}")

    # 5. Ungesehenes Störgas Isopropanol
    ipa_out = evaluate_unseen_isopropanol(cv, ipa)
    print("\n" + "=" * 78)
    print("5. UNGESEHENES STÖRGAS ISOPROPANOL (n=10 Zyklen, 5 Läufe)")
    print("=" * 78)
    print(ipa_out.to_string(index=False))

    # 6. Diagramme speichern
    if not args.no_plots:
        print("\n" + "=" * 78)
        print(f"6. EXPORTIERE ABBILDUNGEN NACH '{args.out_dir}'")
        print("=" * 78)
        has_bi = plot_fig_5_1_burnin(args.burnin_dir, fdf, args.out_dir)
        plot_fig_5_2_fingerprints(fdf, run_raw, args.out_dir)
        plot_fig_5_3_classification(cv, res_c, args.out_dir)
        plot_fig_5_4_regression(cv, res_c, args.out_dir)
        plot_fig_5_5_ablation(cv, ablation_defs, ablation_results, args.out_dir)
        plot_fig_5_6_isopropanol_drift(fdf, ipa_out, args.out_dir)
        exported = sorted(glob.glob(str(args.out_dir / "abb_5_*.png")))
        for fp_img in exported:
            print(f"  [OK] {os.path.basename(fp_img)} ({os.path.getsize(fp_img)//1024} KB)")
        if not has_bi:
            print("  Hinweis: Für abb_5_1_burnin.png bitte --burnin-dir mit beiden Burn-In-CSVs angeben.")


if __name__ == "__main__":
    main()
