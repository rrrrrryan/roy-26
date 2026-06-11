#!/usr/bin/env python3
"""Build the interactive single-file EDA website for data/Churn_Modelling.csv.

Reads the raw CSV, computes every static analytic (column profiles, association
tests, correlations, churn-rate breakdowns with Wilson CIs, mutual information,
curated interaction matrices), then injects one compact JSON payload into
scripts/eda_template.html and writes the self-contained site to
outputs/eda/churn_eda.html.

Usage:
    python3 scripts/build_eda_site.py            # build the site
    python3 scripts/build_eda_site.py --check    # compute + validate payload only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.feature_selection import mutual_info_classif

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "Churn_Modelling.csv"
TEMPLATE_PATH = Path(__file__).resolve().parent / "eda_template.html"
OUTPUT_PATH = REPO_ROOT / "outputs" / "eda" / "churn_eda.html"
PERM_IMP_PATH = (
    REPO_ROOT / "outputs" / "reproduction" / "computed"
    / "permutation_importance_representative_fold.csv"
)
PAYLOAD_TOKEN = "__EDA_PAYLOAD_JSON__"

ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
NUMERIC_FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
BINARY_FEATURES = ["HasCrCard", "IsActiveMember"]
CONTINUOUS_FEATURES = ["CreditScore", "Age", "Balance", "EstimatedSalary"]  # Mann-Whitney group
TARGET = "Exited"

GEOGRAPHY_LEVELS = ["France", "Germany", "Spain"]
GENDER_LEVELS = ["Female", "Male"]
AGE_EDGES = [17, 30, 40, 50, 60, 75, 95]  # right-closed bands, matches pd.cut
AGE_LABELS = ["18-30", "31-40", "41-50", "51-60", "61-75", "76-92"]
BALANCE_LABELS = ["Zero", "0-50k", "50k-100k", "100k-150k", ">150k"]
RANDOM_STATE = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    assert df.shape == (10000, 14), f"unexpected shape {df.shape}"
    assert int(df.isna().sum().sum()) == 0, "dataset has missing values"
    assert int(df.duplicated().sum()) == 0, "dataset has duplicate rows"
    assert int(df[TARGET].sum()) == 2037, "unexpected churn count"
    return df


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval; mirrored exactly in the template's JS."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    return float(math.sqrt(chi2 / (n * (min(r, c) - 1))))


def rank_biserial(u_churn: float, n_churn: int, n_stay: int) -> float:
    """Rank-biserial r from the churned-group U; positive => churned values larger."""
    return float(2.0 * u_churn / (n_churn * n_stay) - 1.0)


def fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-300:
        return "<1e-300"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3g}"


def age_band_codes(age: np.ndarray) -> np.ndarray:
    return (np.searchsorted(np.asarray(AGE_EDGES[1:-1]), age, side="left")).astype(int)


def balance_band_codes(balance: np.ndarray) -> np.ndarray:
    codes = np.empty(len(balance), dtype=int)
    codes[balance == 0] = 0
    pos = balance > 0
    codes[pos] = 1 + np.searchsorted(np.array([50_000.0, 100_000.0, 150_000.0]),
                                     balance[pos], side="left")
    return codes


def group_breakdown(target: np.ndarray, codes: np.ndarray, labels: list[str],
                    extra: dict | None = None) -> dict:
    n_groups = len(labels)
    n, k, rate, lo, hi = [], [], [], [], []
    for g in range(n_groups):
        m = codes == g
        ng = int(m.sum())
        kg = int(target[m].sum())
        n.append(ng)
        k.append(kg)
        rate.append(round(kg / ng, 4) if ng else None)
        ci = wilson_ci(kg, ng)
        lo.append(round(ci[0], 4) if ng else None)
        hi.append(round(ci[1], 4) if ng else None)
    out = {"labels": labels, "n": n, "k": k, "rate": rate, "lo": lo, "hi": hi}
    if extra:
        out.update(extra)
    return out


def hist_counts(values: np.ndarray, edges: list[float], zero_bin: bool = False) -> list[int]:
    """Right-closed histogram counts matching the JS kernel (edges[i] < v <= edges[i+1])."""
    counts = [0] * (len(edges) - 1 + (1 if zero_bin else 0))
    arr = np.asarray(edges, dtype=float)
    for v in values:
        if zero_bin and v == 0:
            counts[0] += 1
            continue
        j = int(np.searchsorted(arr, v, side="left")) - 1
        j = min(max(j, 0), len(edges) - 2)
        counts[j + (1 if zero_bin else 0)] += 1
    return counts


def bins_block() -> dict:
    return {
        "CreditScore": {"edges": list(range(350, 851, 25))},
        "Age": {"edges": list(range(15, 96, 5))},
        "Balance": {"zero_bin": True, "edges": [float(e) for e in range(0, 275_001, 25_000)]},
        "EstimatedSalary": {"edges": [float(e) for e in range(0, 200_001, 20_000)]},
        "Tenure": {"discrete": list(range(0, 11))},
        "NumOfProducts": {"discrete": [1, 2, 3, 4]},
    }


def column_profiles(df: pd.DataFrame, bins: dict) -> list[dict]:
    rows: list[dict] = []
    descriptions = {
        "RowNumber": "Sequential row index (1-10,000)",
        "CustomerId": "Unique customer identifier",
        "Surname": "Customer surname",
        "CreditScore": "Credit score at observation time",
        "Geography": "Country of the account",
        "Gender": "Customer gender",
        "Age": "Customer age in years",
        "Tenure": "Years as a customer of the bank",
        "Balance": "Account balance",
        "NumOfProducts": "Number of bank products held",
        "HasCrCard": "Holds a credit card (1 = yes)",
        "IsActiveMember": "Active member flag (1 = yes)",
        "EstimatedSalary": "Estimated annual salary",
        "Exited": "Target: 1 = customer churned",
    }
    notes = {
        "Balance": "36.2% of values are exactly zero, and the zero cluster is "
                   "geography-dependent (no German account has a zero balance).",
        "EstimatedSalary": "Near-uniform distribution; essentially uncorrelated with churn.",
        "NumOfProducts": "Discrete 1-4; 3-4 products is rare (3.3%) and extremely churn-prone.",
        "Exited": "20.37% positive class - moderately imbalanced.",
    }
    for col in df.columns:
        s = df[col]
        role = ("identifier" if col in ID_COLUMNS
                else "target" if col == TARGET else "feature")
        entry: dict = {
            "name": col,
            "role": role,
            "unique": int(s.nunique()),
            "desc": descriptions[col],
            "note": notes.get(col),
        }
        if col in ID_COLUMNS:
            entry["dtype"] = "string" if col == "Surname" else "int"
            entry["reason"] = "Identifier - excluded from analysis"
            if col != "Surname":
                entry["min"] = int(s.min())
                entry["max"] = int(s.max())
            rows.append(entry)
            continue
        if col in CATEGORICAL_FEATURES:
            entry["dtype"] = "categorical"
            vc = s.value_counts()
            order = GEOGRAPHY_LEVELS if col == "Geography" else GENDER_LEVELS
            entry["levels"] = [{"v": lv, "n": int(vc[lv])} for lv in order]
            rows.append(entry)
            continue
        # numeric / binary / target
        entry["dtype"] = "int" if pd.api.types.is_integer_dtype(s) else "float"
        entry["min"] = round(float(s.min()), 2)
        entry["max"] = round(float(s.max()), 2)
        entry["mean"] = round(float(s.mean()), 2)
        entry["std"] = round(float(s.std()), 2)
        entry["p25"] = round(float(s.quantile(0.25)), 2)
        entry["median"] = round(float(s.median()), 2)
        entry["p75"] = round(float(s.quantile(0.75)), 2)
        if col == "Balance":
            entry["zeros"] = int((s == 0).sum())
        if col in BINARY_FEATURES or col == TARGET:
            vc = s.value_counts()
            entry["levels"] = [{"v": str(v), "n": int(vc.get(v, 0))} for v in (0, 1)]
        elif col in bins and "edges" in bins[col]:
            spec = bins[col]
            entry["spark"] = {
                "edges": spec["edges"],
                "zero_bin": bool(spec.get("zero_bin", False)),
                "counts": hist_counts(s.to_numpy(), spec["edges"], spec.get("zero_bin", False)),
            }
        elif col in bins:  # discrete numerics: Tenure, NumOfProducts
            vc = s.value_counts()
            entry["levels"] = [{"v": str(v), "n": int(vc.get(v, 0))} for v in bins[col]["discrete"]]
        rows.append(entry)
    return rows


def association_stats(df: pd.DataFrame) -> list[dict]:
    y = df[TARGET].to_numpy()
    out: list[dict] = []

    chi2_specs = [
        ("Geography", "categorical (3 levels)"),
        ("Gender", "categorical (2 levels)"),
        ("NumOfProducts", "discrete (4 levels)"),
        ("Tenure", "discrete (11 levels)"),
        ("HasCrCard", "binary"),
        ("IsActiveMember", "binary"),
    ]
    for col, kind in chi2_specs:
        table = pd.crosstab(df[col], df[TARGET]).to_numpy()
        corrected = table.shape == (2, 2)  # scipy applies Yates only for 2x2
        chi2, p, dof, _ = sps.chi2_contingency(table)
        out.append({
            "feature": col, "type": kind, "test": "chi-square" + (" (Yates)" if corrected else ""),
            "stat": round(float(chi2), 1), "dof": int(dof),
            "p": float(max(p, 1e-320)), "p_str": fmt_p(float(p)),
            "effect_name": "Cramer's V",
            "effect": round(cramers_v(float(chi2), len(df), *table.shape), 3),
        })

    for col in CONTINUOUS_FEATURES:
        churn_vals = df.loc[df[TARGET] == 1, col].to_numpy()
        stay_vals = df.loc[df[TARGET] == 0, col].to_numpy()
        res = sps.mannwhitneyu(churn_vals, stay_vals, alternative="two-sided")
        out.append({
            "feature": col, "type": "numeric", "test": "Mann-Whitney U",
            "stat": round(float(res.statistic), 0), "dof": None,
            "p": float(max(res.pvalue, 1e-320)), "p_str": fmt_p(float(res.pvalue)),
            "effect_name": "rank-biserial r",
            "effect": round(rank_biserial(float(res.statistic), len(churn_vals), len(stay_vals)), 3),
            "mean_stay": round(float(stay_vals.mean()), 2),
            "mean_churn": round(float(churn_vals.mean()), 2),
            "median_stay": round(float(np.median(stay_vals)), 2),
            "median_churn": round(float(np.median(churn_vals)), 2),
        })

    # Mutual information over the 10 model features (nats), reproducible.
    feats = ["Geography", "Gender"] + NUMERIC_FEATURES + BINARY_FEATURES
    X = np.column_stack([
        df["Geography"].map({lv: i for i, lv in enumerate(GEOGRAPHY_LEVELS)}).to_numpy(),
        df["Gender"].map({lv: i for i, lv in enumerate(GENDER_LEVELS)}).to_numpy(),
    ] + [df[c].to_numpy(dtype=float) for c in NUMERIC_FEATURES + BINARY_FEATURES])
    discrete = [c not in CONTINUOUS_FEATURES for c in feats]
    mi = mutual_info_classif(X, y, discrete_features=np.array(discrete),
                             random_state=RANDOM_STATE)
    mi_map = {c: round(float(v), 4) for c, v in zip(feats, mi)}
    for row in out:
        row["mi"] = mi_map[row["feature"]]
    out.sort(key=lambda r: abs(r["effect"]), reverse=True)
    return out


def correlation_block(df: pd.DataFrame) -> dict:
    num_vars = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                "HasCrCard", "IsActiveMember", "EstimatedSalary", TARGET]
    sub = df[num_vars]
    pearson = sub.corr(method="pearson").round(3)
    spearman = sub.corr(method="spearman").round(3)

    aug = df.assign(
        GenderMale=(df["Gender"] == "Male").astype(int),
        GeoGermany=(df["Geography"] == "Germany").astype(int),
        GeoFrance=(df["Geography"] == "France").astype(int),
        GeoSpain=(df["Geography"] == "Spain").astype(int),
    )
    wt_vars = [v for v in num_vars if v != TARGET] + ["GenderMale", "GeoGermany",
                                                      "GeoFrance", "GeoSpain"]
    wt_p = {v: round(float(aug[v].corr(aug[TARGET])), 3) for v in wt_vars}
    wt_s = {v: round(float(aug[v].corr(aug[TARGET], method="spearman")), 3) for v in wt_vars}
    order = sorted(wt_vars, key=lambda v: abs(wt_p[v]), reverse=True)
    return {
        "vars": num_vars,
        "pearson": pearson.to_numpy().tolist(),
        "spearman": spearman.to_numpy().tolist(),
        "with_target": {
            "labels": order,
            "pearson": [wt_p[v] for v in order],
            "spearman": [wt_s[v] for v in order],
        },
    }


def drivers_block(df: pd.DataFrame) -> dict:
    y = df[TARGET].to_numpy()
    geo = df["Geography"].map({lv: i for i, lv in enumerate(GEOGRAPHY_LEVELS)}).to_numpy()
    gen = df["Gender"].map({lv: i for i, lv in enumerate(GENDER_LEVELS)}).to_numpy()
    return {
        "Geography": group_breakdown(y, geo, GEOGRAPHY_LEVELS),
        "Gender": group_breakdown(y, gen, GENDER_LEVELS),
        "NumOfProducts": group_breakdown(y, df["NumOfProducts"].to_numpy() - 1,
                                         ["1", "2", "3", "4"]),
        "IsActiveMember": group_breakdown(y, df["IsActiveMember"].to_numpy(),
                                          ["Inactive", "Active"]),
        "HasCrCard": group_breakdown(y, df["HasCrCard"].to_numpy(), ["No card", "Has card"]),
        "Tenure": group_breakdown(y, df["Tenure"].to_numpy(), [str(t) for t in range(11)]),
        "AgeBand": group_breakdown(y, age_band_codes(df["Age"].to_numpy()), AGE_LABELS,
                                   extra={"edges": AGE_EDGES}),
        "BalanceBand": group_breakdown(y, balance_band_codes(df["Balance"].to_numpy()),
                                       BALANCE_LABELS,
                                       extra={"edges": [0, 50_000, 100_000, 150_000]}),
    }


def cross_matrix(df: pd.DataFrame, row_codes: np.ndarray, col_codes: np.ndarray,
                 row_labels: list[str], col_labels: list[str],
                 row_var: str, col_var: str) -> dict:
    y = df[TARGET].to_numpy()
    n = [[0] * len(col_labels) for _ in row_labels]
    k = [[0] * len(col_labels) for _ in row_labels]
    for r in range(len(row_labels)):
        rm = row_codes == r
        for c in range(len(col_labels)):
            m = rm & (col_codes == c)
            n[r][c] = int(m.sum())
            k[r][c] = int(y[m].sum())
    return {"rowVar": row_var, "colVar": col_var, "rows": row_labels,
            "cols": col_labels, "n": n, "k": k}


def interactions_block(df: pd.DataFrame) -> dict:
    geo = df["Geography"].map({lv: i for i, lv in enumerate(GEOGRAPHY_LEVELS)}).to_numpy()
    gen = df["Gender"].map({lv: i for i, lv in enumerate(GENDER_LEVELS)}).to_numpy()
    return {
        "age_active": cross_matrix(df, age_band_codes(df["Age"].to_numpy()),
                                   df["IsActiveMember"].to_numpy(),
                                   AGE_LABELS, ["Inactive", "Active"],
                                   "Age band", "Activity"),
        "geo_gender": cross_matrix(df, geo, gen, GEOGRAPHY_LEVELS, GENDER_LEVELS,
                                   "Geography", "Gender"),
        "products_geo": cross_matrix(df, df["NumOfProducts"].to_numpy() - 1, geo,
                                     ["1", "2", "3", "4"], GEOGRAPHY_LEVELS,
                                     "Products", "Geography"),
    }


def model_block() -> dict:
    if not PERM_IMP_PATH.exists():
        return {"available": False}
    imp = pd.read_csv(PERM_IMP_PATH)
    rows = [{"feature": str(r["Feature"]), "f1_drop": round(float(r["F1 Drop"]), 4)}
            for _, r in imp.iterrows()]
    rows.sort(key=lambda r: r["f1_drop"], reverse=True)
    return {
        "available": True,
        "source": str(PERM_IMP_PATH.relative_to(REPO_ROOT)),
        "metric": "F1 drop under feature permutation (representative CV fold, "
                  "stacked ensemble from the paper reproduction)",
        "rows": rows,
    }


def findings_block(df: pd.DataFrame, drivers: dict, model: dict) -> list[dict]:
    def rate(dim: str, label: str) -> float:
        d = drivers[dim]
        return d["rate"][d["labels"].index(label)]

    def npts(dim: str, label: str) -> int:
        d = drivers[dim]
        return d["n"][d["labels"].index(label)]

    overall = df[TARGET].mean()
    zero_share = float((df["Balance"] == 0).mean())
    zero_rate = float(df.loc[df["Balance"] == 0, TARGET].mean())
    pos_rate = float(df.loc[df["Balance"] > 0, TARGET].mean())
    de_zero = float((df.loc[df["Geography"] == "Germany", "Balance"] == 0).mean())
    fr_zero = float((df.loc[df["Geography"] == "France", "Balance"] == 0).mean())
    card_gap = abs(rate("HasCrCard", "Has card") - rate("HasCrCard", "No card"))
    sal_corr = float(df["EstimatedSalary"].corr(df[TARGET]))
    bal_prod = float(df["Balance"].corr(df["NumOfProducts"]))

    def pct(x: float, dp: int = 1) -> str:
        return f"{x * 100:.{dp}f}%"

    findings = [
        {"title": "Product count is the dominant churn driver",
         "big": pct(rate("NumOfProducts", "4"), 0),
         "body": f"Every one of the {npts('NumOfProducts', '4')} customers with 4 products "
                 f"churned, and 3 products is barely better at {pct(rate('NumOfProducts', '3'))} "
                 f"(n={npts('NumOfProducts', '3')}). Two products is the safest state "
                 f"({pct(rate('NumOfProducts', '2'))}), while a single product more than triples "
                 f"that risk ({pct(rate('NumOfProducts', '1'))}).",
         "anchor": "#drivers"},
        {"title": "Germany churns at twice the rate of France or Spain",
         "big": pct(rate("Geography", "Germany")),
         "body": f"German customers churn at {pct(rate('Geography', 'Germany'))} versus "
                 f"{pct(rate('Geography', 'France'))} in France and "
                 f"{pct(rate('Geography', 'Spain'))} in Spain - despite Germany holding only "
                 f"{npts('Geography', 'Germany'):,} of 10,000 accounts.",
         "anchor": "#drivers"},
        {"title": "Churn risk peaks sharply between ages 51 and 60",
         "big": pct(rate("AgeBand", "51-60")),
         "body": f"Churn climbs from {pct(rate('AgeBand', '18-30'))} for under-30s to "
                 f"{pct(rate('AgeBand', '41-50'))} in the 40s and {pct(rate('AgeBand', '51-60'))} "
                 f"for 51-60, then collapses to {pct(rate('AgeBand', '76-92'))} for 76+. "
                 "The relationship is strongly non-monotonic - a tree-friendly, "
                 "linear-model-hostile shape.",
         "anchor": "#interactions"},
        {"title": "Inactive members churn at nearly twice the rate",
         "big": pct(rate("IsActiveMember", "Inactive")),
         "body": f"Inactive members churn at {pct(rate('IsActiveMember', 'Inactive'))} versus "
                 f"{pct(rate('IsActiveMember', 'Active'))} for active members. Activity is also "
                 "the strongest protective interaction: it roughly halves churn within every "
                 "age band.",
         "anchor": "#interactions"},
        {"title": "Women churn substantially more than men",
         "big": pct(rate("Gender", "Female")),
         "body": f"Female customers churn at {pct(rate('Gender', 'Female'))} versus "
                 f"{pct(rate('Gender', 'Male'))} for male customers, and the gap holds within "
                 "every geography (largest in Germany).",
         "anchor": "#interactions"},
        {"title": "The zero-balance cluster is a data artifact worth knowing",
         "big": pct(zero_share),
         "body": f"{pct(zero_share)} of customers carry a balance of exactly zero, yet they "
                 f"churn less ({pct(zero_rate)} vs {pct(pos_rate)} for positive balances). "
                 f"The cluster is geography-dependent: {pct(fr_zero, 0)} of French/Spanish "
                 f"accounts are zero-balance but {pct(de_zero, 0)} of German accounts are - "
                 "likely a data-collection artifact, and the reason Balance correlates with "
                 "Geography.",
         "anchor": "#dictionary"},
        {"title": "Three features carry almost no signal",
         "big": f"{pct(card_gap)} gap",
         "body": f"HasCrCard shifts churn by only {pct(card_gap)} "
                 f"(p={next(a['p_str'] for a in PAYLOAD_CACHE['associations'] if a['feature'] == 'HasCrCard')} on the chi-square test), and EstimatedSalary "
                 f"(r={sal_corr:+.3f}) and Tenure are nearly flat. CreditScore adds only a "
                 "weak signal. Any model leaning on these is fitting noise.",
         "anchor": "#drivers"},
    ]
    if model.get("available"):
        top = model["rows"][0]
        findings.append({
            "title": "The model agrees with the EDA",
            "big": top["feature"],
            "body": "Permutation importance from the paper reproduction ranks "
                    + ", ".join(r["feature"] for r in model["rows"][:4])
                    + " as the top features - the same ordering this EDA surfaces from "
                      "raw churn rates and effect sizes.",
            "anchor": "#model"})
    for i, f in enumerate(findings, start=1):
        f["id"] = i
    return findings


PAYLOAD_CACHE: dict = {}


def raw_block(df: pd.DataFrame) -> dict:
    geo_map = {lv: i for i, lv in enumerate(GEOGRAPHY_LEVELS)}
    gen_map = {lv: i for i, lv in enumerate(GENDER_LEVELS)}
    return {
        "n": len(df),
        "enums": {"Geography": GEOGRAPHY_LEVELS, "Gender": GENDER_LEVELS},
        "cols": {
            "CustomerId": df["CustomerId"].astype(int).tolist(),
            "CreditScore": df["CreditScore"].astype(int).tolist(),
            "Geography": df["Geography"].map(geo_map).astype(int).tolist(),
            "Gender": df["Gender"].map(gen_map).astype(int).tolist(),
            "Age": df["Age"].astype(int).tolist(),
            "Tenure": df["Tenure"].astype(int).tolist(),
            "Balance": [round(float(v), 2) for v in df["Balance"]],
            "NumOfProducts": df["NumOfProducts"].astype(int).tolist(),
            "HasCrCard": df["HasCrCard"].astype(int).tolist(),
            "IsActiveMember": df["IsActiveMember"].astype(int).tolist(),
            "EstimatedSalary": [round(float(v), 2) for v in df["EstimatedSalary"]],
            "Exited": df[TARGET].astype(int).tolist(),
        },
    }


def build_payload(df: pd.DataFrame) -> dict:
    k = int(df[TARGET].sum())
    n = len(df)
    lo, hi = wilson_ci(k, n)
    bins = bins_block()
    drivers = drivers_block(df)
    associations = association_stats(df)
    PAYLOAD_CACHE["associations"] = associations  # used by findings_block
    model = model_block()

    # Build-time invariants for the headline numbers the site shows.
    de = drivers["Geography"]
    assert (de["n"][1], de["k"][1]) == (2509, 814), "Germany breakdown drifted"
    p4 = drivers["NumOfProducts"]
    assert (p4["n"][3], p4["k"][3]) == (60, 60), "NumOfProducts=4 breakdown drifted"

    return {
        "meta": {
            "title": "Bank Customer Churn - Exploratory Data Analysis",
            "source_path": "data/Churn_Modelling.csv",
            "sha256": sha256_file(DATA_PATH),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_rows": n,
            "n_cols_source": int(df.shape[1]),
            "missing_cells": 0,
            "duplicate_rows": 0,
            "overall": {"k": k, "n": n, "rate": round(k / n, 4),
                        "lo": round(lo, 4), "hi": round(hi, 4)},
            "chartjs": "4.5.1",
        },
        "data": raw_block(df),
        "stats": {
            "dictionary": column_profiles(df, bins),
            "associations": associations,
            "correlations": correlation_block(df),
            "drivers": drivers,
            "bins": bins,
            "interactions": interactions_block(df),
            "model": model,
            "findings": findings_block(df, drivers, model),
        },
    }


def inject(template: str, payload: dict) -> str:
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    blob = blob.replace("</", "<\\/")  # valid JSON escape; neutralizes "</script>"
    assert template.count(PAYLOAD_TOKEN) == 1, "payload token must appear exactly once"
    assert "</script" not in blob.lower()
    return template.replace(PAYLOAD_TOKEN, blob, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compute and validate the payload without writing the site")
    args = parser.parse_args()

    df = load_data()
    payload = build_payload(df)
    blob_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    print(f"rows={payload['meta']['n_rows']}  churn={payload['meta']['overall']['rate']:.2%}  "
          f"payload={blob_bytes / 1024:.0f} KiB")
    print(f"findings={len(payload['stats']['findings'])}  "
          f"associations={len(payload['stats']['associations'])}  "
          f"model_available={payload['stats']['model']['available']}")

    if args.check:
        print("check OK (no file written)")
        return

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    html = inject(template, payload)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}  ({OUTPUT_PATH.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
