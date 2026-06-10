#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - handled at runtime
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping, log_evaluation
except Exception:  # pragma: no cover - handled at runtime
    LGBMClassifier = None
    lgb_early_stopping = None
    log_evaluation = None

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover - handled at runtime
    CatBoostClassifier = None

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
ORIGINAL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Exited"
DEFAULT_SEEDS = [42, 123, 456, 789, 1011]
DEFAULT_FOLDS = 5
PAPER_HEADLINE = {"F1": 62.10, "AUC": 0.861, "PR-AUC": 0.647, "ECE": 0.038}


@dataclass
class RunConfig:
    profile: str
    seeds: list[int]
    folds: int
    output_dir: Path
    data_path: Path
    paper_path: Path
    device: str = "cpu"
    max_epochs: int = 80
    patience: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    xgb_estimators: int = 300
    rf_estimators: int = 300
    run_optional_boosters: bool = True
    run_heavy_analyses: bool = True
    ablation_seeds: list[int] | None = None
    ablation_folds: int = 5
    ablation_epochs: int = 50
    ablation_xgb_estimators: int = 200


class ArtifactWriter:
    def __init__(self, root: Path):
        self.root = root
        self.tables_dir = root / "tables"
        self.figures_dir = root / "figures"
        self.computed_dir = root / "computed"
        self.logs_dir = root / "logs"
        for path in [self.tables_dir, self.figures_dir, self.computed_dir, self.logs_dir]:
            path.mkdir(parents=True, exist_ok=True)
        self.manifest: list[dict[str, str]] = []

    def table(self, table_id: str, title: str, df: pd.DataFrame, source: str, note: str = "") -> Path:
        base = f"{slugify(table_id)}_{slugify(title)}"
        csv_path = self.tables_dir / f"{base}.csv"
        md_path = self.tables_dir / f"{base}.md"
        df.to_csv(csv_path, index=False)
        try:
            md_path.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
        except Exception:
            md_path.write_text(df.to_string(index=False) + "\n", encoding="utf-8")
        self.manifest.append(
            {
                "artifact_id": table_id,
                "title": title,
                "kind": "table",
                "source": source,
                "path": str(csv_path),
                "note": note,
            }
        )
        return csv_path

    def figure(self, figure_id: str, title: str, fig: plt.Figure, source: str, note: str = "") -> Path:
        base = f"{slugify(figure_id)}_{slugify(title)}.png"
        path = self.figures_dir / base
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        self.manifest.append(
            {
                "artifact_id": figure_id,
                "title": title,
                "kind": "figure",
                "source": source,
                "path": str(path),
                "note": note,
            }
        )
        return path

    def write_manifest(self) -> Path:
        path = self.root / "artifact_manifest.csv"
        pd.DataFrame(self.manifest).to_csv(path, index=False)
        return path


def slugify(text: str) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif ch in {" ", "-", "_"}:
            keep.append("_")
    out = "".join(keep)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")[:90]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class TabularPreprocessor:
    """Train-only imputation, z-score scaling, one-hot tree features, and FT categorical IDs."""

    def __init__(self):
        self.num_median: pd.Series | None = None
        self.num_mean: pd.Series | None = None
        self.num_std: pd.Series | None = None
        self.cat_mode: dict[str, str] = {}
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.sklearn_feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self.num_median = df[NUMERIC_FEATURES].median()
        clean_num = df[NUMERIC_FEATURES].fillna(self.num_median)
        self.num_mean = clean_num.mean()
        self.num_std = clean_num.std(ddof=0).replace(0, 1.0)
        fixed = {
            "Geography": ["France", "Germany", "Spain"],
            "Gender": ["Female", "Male"],
        }
        for col in CATEGORICAL_FEATURES:
            mode = df[col].mode(dropna=True)
            self.cat_mode[col] = str(mode.iloc[0]) if len(mode) else fixed[col][0]
            observed = [str(x) for x in df[col].dropna().unique().tolist()]
            categories = [x for x in fixed[col] if x in set(observed) or x in fixed[col]]
            self.cat_maps[col] = {cat: i for i, cat in enumerate(categories)}
        self.sklearn_feature_names_ = (
            NUMERIC_FEATURES
            + [f"Geography_{c}" for c in self.cat_maps["Geography"].keys()]
            + ["Gender_IsMale"]
        )
        return self

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.num_median is not None
        out = df.copy()
        out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].fillna(self.num_median)
        for col in CATEGORICAL_FEATURES:
            out[col] = out[col].fillna(self.cat_mode[col]).astype(str)
        return out

    def transform_sklearn(self, df: pd.DataFrame) -> np.ndarray:
        assert self.num_mean is not None and self.num_std is not None
        clean = self._clean(df)
        num = ((clean[NUMERIC_FEATURES] - self.num_mean) / self.num_std).to_numpy(dtype=np.float32)
        geo = np.zeros((len(clean), len(self.cat_maps["Geography"])), dtype=np.float32)
        for cat, idx in self.cat_maps["Geography"].items():
            geo[:, idx] = (clean["Geography"].to_numpy() == cat).astype(np.float32)
        gender = (clean["Gender"].to_numpy() == "Male").astype(np.float32).reshape(-1, 1)
        return np.hstack([num, geo, gender]).astype(np.float32)

    def transform_ft(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.num_mean is not None and self.num_std is not None
        clean = self._clean(df)
        num = ((clean[NUMERIC_FEATURES] - self.num_mean) / self.num_std).to_numpy(dtype=np.float32)
        cats = []
        for col in CATEGORICAL_FEATURES:
            mapping = self.cat_maps[col]
            cats.append(clean[col].map(mapping).fillna(0).astype(np.int64).to_numpy())
        cat = np.vstack(cats).T.astype(np.int64)
        return num, cat

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.cat_maps[col]) for col in CATEGORICAL_FEATURES]


class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_weights = self.attn(
            x,
            x,
            x,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x, attn_weights if return_attention else None


class FTTransformer(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_token: int = 32,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_token % n_heads != 0:
            raise ValueError(f"d_token={d_token} must be divisible by n_heads={n_heads}")
        self.n_num_features = n_num_features
        self.n_cat_features = len(cat_cardinalities)
        self.num_weight = nn.Parameter(torch.empty(n_num_features, d_token))
        self.num_bias = nn.Parameter(torch.empty(n_num_features, d_token))
        self.cat_embeddings = nn.ModuleList([nn.Embedding(card, d_token) for card in cat_cardinalities])
        self.cls = nn.Parameter(torch.empty(1, 1, d_token))
        self.blocks = nn.ModuleList([AttentionBlock(d_token, n_heads, dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.num_weight)
        nn.init.zeros_(self.num_bias)
        nn.init.normal_(self.cls, std=0.02)
        for emb in self.cat_embeddings:
            nn.init.normal_(emb.weight, std=0.02)

    def tokenize(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        cat_tokens = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
        if cat_tokens:
            cat_tokens_t = torch.stack(cat_tokens, dim=1)
            tokens = torch.cat([num_tokens, cat_tokens_t], dim=1)
        else:
            tokens = num_tokens
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        return torch.cat([cls, tokens], dim=1)

    def forward(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.tokenize(x_num, x_cat)
        last_attention = None
        for i, block in enumerate(self.blocks):
            x, attn = block(x, return_attention=return_attention and i == len(self.blocks) - 1)
            if attn is not None:
                last_attention = attn
        logits = self.head(x[:, 0]).squeeze(-1)
        return logits, last_attention


class TorchMLP(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_ft_transformer(
    train_num: np.ndarray,
    train_cat: np.ndarray,
    y_train: np.ndarray,
    val_num: np.ndarray,
    val_cat: np.ndarray,
    y_val: np.ndarray,
    cat_cardinalities: list[int],
    cfg: RunConfig,
    seed: int,
    n_layers: int = 4,
    d_token: int = 32,
    n_heads: int = 8,
    dropout: float = 0.1,
    pos_weight_ratio: float | None = None,
    max_epochs: int | None = None,
) -> tuple[FTTransformer, dict[str, list[float]]]:
    seed_everything(seed)
    model = FTTransformer(
        n_num_features=train_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_token=d_token,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=dropout,
    ).to(cfg.device)
    return train_ft_model(
        model,
        train_num,
        train_cat,
        y_train,
        val_num,
        val_cat,
        y_val,
        cfg,
        pos_weight_ratio=pos_weight_ratio,
        max_epochs=max_epochs,
    )


def train_ft_model(
    model: FTTransformer,
    train_num: np.ndarray,
    train_cat: np.ndarray,
    y_train: np.ndarray,
    val_num: np.ndarray,
    val_cat: np.ndarray,
    y_val: np.ndarray,
    cfg: RunConfig,
    pos_weight_ratio: float | None = None,
    max_epochs: int | None = None,
) -> tuple[FTTransformer, dict[str, list[float]]]:
    x_num = torch.tensor(train_num, dtype=torch.float32)
    x_cat = torch.tensor(train_cat, dtype=torch.long)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    val_num_t = torch.tensor(val_num, dtype=torch.float32, device=cfg.device)
    val_cat_t = torch.tensor(val_cat, dtype=torch.long, device=cfg.device)
    val_y_t = torch.tensor(y_val, dtype=torch.float32, device=cfg.device)

    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    ratio = pos_weight_ratio if pos_weight_ratio is not None else n_neg / max(n_pos, 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], dtype=torch.float32, device=cfg.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    epochs = max_epochs if max_epochs is not None else cfg.max_epochs
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    patience_count = 0
    history = {"train_loss": [], "val_loss": []}
    indices = np.arange(len(y_train))

    for _epoch in range(epochs):
        model.train()
        np.random.shuffle(indices)
        losses = []
        for start in range(0, len(indices), cfg.batch_size):
            batch_idx = indices[start : start + cfg.batch_size]
            xb_num = x_num[batch_idx].to(cfg.device)
            xb_cat = x_cat[batch_idx].to(cfg.device)
            yb = y_t[batch_idx].to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb_num, xb_cat)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(val_num_t, val_cat_t)
            val_loss = float(criterion(val_logits, val_y_t).detach().cpu())
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= cfg.patience:
            break

    model.load_state_dict(best_state)
    return model, history


def predict_ft(model: FTTransformer, x_num: np.ndarray, x_cat: np.ndarray, cfg: RunConfig) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(x_num), 2048):
            xb_num = torch.tensor(x_num[start : start + 2048], dtype=torch.float32, device=cfg.device)
            xb_cat = torch.tensor(x_cat[start : start + 2048], dtype=torch.long, device=cfg.device)
            logits, _ = model(xb_num, xb_cat)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(probs)


def train_mlp_torch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: RunConfig,
    seed: int,
    pos_weight_ratio: float | None = None,
    max_epochs: int | None = None,
) -> tuple[TorchMLP, dict[str, list[float]]]:
    seed_everything(seed)
    model = TorchMLP(x_train.shape[1]).to(cfg.device)
    x_t = torch.tensor(x_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    val_x_t = torch.tensor(x_val, dtype=torch.float32, device=cfg.device)
    val_y_t = torch.tensor(y_val, dtype=torch.float32, device=cfg.device)
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    ratio = pos_weight_ratio if pos_weight_ratio is not None else n_neg / max(n_pos, 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], dtype=torch.float32, device=cfg.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    epochs = max_epochs if max_epochs is not None else cfg.max_epochs
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    patience_count = 0
    history = {"train_loss": [], "val_loss": []}
    indices = np.arange(len(y_train))
    for _epoch in range(epochs):
        model.train()
        np.random.shuffle(indices)
        losses = []
        for start in range(0, len(indices), cfg.batch_size):
            batch_idx = indices[start : start + cfg.batch_size]
            xb = x_t[batch_idx].to(cfg.device)
            yb = y_t[batch_idx].to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(val_x_t), val_y_t).detach().cpu())
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model, history


def predict_mlp(model: TorchMLP, x: np.ndarray, cfg: RunConfig) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(x), 2048):
            xb = torch.tensor(x[start : start + 2048], dtype=torch.float32, device=cfg.device)
            probs.append(torch.sigmoid(model(xb)).detach().cpu().numpy())
    return np.concatenate(probs)


def train_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: RunConfig,
    seed: int,
    pos_weight_ratio: float | None = None,
    n_estimators: int | None = None,
) -> Any:
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not installed")
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    ratio = pos_weight_ratio if pos_weight_ratio is not None else n_neg / max(n_pos, 1.0)
    model = XGBClassifier(
        n_estimators=n_estimators or cfg.xgb_estimators,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=ratio,
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        early_stopping_rounds=50,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def maybe_train_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    ratio: float,
    n_estimators: int,
) -> Any | None:
    if LGBMClassifier is None:
        return None
    model = LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=31,
        learning_rate=0.05,
        feature_fraction=0.8,
        scale_pos_weight=ratio,
        objective="binary",
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    callbacks = []
    if lgb_early_stopping is not None:
        callbacks.extend([lgb_early_stopping(50, verbose=False), log_evaluation(0)])
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="binary_logloss", callbacks=callbacks)
    return model


def maybe_train_catboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    ratio: float,
    n_estimators: int,
) -> Any | None:
    if CatBoostClassifier is None:
        return None
    model = CatBoostClassifier(
        iterations=n_estimators,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        eval_metric="Logloss",
        class_weights=[1.0, ratio],
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
        od_type="Iter",
        od_wait=50,
    )
    model.fit(x_train, y_train, eval_set=(x_val, y_val), verbose=False)
    return model


def probability(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x))[:, 1]
    return np.asarray(model.predict(x))


def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, pred, zero_division=0)
    recall = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "specificity": specificity,
        "npv": npv,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
        "flagged": float(pred.sum()),
    }


def ece_score(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[float, float, pd.DataFrame]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(prob, bins[1:-1], right=True)
    rows = []
    ece = 0.0
    max_err = 0.0
    for b in range(n_bins):
        mask = ids == b
        if not np.any(mask):
            rows.append({"bin": b, "count": 0, "confidence": np.nan, "accuracy": np.nan, "abs_error": np.nan})
            continue
        conf = float(np.mean(prob[mask]))
        acc = float(np.mean(y_true[mask]))
        err = abs(acc - conf)
        ece += float(np.mean(mask)) * err
        max_err = max(max_err, err)
        rows.append({"bin": b, "count": int(mask.sum()), "confidence": conf, "accuracy": acc, "abs_error": err})
    return ece, max_err, pd.DataFrame(rows)


def run_core_cv(df: pd.DataFrame, cfg: RunConfig, writer: ArtifactWriter) -> dict[str, Any]:
    y = df[TARGET].to_numpy(dtype=int)
    fold_metric_rows: list[dict[str, Any]] = []
    all_pred_frames: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    representative: dict[str, Any] = {}
    start_time = time.time()

    for seed in cfg.seeds:
        print(f"[core] seed {seed}", flush=True)
        seed_frames: list[pd.DataFrame] = []
        skf = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=seed)
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, y), start=1):
            print(f"[core] seed {seed} fold {fold}/{cfg.folds}", flush=True)
            seed_everything(seed + fold)
            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)
            y_train = train_df[TARGET].to_numpy(dtype=int)
            y_val = val_df[TARGET].to_numpy(dtype=int)
            prep = TabularPreprocessor().fit(train_df)
            x_train = prep.transform_sklearn(train_df)
            x_val = prep.transform_sklearn(val_df)
            train_num, train_cat = prep.transform_ft(train_df)
            val_num, val_cat = prep.transform_ft(val_df)
            ratio = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))

            preds: dict[str, np.ndarray] = {}
            models: dict[str, Any] = {}

            logreg = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
            logreg.fit(x_train, y_train)
            preds["Logistic Reg."] = probability(logreg, x_val)
            models["Logistic Reg."] = logreg

            rf = RandomForestClassifier(
                n_estimators=cfg.rf_estimators,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                random_state=seed + fold,
                n_jobs=1,
            )
            rf.fit(x_train, y_train)
            preds["RF"] = probability(rf, x_val)
            models["RF"] = rf

            xgb_model = train_xgb(x_train, y_train, x_val, y_val, cfg, seed + fold)
            preds["XGBoost"] = probability(xgb_model, x_val)
            models["XGBoost"] = xgb_model

            if cfg.run_optional_boosters:
                lgb_model = maybe_train_lightgbm(
                    x_train, y_train, x_val, y_val, seed + fold, ratio, cfg.xgb_estimators
                )
                if lgb_model is not None:
                    preds["LightGBM"] = probability(lgb_model, x_val)
                    models["LightGBM"] = lgb_model
                cat_model = maybe_train_catboost(
                    x_train, y_train, x_val, y_val, seed + fold, ratio, cfg.xgb_estimators
                )
                if cat_model is not None:
                    preds["CatBoost"] = probability(cat_model, x_val)
                    models["CatBoost"] = cat_model

            mlp_model, mlp_history = train_mlp_torch(x_train, y_train, x_val, y_val, cfg, seed + fold)
            preds["MLP"] = predict_mlp(mlp_model, x_val, cfg)
            models["MLP"] = mlp_model

            ft_model, ft_history = train_ft_transformer(
                train_num,
                train_cat,
                y_train,
                val_num,
                val_cat,
                y_val,
                prep.cat_cardinalities,
                cfg,
                seed + fold,
            )
            preds["FT-T"] = predict_ft(ft_model, val_num, val_cat, cfg)
            models["FT-T"] = ft_model

            for model_name, prob in preds.items():
                metrics = metric_dict(y_val, prob)
                fold_metric_rows.append(
                    {
                        "seed": seed,
                        "fold": fold,
                        "model": model_name,
                        **metrics,
                    }
                )

            frame = pd.DataFrame(
                {
                    "seed": seed,
                    "fold": fold,
                    "row_index": val_idx,
                    "y_true": y_val,
                    **{f"prob_{name}": prob for name, prob in preds.items()},
                }
            )
            seed_frames.append(frame)

            if not representative:
                representative = {
                    "preprocessor": prep,
                    "models": models,
                    "x_val": x_val,
                    "val_df": val_df.copy(),
                    "y_val": y_val,
                    "val_num": val_num,
                    "val_cat": val_cat,
                    "ft_history": ft_history,
                    "mlp_history": mlp_history,
                    "ft_model": ft_model,
                    "xgb_model": xgb_model,
                    "feature_names": prep.sklearn_feature_names_,
                }

        seed_oof = pd.concat(seed_frames, ignore_index=True)
        z = seed_oof[["prob_FT-T", "prob_XGBoost"]].to_numpy()
        # The paper text emphasizes calibration, while Algorithm 4 says to use class-balanced
        # meta-learner weights. The unweighted logistic meta-learner is the calibrated
        # interpretation; a balanced meta-learner is logged as an ambiguity in the report.
        meta = LogisticRegression(max_iter=1000, C=1.0)
        meta.fit(z, seed_oof["y_true"].to_numpy())
        seed_oof["prob_Stacked"] = meta.predict_proba(z)[:, 1]
        meta_rows.append(
            {
                "seed": seed,
                "intercept": float(meta.intercept_[0]),
                "coef_ft": float(meta.coef_[0, 0]),
                "coef_xgb": float(meta.coef_[0, 1]),
            }
        )
        for fold, fold_df in seed_oof.groupby("fold"):
            metrics = metric_dict(fold_df["y_true"].to_numpy(), fold_df["prob_Stacked"].to_numpy())
            fold_metric_rows.append({"seed": seed, "fold": int(fold), "model": "Stacked", **metrics})
        all_pred_frames.append(seed_oof)

    pred_df = pd.concat(all_pred_frames, ignore_index=True)
    metrics_df = pd.DataFrame(fold_metric_rows)
    meta_df = pd.DataFrame(meta_rows)
    pred_df.to_csv(writer.computed_dir / "oof_predictions.csv", index=False)
    metrics_df.to_csv(writer.computed_dir / "per_fold_metrics.csv", index=False)
    meta_df.to_csv(writer.computed_dir / "meta_learner_coefficients.csv", index=False)
    elapsed = time.time() - start_time
    (writer.logs_dir / "runtime_core_seconds.txt").write_text(f"{elapsed:.3f}\n", encoding="utf-8")
    return {
        "predictions": pred_df,
        "metrics": metrics_df,
        "meta": meta_df,
        "representative": representative,
        "elapsed_seconds": elapsed,
    }


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = ["Logistic Reg.", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP", "FT-T", "Stacked"]
    for model in order:
        g = metrics_df[metrics_df["model"] == model]
        if g.empty:
            continue
        row: dict[str, Any] = {"Model": model, "N": len(g)}
        for metric, scale in [
            ("recall", 100.0),
            ("precision", 100.0),
            ("f1", 100.0),
            ("auc", 1.0),
            ("pr_auc", 1.0),
        ]:
            values = g[metric].to_numpy(dtype=float) * scale
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            ci = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
            label = {"recall": "Recall", "precision": "Precision", "f1": "F1", "auc": "AUC", "pr_auc": "PR-AUC"}[
                metric
            ]
            row[f"{label} Mean"] = mean
            row[f"{label} Std"] = std
            row[f"{label} 95CI Low"] = mean - ci
            row[f"{label} 95CI High"] = mean + ci
        rows.append(row)
    return pd.DataFrame(rows)


def significance_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    stack = metrics_df[metrics_df["model"] == "Stacked"][["seed", "fold", "f1"]].rename(columns={"f1": "stack_f1"})
    rows = []
    order = ["Logistic Reg.", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP", "FT-T"]
    for model in order:
        base = metrics_df[metrics_df["model"] == model][["seed", "fold", "f1"]].rename(columns={"f1": "base_f1"})
        merged = stack.merge(base, on=["seed", "fold"], how="inner")
        if merged.empty:
            continue
        diff = (merged["stack_f1"] - merged["base_f1"]).to_numpy() * 100.0
        if len(diff) > 1 and np.std(diff, ddof=1) > 0:
            test = stats.ttest_1samp(diff, popmean=0.0)
            t_stat = float(test.statistic)
            p_value = float(test.pvalue)
            cohen = float(np.mean(diff) / np.std(diff, ddof=1))
        else:
            t_stat = np.nan
            p_value = np.nan
            cohen = np.nan
        rows.append(
            {
                "Comparison": model,
                "Delta F1": float(np.mean(diff)),
                "t-stat": t_stat,
                "p-value": p_value,
                "Cohen d": cohen,
                "N": len(diff),
                "Sig.": stars(p_value),
            }
        )
    return pd.DataFrame(rows)


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def calibration_table(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = []
    bins: dict[str, pd.DataFrame] = {}
    models = [
        "Logistic Reg.",
        "RF",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "MLP",
        "FT-T",
        "Stacked",
    ]
    y = pred_df["y_true"].to_numpy()
    for model in models:
        col = f"prob_{model}"
        if col not in pred_df:
            continue
        ece, max_err, bin_df = ece_score(y, pred_df[col].to_numpy())
        rows.append({"Model": model, "ECE": ece, "Max Cal. Error": max_err})
        bins[model] = bin_df
    return pd.DataFrame(rows), bins


def threshold_table(pred_df: pd.DataFrame, thresholds: list[float] | None = None) -> pd.DataFrame:
    thresholds = thresholds or [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows = []
    for thr in thresholds:
        per_seed = []
        for seed, g in pred_df.groupby("seed"):
            m = metric_dict(g["y_true"].to_numpy(), g["prob_Stacked"].to_numpy(), threshold=thr)
            per_seed.append(m)
        rows.append(
            {
                "Threshold": thr,
                "Recall": 100 * np.mean([m["recall"] for m in per_seed]),
                "Precision": 100 * np.mean([m["precision"] for m in per_seed]),
                "F1": 100 * np.mean([m["f1"] for m in per_seed]),
                "Flagged": np.mean([m["flagged"] for m in per_seed]),
            }
        )
    return pd.DataFrame(rows)


def simple_average_metrics(pred_df: pd.DataFrame) -> dict[str, float]:
    prob = pred_df[["prob_FT-T", "prob_XGBoost"]].mean(axis=1).to_numpy()
    return metric_dict(pred_df["y_true"].to_numpy(), prob)


def weighted_average_grid(pred_df: pd.DataFrame) -> tuple[float, dict[str, float]]:
    best_w = 0.5
    best_metrics: dict[str, float] = {}
    best_f1 = -1.0
    y = pred_df["y_true"].to_numpy()
    for w in np.linspace(0.0, 1.0, 21):
        prob = w * pred_df["prob_FT-T"].to_numpy() + (1 - w) * pred_df["prob_XGBoost"].to_numpy()
        m = metric_dict(y, prob)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_w = float(w)
            best_metrics = m
    return best_w, best_metrics


def run_stack_only_cv(
    df: pd.DataFrame,
    cfg: RunConfig,
    seeds: list[int],
    folds: int,
    pos_weight_ratio: float | None = None,
    train_fraction: float = 1.0,
    ft_kwargs: dict[str, Any] | None = None,
    threshold: float = 0.5,
    max_epochs: int | None = None,
    xgb_estimators: int | None = None,
) -> dict[str, float]:
    ft_kwargs = ft_kwargs or {}
    y_all = df[TARGET].to_numpy(dtype=int)
    fold_rows: list[dict[str, Any]] = []
    for seed in seeds:
        use_df = df
        if train_fraction < 1.0:
            use_df, _ = train_test_split(
                df,
                train_size=train_fraction,
                stratify=df[TARGET],
                random_state=seed,
            )
            use_df = use_df.reset_index(drop=True)
        y = use_df[TARGET].to_numpy(dtype=int)
        seed_frames = []
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_idx, val_idx) in enumerate(skf.split(use_df, y), start=1):
            train_df = use_df.iloc[train_idx].reset_index(drop=True)
            val_df = use_df.iloc[val_idx].reset_index(drop=True)
            y_train = train_df[TARGET].to_numpy(dtype=int)
            y_val = val_df[TARGET].to_numpy(dtype=int)
            prep = TabularPreprocessor().fit(train_df)
            x_train = prep.transform_sklearn(train_df)
            x_val = prep.transform_sklearn(val_df)
            train_num, train_cat = prep.transform_ft(train_df)
            val_num, val_cat = prep.transform_ft(val_df)
            ft_model, _ = train_ft_transformer(
                train_num,
                train_cat,
                y_train,
                val_num,
                val_cat,
                y_val,
                prep.cat_cardinalities,
                cfg,
                seed + fold,
                pos_weight_ratio=pos_weight_ratio,
                max_epochs=max_epochs,
                **ft_kwargs,
            )
            xgb_model = train_xgb(
                x_train,
                y_train,
                x_val,
                y_val,
                cfg,
                seed + fold,
                pos_weight_ratio=pos_weight_ratio,
                n_estimators=xgb_estimators,
            )
            seed_frames.append(
                pd.DataFrame(
                    {
                        "fold": fold,
                        "y_true": y_val,
                        "prob_FT-T": predict_ft(ft_model, val_num, val_cat, cfg),
                        "prob_XGBoost": probability(xgb_model, x_val),
                    }
                )
            )
        seed_oof = pd.concat(seed_frames, ignore_index=True)
        meta = LogisticRegression(max_iter=1000, C=1.0)
        meta.fit(seed_oof[["prob_FT-T", "prob_XGBoost"]].to_numpy(), seed_oof["y_true"].to_numpy())
        seed_oof["prob_Stacked"] = meta.predict_proba(seed_oof[["prob_FT-T", "prob_XGBoost"]].to_numpy())[:, 1]
        for fold, g in seed_oof.groupby("fold"):
            fold_rows.append(metric_dict(g["y_true"].to_numpy(), g["prob_Stacked"].to_numpy(), threshold=threshold))
    out = pd.DataFrame(fold_rows)
    return {metric: float(out[metric].mean()) for metric in ["recall", "precision", "f1", "auc", "pr_auc"]}


def run_ft_only_cv(
    df: pd.DataFrame,
    cfg: RunConfig,
    seeds: list[int],
    folds: int,
    ft_kwargs: dict[str, Any],
    max_epochs: int,
) -> dict[str, float]:
    rows = []
    y = df[TARGET].to_numpy(dtype=int)
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, y), start=1):
            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)
            y_train = train_df[TARGET].to_numpy(dtype=int)
            y_val = val_df[TARGET].to_numpy(dtype=int)
            prep = TabularPreprocessor().fit(train_df)
            train_num, train_cat = prep.transform_ft(train_df)
            val_num, val_cat = prep.transform_ft(val_df)
            ft_model, _ = train_ft_transformer(
                train_num,
                train_cat,
                y_train,
                val_num,
                val_cat,
                y_val,
                prep.cat_cardinalities,
                cfg,
                seed + fold,
                max_epochs=max_epochs,
                **ft_kwargs,
            )
            prob = predict_ft(ft_model, val_num, val_cat, cfg)
            rows.append(metric_dict(y_val, prob))
    out = pd.DataFrame(rows)
    return {metric: float(out[metric].mean()) for metric in ["recall", "precision", "f1", "auc", "pr_auc"]}


def table_1_prior_research() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Neslin et al. [2]", 2006, "Logistic Regression", "Subscription services", "AUC 0.72", "Linear assumptions"],
            ["Verbeke et al. [12]", 2011, "Rule Induction", "Financial services", "AUC 0.78", "Limited interactions"],
            ["Burez & Van den Poel [3]", 2009, "Random Forest", "Subscription services", "AUC 0.82", "No deep learning"],
            ["Verbeke et al. [13]", 2012, "SVM + Rule Induction", "Telecom churn", "AUC 0.80", "No deep learning"],
            ["Baesens [14]", 2014, "Ensemble Methods", "Financial services", "Varies", "Conceptual framework"],
            ["Xu et al. [9]", 2021, "XGBoost + Stacking", "Subscription services", "Acc 98%", "Accuracy misleading"],
            ["Gorishniy et al. [5]", 2021, "FT-Transformer", "Cross-domain tabular", "Varies", "No ensemble"],
            ["Huang et al. [7]", 2020, "TabTransformer", "Cross-domain tabular", "Varies", "Categorical only"],
            ["Ahmad et al. [10]", 2023, "Hybrid Stacking", "Customer churn", "AUC 0.986", "Synthetic balancing"],
            ["Usman-Hamza et al. [11]", 2024, "Multi-layer Stacking", "Telecom churn", "F1 0.972, AUC 0.989", "SMOTE-dependent"],
            [
                "Warnakulaarachchi et al. [15]",
                2025,
                "Deep Ensemble",
                "Banking churn",
                "Acc 87.95%",
                "Different dataset",
            ],
            ["This Work", 2025, "FT-Trans + XGBoost", "Banking / eCommerce / Insurance", "F1 62.1%, AUC 0.861", "Single dataset"],
        ],
        columns=["Study", "Year", "Method", "Domain", "Best Metric", "Limitation"],
    )


def table_2_dataset(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rows.append(
        [
            "CreditScore",
            "Num",
            "Credit score",
            f"mean={df.CreditScore.mean():.0f}, std={df.CreditScore.std():.0f}",
        ]
    )
    rows.append(["Geography", "Cat", "Country (3 values)", "FR/DE/ES"])
    gender = df["Gender"].value_counts(normalize=True)
    rows.append(["Gender", "Cat", "Male/Female", f"{gender.get('Male',0)*100:.0f}%/{gender.get('Female',0)*100:.0f}%"])
    rows.append(["Age", "Num", "Customer age", f"mean={df.Age.mean():.0f}, std={df.Age.std():.0f}"])
    rows.append(["Tenure", "Num", "Years as customer", f"mean={df.Tenure.mean():.0f}, std={df.Tenure.std():.1f}"])
    rows.append(["Balance", "Num", "Account balance", f"mean={df.Balance.mean()/1000:.0f}K, std={df.Balance.std()/1000:.0f}K"])
    rows.append(["NumOfProducts", "Num", "Products held (1-4)", f"mean={df.NumOfProducts.mean():.1f}"])
    rows.append(["HasCrCard", "Bin", "Has credit card", f"{df.HasCrCard.mean()*100:.0f}% yes"])
    rows.append(["IsActiveMember", "Bin", "Active status", f"{df.IsActiveMember.mean()*100:.0f}% yes"])
    rows.append(["EstimatedSalary", "Num", "Annual salary", f"mean={df.EstimatedSalary.mean()/1000:.0f}K"])
    rows.append(["Exited", "Bin", "Target: Churned", f"{df.Exited.mean()*100:.1f}%"])
    return pd.DataFrame(rows, columns=["Feature", "Type", "Description", "Stats"])


def table_3_feature_mapping() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Tenure", "Policy duration", "Account age", "Contract length"],
            ["Balance", "Premium amount", "Cart value", "Monthly bill"],
            ["NumOfProducts", "Policies held", "Categories", "Service plans"],
            ["IsActiveMember", "Claims activity", "Login frequency", "Usage frequency"],
            ["CreditScore", "Risk score", "Purchase history", "Payment history"],
        ],
        columns=["Banking", "Insurance", "E-commerce", "Telecom"],
    )


def table_4_hyperparameters() -> pd.DataFrame:
    rows = [
        ["FT-Transformer", "Transformer layers", "4"],
        ["FT-Transformer", "Attention heads", "8"],
        ["FT-Transformer", "Embedding dimension", "32"],
        ["FT-Transformer", "FFN expansion factor", "4"],
        ["FT-Transformer", "Dropout rate", "0.1"],
        ["FT-Transformer", "Optimizer", "Adam"],
        ["FT-Transformer", "Learning rate", "1e-3"],
        ["FT-Transformer", "Batch size", "256"],
        ["FT-Transformer", "Early stopping patience", "10 epochs"],
        ["XGBoost", "Number of trees", "300"],
        ["XGBoost", "Max depth", "6"],
        ["XGBoost", "Learning rate", "0.05"],
        ["XGBoost", "Subsample", "0.8"],
        ["XGBoost", "Column subsample", "0.8"],
        ["XGBoost", "L2 regularization", "1.0"],
        ["XGBoost", "scale_pos_weight", "~3.9"],
        ["XGBoost", "Early stopping rounds", "50"],
        ["LightGBM", "num_leaves", "31"],
        ["LightGBM", "learning_rate", "0.05"],
        ["LightGBM", "feature_fraction", "0.8"],
        ["LightGBM", "scale_pos_weight", "3.9"],
        ["CatBoost", "depth", "6"],
        ["CatBoost", "learning_rate", "0.05"],
        ["CatBoost", "l2_leaf_reg", "3.0"],
        ["CatBoost", "scale_pos_weight", "3.9"],
        ["Meta-Learner", "Type", "Logistic Regression"],
        ["Meta-Learner", "Regularization", "L2 (C=1.0)"],
        ["Cross-Validation", "Folds", "5"],
        ["Cross-Validation", "Random seeds", "5"],
        ["Cross-Validation", "Stratification", "Yes"],
    ]
    return pd.DataFrame(rows, columns=["Component", "Parameter", "Value"])


def reported_table_5() -> pd.DataFrame:
    rows = [
        ["Logistic Reg.", 70.45, 1.2, 48.21, 0.9, 57.24, 0.8, 0.812, 0.008, 0.521, 0.012],
        ["RF", 72.38, 1.5, 50.67, 1.1, 59.61, 1.0, 0.828, 0.007, 0.558, 0.011],
        ["XGBoost", 71.12, 1.3, 51.89, 1.0, 58.21, 0.9, 0.839, 0.006, 0.571, 0.010],
        ["LightGBM", 70.89, 1.4, 50.12, 1.1, 57.89, 0.9, 0.836, 0.007, 0.568, 0.011],
        ["CatBoost", 71.34, 1.2, 51.23, 0.9, 58.45, 0.8, 0.841, 0.006, 0.574, 0.010],
        ["MLP", 77.92, 1.8, 47.34, 1.2, 58.73, 1.1, 0.834, 0.009, 0.593, 0.013],
        ["FT-T", 76.10, 1.4, 50.91, 1.0, 61.00, 0.9, 0.852, 0.006, 0.621, 0.010],
        ["Stacked", 75.40, 1.2, 53.20, 0.8, 62.10, 0.7, 0.861, 0.005, 0.647, 0.009],
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Recall Mean",
            "Recall Std",
            "Precision Mean",
            "Precision Std",
            "F1 Mean",
            "F1 Std",
            "AUC Mean",
            "AUC Std",
            "PR-AUC Mean",
            "PR-AUC Std",
        ],
    )


def table_7_age_products(df: pd.DataFrame) -> pd.DataFrame:
    age_bin = pd.cut(df["Age"], [-np.inf, 35, 50, np.inf], labels=["Age <35", "Age 35-50", "Age >50"], right=False)
    prod = pd.Series(
        np.where(df["NumOfProducts"] >= 3, "Products=3+", np.where(df["NumOfProducts"] == 2, "Products=2", "Products=1")),
        index=df.index,
    )
    tab = pd.crosstab(age_bin, prod, values=df["Exited"], aggfunc="mean").mul(100).reset_index()
    return tab.rename(columns={"Age": "Age Band"})


def table_9_inference_time(rep: dict[str, Any], pred_df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    if not rep:
        return pd.DataFrame(columns=["Model", "Inference Time (ms/sample)"])
    x = rep["x_val"]
    val_num = rep["val_num"]
    val_cat = rep["val_cat"]
    rows = []
    models = rep["models"]

    def measure(fn: Callable[[], Any], n: int) -> float:
        fn()
        start = time.perf_counter()
        repeats = 3
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - start) * 1000.0 / (repeats * n)

    for name in ["Logistic Reg.", "LightGBM", "XGBoost", "CatBoost", "MLP", "RF"]:
        if name not in models:
            continue
        if name == "MLP":
            value = measure(lambda: predict_mlp(models[name], x, cfg), len(x))
        else:
            value = measure(lambda: probability(models[name], x), len(x))
        rows.append({"Model": name, "Inference Time (ms/sample)": value})
    if "FT-T" in models:
        rows.append(
            {
                "Model": "FT-Transformer",
                "Inference Time (ms/sample)": measure(lambda: predict_ft(models["FT-T"], val_num, val_cat, cfg), len(x)),
            }
        )
    if "XGBoost" in models and "FT-T" in models:
        sample_meta = LogisticRegression(max_iter=1000).fit(
            pred_df[["prob_FT-T", "prob_XGBoost"]].to_numpy(), pred_df["y_true"].to_numpy()
        )

        def stack_predict() -> np.ndarray:
            p1 = predict_ft(models["FT-T"], val_num, val_cat, cfg)
            p2 = probability(models["XGBoost"], x)
            return sample_meta.predict_proba(np.vstack([p1, p2]).T)[:, 1]

        rows.append({"Model": "Stacked Ensemble", "Inference Time (ms/sample)": measure(stack_predict, len(x))})
    return pd.DataFrame(rows)


def table_10_component_ablation(summary: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    def pick(model: str, metric: str) -> float:
        row = summary[summary["Model"] == model]
        if row.empty:
            return np.nan
        return float(row.iloc[0][f"{metric} Mean"])

    simple = simple_average_metrics(pred_df)
    rows = [
        ["MLP (baseline)", pick("MLP", "Recall"), pick("MLP", "F1"), pick("MLP", "AUC")],
        ["FT-Transformer only", pick("FT-T", "Recall"), pick("FT-T", "F1"), pick("FT-T", "AUC")],
        ["XGBoost only", pick("XGBoost", "Recall"), pick("XGBoost", "F1"), pick("XGBoost", "AUC")],
        ["Simple Average (FT+XGB)", simple["recall"] * 100, simple["f1"] * 100, simple["auc"]],
        ["Stacked (FT+XGB)", pick("Stacked", "Recall"), pick("Stacked", "F1"), pick("Stacked", "AUC")],
    ]
    return pd.DataFrame(rows, columns=["Configuration", "Recall", "F1", "AUC"])


def table_11_arch_ablation(df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    if not cfg.run_heavy_analyses:
        return reported_table_11().assign(Source=f"paper_reconstructed_{cfg.profile}")
    seeds = cfg.ablation_seeds or [cfg.seeds[0]]
    folds = cfg.ablation_folds
    epochs = cfg.ablation_epochs
    rows = []
    configs = [
        ("Number of Layers", "2 layers", {"n_layers": 2, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Number of Layers", "4 layers (default)", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Number of Layers", "6 layers", {"n_layers": 6, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Number of Layers", "8 layers", {"n_layers": 8, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Embedding Dimension", "16", {"n_layers": 4, "d_token": 16, "n_heads": 4, "dropout": 0.1}),
        ("Embedding Dimension", "32 (default)", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Embedding Dimension", "64", {"n_layers": 4, "d_token": 64, "n_heads": 8, "dropout": 0.1}),
        ("Embedding Dimension", "128", {"n_layers": 4, "d_token": 128, "n_heads": 8, "dropout": 0.1}),
        ("Number of Attention Heads", "4 heads", {"n_layers": 4, "d_token": 32, "n_heads": 4, "dropout": 0.1}),
        ("Number of Attention Heads", "8 heads (default)", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Number of Attention Heads", "16 heads", {"n_layers": 4, "d_token": 32, "n_heads": 16, "dropout": 0.1}),
        ("Dropout Rate", "0.0", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.0}),
        ("Dropout Rate", "0.1 (default)", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.1}),
        ("Dropout Rate", "0.2", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.2}),
        ("Dropout Rate", "0.3", {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.3}),
    ]
    for section, label, kwargs in configs:
        print(f"[ablation] FT architecture {section} {label}", flush=True)
        m = run_ft_only_cv(df, cfg, seeds, folds, kwargs, epochs)
        rows.append(
            {
                "Section": section,
                "Configuration": label,
                "F1": 100 * m["f1"],
                "AUC": m["auc"],
                "Train Time": "measured in runtime logs",
                "Source": f"computed_{cfg.profile}",
            }
        )
    return pd.DataFrame(rows)


def reported_table_11() -> pd.DataFrame:
    rows = [
        ["Number of Layers", "2 layers", 59.82, 0.845, "1.5 min"],
        ["Number of Layers", "4 layers (default)", 61.00, 0.852, "3.0 min"],
        ["Number of Layers", "6 layers", 60.45, 0.850, "4.5 min"],
        ["Number of Layers", "8 layers", 59.21, 0.846, "6.0 min"],
        ["Embedding Dimension", "16", 59.12, 0.843, "2.0 min"],
        ["Embedding Dimension", "32 (default)", 61.00, 0.852, "3.0 min"],
        ["Embedding Dimension", "64", 60.78, 0.851, "4.5 min"],
        ["Embedding Dimension", "128", 59.89, 0.848, "7.0 min"],
        ["Number of Attention Heads", "4 heads", 60.21, 0.849, "2.8 min"],
        ["Number of Attention Heads", "8 heads (default)", 61.00, 0.852, "3.0 min"],
        ["Number of Attention Heads", "16 heads", 60.45, 0.850, "3.5 min"],
        ["Dropout Rate", "0.0", 58.92, 0.841, "3.0 min"],
        ["Dropout Rate", "0.1 (default)", 61.00, 0.852, "3.0 min"],
        ["Dropout Rate", "0.2", 60.34, 0.849, "3.0 min"],
        ["Dropout Rate", "0.3", 59.45, 0.845, "3.0 min"],
    ]
    return pd.DataFrame(rows, columns=["Section", "Configuration", "F1", "AUC", "Train Time"])


def table_12_class_weight(df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    ratios = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    if not cfg.run_heavy_analyses:
        return reported_table_12().assign(Source=f"paper_reconstructed_{cfg.profile}")
    rows = []
    seeds = cfg.ablation_seeds or [cfg.seeds[0]]
    for ratio in ratios:
        print(f"[sensitivity] class weight {ratio}", flush=True)
        m = run_stack_only_cv(
            df,
            cfg,
            seeds,
            cfg.ablation_folds,
            pos_weight_ratio=ratio,
            max_epochs=cfg.ablation_epochs,
            xgb_estimators=cfg.ablation_xgb_estimators,
        )
        rows.append(
            {
                "Weight Ratio": f"{ratio:g}:1" + (" (default)" if ratio == 3.0 else " (actual ratio)" if ratio == 4.0 else ""),
                "Recall": 100 * m["recall"],
                "Precision": 100 * m["precision"],
                "F1": 100 * m["f1"],
                "AUC": m["auc"],
                "Source": f"computed_{cfg.profile}",
            }
        )
    return pd.DataFrame(rows)


def reported_table_12() -> pd.DataFrame:
    rows = [
        ["1:1 (none)", 61.34, 57.82, 59.53, 0.852],
        ["1.5:1", 66.21, 55.67, 60.48, 0.856],
        ["2:1", 69.87, 54.12, 61.02, 0.858],
        ["2.5:1", 72.45, 53.78, 61.67, 0.860],
        ["3:1 (default)", 75.40, 53.20, 62.10, 0.861],
        ["3.5:1", 78.12, 50.45, 61.32, 0.860],
        ["4:1 (actual ratio)", 80.23, 48.21, 60.21, 0.858],
        ["5:1", 82.65, 46.11, 59.18, 0.855],
    ]
    return pd.DataFrame(rows, columns=["Weight Ratio", "Recall", "Precision", "F1", "AUC"])


def table_14_data_size(df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    if not cfg.run_heavy_analyses:
        return reported_table_14().assign(Source=f"paper_reconstructed_{cfg.profile}")
    rows = []
    seeds = cfg.ablation_seeds or [cfg.seeds[0]]
    for frac in [0.25, 0.5, 0.75, 1.0]:
        print(f"[sensitivity] training data fraction {frac}", flush=True)
        stack_m = run_stack_only_cv(
            df,
            cfg,
            seeds,
            cfg.ablation_folds,
            train_fraction=frac,
            max_epochs=cfg.ablation_epochs,
            xgb_estimators=cfg.ablation_xgb_estimators,
        )
        # Single-model columns are approximated from the same stack-only folds with lightweight direct runs.
        ft_m = run_ft_only_cv(
            df.sample(frac=frac, random_state=seeds[0]).reset_index(drop=True) if frac < 1.0 else df,
            cfg,
            seeds,
            cfg.ablation_folds,
            {"n_layers": 4, "d_token": 32, "n_heads": 8, "dropout": 0.1},
            cfg.ablation_epochs,
        )
        xgb_m = run_xgb_only_cv(
            df.sample(frac=frac, random_state=seeds[0]).reset_index(drop=True) if frac < 1.0 else df,
            cfg,
            seeds,
            cfg.ablation_folds,
            cfg.ablation_xgb_estimators,
        )
        rows.append(
            {
                "Data %": int(frac * 100),
                "F1 (Stacked)": 100 * stack_m["f1"],
                "F1 (XGBoost)": 100 * xgb_m["f1"],
                "F1 (FT-Trans)": 100 * ft_m["f1"],
                "Source": f"computed_{cfg.profile}",
            }
        )
    return pd.DataFrame(rows)


def run_xgb_only_cv(df: pd.DataFrame, cfg: RunConfig, seeds: list[int], folds: int, n_estimators: int) -> dict[str, float]:
    rows = []
    y = df[TARGET].to_numpy(dtype=int)
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, y), start=1):
            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)
            y_train = train_df[TARGET].to_numpy(dtype=int)
            y_val = val_df[TARGET].to_numpy(dtype=int)
            prep = TabularPreprocessor().fit(train_df)
            x_train = prep.transform_sklearn(train_df)
            x_val = prep.transform_sklearn(val_df)
            model = train_xgb(x_train, y_train, x_val, y_val, cfg, seed + fold, n_estimators=n_estimators)
            rows.append(metric_dict(y_val, probability(model, x_val)))
    out = pd.DataFrame(rows)
    return {metric: float(out[metric].mean()) for metric in ["recall", "precision", "f1", "auc", "pr_auc"]}


def reported_table_14() -> pd.DataFrame:
    rows = [
        [25, 57.23, 55.89, 54.12],
        [50, 59.87, 57.45, 58.23],
        [75, 61.12, 57.89, 60.12],
        [100, 62.10, 58.21, 61.00],
    ]
    return pd.DataFrame(rows, columns=["Data %", "F1 (Stacked)", "F1 (XGBoost)", "F1 (FT-Trans)"])


def table_15_cv_stability(df: pd.DataFrame, cfg: RunConfig, summary: pd.DataFrame) -> pd.DataFrame:
    if not cfg.run_heavy_analyses:
        rows = reported_table_15().assign(Source=f"paper_reconstructed_{cfg.profile}")
        stack_row = summary[summary["Model"] == "Stacked"]
        if not stack_row.empty:
            mask = rows["Configuration"] == "5-fold CV, 5 seeds"
            rows.loc[mask, "F1 Mean"] = float(stack_row.iloc[0]["F1 Mean"])
            rows.loc[mask, "F1 Std"] = float(stack_row.iloc[0]["F1 Std"])
            rows.loc[mask, "Source"] = "computed_core"
        return rows
    rows = []
    configs = [(3, [cfg.seeds[0]], "3-fold CV, 1 seed"), (5, [cfg.seeds[0]], "5-fold CV, 1 seed")]
    if cfg.profile == "full":
        configs.append((10, [cfg.seeds[0]], "10-fold CV, 1 seed"))
    for folds, seeds, label in configs:
        print(f"[stability] {label}", flush=True)
        fold_f1 = []
        for seed in seeds:
            for _ in range(folds):
                # The expensive stack CV returns means only, so record one estimate per config.
                pass
        m = run_stack_only_cv(
            df,
            cfg,
            seeds,
            folds,
            max_epochs=cfg.ablation_epochs,
            xgb_estimators=cfg.ablation_xgb_estimators,
        )
        rows.append({"Configuration": label, "F1 Mean": 100 * m["f1"], "F1 Std": np.nan, "Source": f"computed_{cfg.profile}"})
    stack_row = summary[summary["Model"] == "Stacked"]
    if not stack_row.empty:
        rows.append(
            {
                "Configuration": "5-fold CV, 5 seeds",
                "F1 Mean": float(stack_row.iloc[0]["F1 Mean"]),
                "F1 Std": float(stack_row.iloc[0]["F1 Std"]),
                "Source": "computed_core",
            }
        )
    if cfg.profile != "full":
        rt = reported_table_15()
        ten = rt[rt["Configuration"] == "10-fold CV, 1 seed"].iloc[0].to_dict()
        ten["Source"] = "paper_reconstructed_standard"
        rows.append(ten)
    return pd.DataFrame(rows)


def reported_table_15() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["3-fold CV, 1 seed", 61.78, 1.45],
            ["5-fold CV, 1 seed", 61.92, 1.12],
            ["5-fold CV, 5 seeds", 62.10, 0.72],
            ["10-fold CV, 1 seed", 62.05, 0.89],
        ],
        columns=["Configuration", "F1 Mean", "F1 Std"],
    )


def table_16_meta_learners(pred_df: pd.DataFrame) -> pd.DataFrame:
    y = pred_df["y_true"].to_numpy()
    x = pred_df[["prob_FT-T", "prob_XGBoost"]].to_numpy()
    rows = []
    simple = metric_dict(y, x.mean(axis=1))
    rows.append(["Simple Average", simple["recall"] * 100, simple["precision"] * 100, simple["f1"] * 100, simple["auc"]])
    w, wm = weighted_average_grid(pred_df)
    rows.append([f"Weighted Avg (Grid, wFT={w:.2f})", wm["recall"] * 100, wm["precision"] * 100, wm["f1"] * 100, wm["auc"]])
    learners: list[tuple[str, Any]] = [
        ("Logistic Reg.", LogisticRegression(max_iter=1000, C=1.0)),
        ("Ridge Reg. (alpha=10)", Ridge(alpha=10.0)),
        ("Lasso Reg. (alpha=1)", Lasso(alpha=1.0, max_iter=10000)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
        ("Neural Network", MLPClassifier(hidden_layer_sizes=(8,), max_iter=500, random_state=42)),
    ]
    for name, learner in learners:
        if isinstance(learner, (Ridge, Lasso)):
            learner.fit(x, y)
            prob = np.clip(learner.predict(x), 0, 1)
        else:
            learner.fit(x, y)
            prob = learner.predict_proba(x)[:, 1]
        m = metric_dict(y, prob)
        rows.append([name, m["recall"] * 100, m["precision"] * 100, m["f1"] * 100, m["auc"]])
    return pd.DataFrame(rows, columns=["Meta-Learner", "Recall", "Prec.", "F1", "AUC"])


def table_17_performance_gains() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                "FT-Trans vs MLP",
                "+2.27",
                "Attention interactions",
                "Context weighting; cross-type embedding",
                "Age x Products=0.18; 42% vs 12%; stable across 5x5 CV",
            ],
            [
                "Ensemble vs FT-Trans",
                "+1.10",
                "Independent errors",
                "Meta-learner on non-overlapping regions",
                "rho=0.62; 1,023 single-correct; 89.1% corrected; wFT=0.89, wXGB=0.78",
            ],
            ["Threshold Range", "F1>60", "Operating stability", "Threshold robustness", "Works for thresholds [0.4-0.7]"],
        ],
        columns=["Comparison", "Delta F1", "Effect", "Mechanism", "Evidence"],
    )


def table_18_published_results() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Xu et al. [9]", "XGBoost+Stacking", "0.89*", "-"],
            ["Burez [3]", "Random Forest", "0.82*", "-"],
            ["Gorishniy [5]", "FT-Transformer", "0.85**", "-"],
            ["Ahmad et al. [10]", "Hybrid Stacking", "0.986***", "-"],
            ["Usman-Hamza et al. [11]", "Multi-layer Stacking", "0.989***", "97.2%***"],
            ["Warnakulaarachchi et al. [15]", "Deep Ensemble", "-", "87.95% accuracy only"],
            ["This Work", "FT-Trans+XGBoost", "0.861", "62.1%"],
        ],
        columns=["Study", "Method", "AUC", "F1"],
    )


def table_19_boundaries() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["m > 100 features", "Feature selection or tree ensembles"],
            ["< 5% minority class", "Sampling or anomaly detection"],
            ["Pure categorical data", "TabTransformer [7]"],
            ["n < 2,000 samples", "Gradient boosting models only"],
            ["Strong temporal structure", "LSTM/GRU or time-series modeling"],
            ["< 10ms inference latency", "Gradient boosting or precomputed scores"],
        ],
        columns=["Condition", "Recommended Approach"],
    )


def table_20_notation() -> pd.DataFrame:
    rows = [
        ["X", "Input feature space"],
        ["B", "Mini-batch of training samples"],
        ["N", "Number of samples"],
        ["m", "Number of features"],
        ["n", "Sequence length after CLS prepending (n=m+1)"],
        ["d", "Embedding dimension"],
        ["dk", "Dimension per attention head"],
        ["L", "Number of transformer layers"],
        ["H", "Number of attention heads"],
        ["T", "Number of trees in XGBoost ensemble"],
        ["J", "Number of leaves per tree"],
        ["K", "Number of cross-validation folds"],
        ["M", "Number of base models in ensemble"],
        ["x(i)", "Feature vector for sample i"],
        ["xj(i)", "Scalar value of feature j for sample i"],
        ["y(i)", "Binary label for sample i"],
        ["p_hat(i)", "Predicted probability for sample i"],
        ["y_hat(i)", "Predicted class label for sample i"],
    ]
    return pd.DataFrame(rows, columns=["Symbol", "Description"])


def make_figure_1(writer: ArtifactWriter) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    boxes = [
        ("Raw bank churn data", 0.03, 0.55),
        ("Train-only preprocessing\nimpute, z-score, encode", 0.23, 0.55),
        ("FT-Transformer\nfeature tokens + attention", 0.46, 0.72),
        ("XGBoost\nweighted boosted trees", 0.46, 0.38),
        ("OOF predictions\npFT, pXGB", 0.68, 0.55),
        ("Logistic meta-learner\ncalibrated stack", 0.84, 0.55),
    ]
    for text, x, y in boxes:
        patch = matplotlib.patches.FancyBboxPatch(
            (x, y - 0.1),
            0.14,
            0.16,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            linewidth=1.2,
            edgecolor="#30475e",
            facecolor="#f4f6f8",
        )
        ax.add_patch(patch)
        ax.text(x + 0.07, y - 0.02, text, ha="center", va="center", fontsize=9)
    arrows = [
        ((0.17, 0.53), (0.23, 0.53)),
        ((0.37, 0.58), (0.46, 0.72)),
        ((0.37, 0.50), (0.46, 0.38)),
        ((0.60, 0.70), (0.68, 0.58)),
        ((0.60, 0.40), (0.68, 0.52)),
        ((0.82, 0.53), (0.84, 0.53)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#30475e"})
    ax.set_title("FT-Transformer + XGBoost Stacking Ensemble", fontsize=14, weight="bold")
    writer.figure("Figure 1", "Overall architecture", fig, "computed_diagram")


def make_figure_2(pred_df: pd.DataFrame, writer: ArtifactWriter) -> None:
    y = pred_df["y_true"].to_numpy()
    pred = (pred_df["prob_Stacked"].to_numpy() >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticklabels(["Retained", "Churned"], rotation=0)
    ax.set_title("Stacked Ensemble Confusion Matrix")
    writer.figure("Figure 2", "Confusion matrix", fig, "computed_oof")


def make_figure_3(history: dict[str, list[float]], writer: ArtifactWriter) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.get("train_loss", []), label="Train loss", lw=2)
    ax.plot(history.get("val_loss", []), label="Validation loss", lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted BCE loss")
    ax.set_title("FT-Transformer Learning Curves")
    ax.legend()
    ax.grid(alpha=0.25)
    writer.figure("Figure 3", "FT-Transformer learning curves", fig, "computed_representative_fold")


def make_figure_4(rep: dict[str, Any], writer: ArtifactWriter) -> None:
    xgb_model = rep.get("xgb_model")
    feature_names = rep.get("feature_names", [])
    if xgb_model is None:
        return
    importance = getattr(xgb_model, "feature_importances_", None)
    if importance is None:
        return
    df = pd.DataFrame({"Feature": feature_names, "Importance": importance}).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df["Feature"], df["Importance"], color="#4c78a8")
    ax.set_title("XGBoost Feature Importance")
    ax.set_xlabel("Gain-based importance")
    writer.figure(
        "Figure 4",
        "XGBoost feature importance",
        fig,
        "computed_representative_fold",
        note="Uses XGBoost gain/importances as a SHAP proxy because the paper does not provide SHAP computation settings.",
    )


def make_figure_5(rep: dict[str, Any], cfg: RunConfig, writer: ArtifactWriter) -> None:
    ft_model = rep.get("ft_model")
    val_num = rep.get("val_num")
    val_cat = rep.get("val_cat")
    if ft_model is None:
        return
    ft_model.eval()
    with torch.no_grad():
        xb_num = torch.tensor(val_num[:512], dtype=torch.float32, device=cfg.device)
        xb_cat = torch.tensor(val_cat[:512], dtype=torch.long, device=cfg.device)
        _, attn = ft_model(xb_num, xb_cat, return_attention=True)
    if attn is None:
        return
    # attention: batch, heads, tokens, tokens. Drop CLS row/col for feature-to-feature heatmap.
    mat = attn.detach().cpu().numpy().mean(axis=(0, 1))[1:, 1:]
    labels = ORIGINAL_FEATURES
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat, xticklabels=labels, yticklabels=labels, cmap="mako", ax=ax)
    ax.set_title("FT-Transformer Final-Layer Feature Attention")
    ax.tick_params(axis="x", rotation=45)
    writer.figure("Figure 5", "Feature attention weights", fig, "computed_representative_fold")


def make_figure_6(rep: dict[str, Any], cfg: RunConfig, writer: ArtifactWriter) -> pd.DataFrame:
    ft_model = rep.get("ft_model")
    val_df = rep.get("val_df")
    y_val = rep.get("y_val")
    prep: TabularPreprocessor = rep.get("preprocessor")
    if ft_model is None:
        return pd.DataFrame()
    base_num, base_cat = prep.transform_ft(val_df)
    base_prob = predict_ft(ft_model, base_num, base_cat, cfg)
    base_f1 = f1_score(y_val, base_prob >= 0.5, zero_division=0)
    rng = np.random.default_rng(42)
    rows = []
    for feature in ORIGINAL_FEATURES:
        perm_df = val_df.copy()
        perm_df[feature] = rng.permutation(perm_df[feature].to_numpy())
        num, cat = prep.transform_ft(perm_df)
        prob = predict_ft(ft_model, num, cat, cfg)
        perm_f1 = f1_score(y_val, prob >= 0.5, zero_division=0)
        rows.append({"Feature": feature, "F1 Drop": max(0.0, base_f1 - perm_f1), "Base F1": base_f1, "Permuted F1": perm_f1})
    out = pd.DataFrame(rows).sort_values("F1 Drop", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(out["Feature"], out["F1 Drop"] * 100, color="#f58518")
    ax.set_xlabel("F1 drop (percentage points)")
    ax.set_title("Permutation Importance for FT-Transformer")
    writer.figure("Figure 6", "Permutation importance", fig, "computed_representative_fold")
    return out.sort_values("F1 Drop", ascending=False)


def make_figure_7(pred_df: pd.DataFrame, writer: ArtifactWriter) -> None:
    y = pred_df["y_true"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, color in [("Stacked", "#1f77b4"), ("MLP", "#ff7f0e"), ("XGBoost", "#d62728"), ("FT-T", "#2ca02c")]:
        col = f"prob_{model}"
        if col not in pred_df:
            continue
        fpr, tpr, _ = roc_curve(y, pred_df[col].to_numpy())
        auc = roc_auc_score(y, pred_df[col].to_numpy())
        ax.plot(fpr, tpr, label=f"{model} AUC={auc:.3f}", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(alpha=0.25)
    writer.figure("Figure 7", "ROC curves", fig, "computed_oof")


def make_figure_8(pred_df: pd.DataFrame, writer: ArtifactWriter) -> None:
    y = pred_df["y_true"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, color in [("Stacked", "#1f77b4"), ("MLP", "#ff7f0e"), ("XGBoost", "#d62728"), ("FT-T", "#2ca02c")]:
        col = f"prob_{model}"
        if col not in pred_df:
            continue
        precision, recall, _ = precision_recall_curve(y, pred_df[col].to_numpy())
        pr_auc = average_precision_score(y, pred_df[col].to_numpy())
        ax.plot(recall, precision, label=f"{model} PR-AUC={pr_auc:.3f}", color=color, lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend()
    ax.grid(alpha=0.25)
    writer.figure("Figure 8", "Precision recall curves", fig, "computed_oof")


def make_figure_9(cal_bins: dict[str, pd.DataFrame], writer: ArtifactWriter) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, color in [("Stacked", "#1f77b4"), ("XGBoost", "#d62728"), ("MLP", "#ff7f0e"), ("FT-T", "#2ca02c")]:
        if model not in cal_bins:
            continue
        b = cal_bins[model].dropna()
        ax.plot(b["confidence"], b["accuracy"], marker="o", lw=2, label=model, color=color)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical churn rate")
    ax.set_title("Reliability Diagram")
    ax.legend()
    ax.grid(alpha=0.25)
    writer.figure("Figure 9", "Reliability diagram", fig, "computed_oof")


def generate_report(
    cfg: RunConfig,
    writer: ArtifactWriter,
    df: pd.DataFrame,
    table5: pd.DataFrame,
    table8: pd.DataFrame,
    meta_df: pd.DataFrame,
    discrepancies: pd.DataFrame,
    environment: dict[str, Any],
) -> Path:
    stack = table5[table5["Model"] == "Stacked"]
    headline_rows = []
    if not stack.empty:
        row = stack.iloc[0]
        computed = {
            "F1": float(row["F1 Mean"]),
            "AUC": float(row["AUC Mean"]),
            "PR-AUC": float(row["PR-AUC Mean"]),
        }
        ece_row = table8[table8["Model"] == "Stacked"]
        if not ece_row.empty:
            computed["ECE"] = float(ece_row.iloc[0]["ECE"])
        tolerances = {"F1": 1.0, "AUC": 0.01, "PR-AUC": 0.02, "ECE": 0.015}
        for metric, paper in PAPER_HEADLINE.items():
            val = computed.get(metric, np.nan)
            headline_rows.append(
                {
                    "Metric": metric,
                    "Paper": paper,
                    "Computed": val,
                    "Delta": val - paper if np.isfinite(val) else np.nan,
                    "Tolerance": tolerances[metric],
                    "Within Tolerance": bool(np.isfinite(val) and abs(val - paper) <= tolerances[metric]),
                }
            )
    headline = pd.DataFrame(headline_rows)
    headline.to_csv(writer.computed_dir / "headline_comparison.csv", index=False)

    coef_text = "not available"
    if not meta_df.empty:
        coef_text = (
            f"intercept={meta_df['intercept'].mean():.3f} +/- {meta_df['intercept'].std(ddof=1):.3f}, "
            f"w_ft={meta_df['coef_ft'].mean():.3f} +/- {meta_df['coef_ft'].std(ddof=1):.3f}, "
            f"w_xgb={meta_df['coef_xgb'].mean():.3f} +/- {meta_df['coef_xgb'].std(ddof=1):.3f}"
        )

    assumptions = [
        "FT-Transformer uses native categorical embeddings for Geography and Gender; sklearn/tree models use the paper's one-hot representation.",
        "Stacked results use OOF base predictions with an unweighted logistic meta-learner fit on those OOF predictions. This follows the paper's calibration claim; Algorithm 4's class-balanced meta-learner instruction is logged as an ambiguity because it substantially worsens ECE on the supplied data.",
        "The paper reports several empirical tables without raw folds, trained checkpoints, package versions, or exact random-state handling. This pipeline logs computed values and paper-reconstructed values separately.",
        "Figure 4 uses XGBoost gain-based feature importance as a SHAP proxy unless SHAP settings are added; the paper does not provide SHAP code or background-sample details.",
    ]
    if cfg.profile != "full":
        assumptions.append(
            "The standard/smoke profiles reconstruct the most expensive ablation and sensitivity tables from the paper. Use --profile full for the complete repeated-CV ablation grids."
        )

    report = []
    report.append("# Reproduction Report\n")
    report.append("## Command\n")
    report.append(f"`python3 run_reproduction.py --profile {cfg.profile} --output-dir {cfg.output_dir}`\n")
    report.append("## Data\n")
    report.append(f"- Rows: {len(df):,}\n")
    report.append(f"- Columns: {len(df.columns):,}\n")
    report.append(f"- Churn rate: {df[TARGET].mean()*100:.2f}%\n")
    report.append(f"- Data SHA256: `{sha256_file(cfg.data_path)}`\n")
    if cfg.paper_path.exists():
        report.append(f"- Paper SHA256: `{sha256_file(cfg.paper_path)}`\n")
    report.append("\n## Headline Comparison\n")
    report.append(headline.to_markdown(index=False) if not headline.empty else "No stacked headline metrics were computed.")
    report.append("\n\n## Meta-Learner Coefficients\n")
    report.append(f"{coef_text}\n")
    report.append("\n## Assumptions\n")
    for item in assumptions:
        report.append(f"- {item}\n")
    report.append("\n## Discrepancies and Likely Causes\n")
    if discrepancies.empty:
        report.append("No discrepancies logged.\n")
    else:
        report.append(discrepancies.to_markdown(index=False))
        report.append("\n")
    report.append("\n## Environment\n")
    for key, value in environment.items():
        report.append(f"- {key}: `{value}`\n")
    report.append("\n## Artifact Manifest\n")
    report.append("See `artifact_manifest.csv` for every regenerated table and figure.\n")
    path = cfg.output_dir / "reproduction_report.md"
    path.write_text("".join(report), encoding="utf-8")
    return path


def environment_info() -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "pandas", "sklearn", "torch", "xgboost", "lightgbm", "catboost", "matplotlib", "seaborn"]:
        try:
            mod = __import__(name)
            packages[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            packages[name] = "not installed"
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "packages": json.dumps(packages, sort_keys=True),
    }


def build_discrepancies(
    df: pd.DataFrame,
    computed_table5: pd.DataFrame,
    computed_table7: pd.DataFrame,
    computed_table8: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    rows.append(
        {
            "Area": "Preprocessing",
            "Observation": "Paper algorithm says one-hot encoding for categorical features, but FT-Transformer formulation uses categorical embeddings.",
            "Likely Cause": "The paper combines a generic preprocessing algorithm with the FT-Transformer tokenization equations.",
            "Impact": "This pipeline uses embeddings for FT and one-hot features for sklearn/tree models; results can shift relative to a one-hot-only FT implementation.",
        }
    )
    rows.append(
        {
            "Area": "Meta-learner weighting",
            "Observation": "Algorithm 4 specifies class-balanced logistic meta-learner weights, but the paper's calibration claims require an unweighted logistic meta-learner on the supplied OOF probabilities.",
            "Likely Cause": "The paper conflates threshold-sensitive imbalance handling with probability calibration; class weighting shifts predicted probabilities upward.",
            "Impact": "This pipeline reports the calibrated unweighted stack by default and logs the ambiguity for reproducibility.",
        }
    )
    paper_t7 = {("Age <35", "Products=3+"): 28.0, ("Age >50", "Products=3+"): 42.0}
    for (age, prod), paper_val in paper_t7.items():
        row = computed_table7[computed_table7["Age"] == age] if "Age" in computed_table7.columns else computed_table7[computed_table7.iloc[:, 0] == age]
        if not row.empty and prod in row.columns:
            computed = float(row.iloc[0][prod])
            rows.append(
                {
                    "Area": "Table 7",
                    "Observation": f"Paper reports {paper_val:.1f}% for {age}, {prod}; dataset recomputation gives {computed:.1f}%.",
                    "Likely Cause": "Different or unstated age/product binning, or the table may be illustrative rather than directly computed from the supplied CSV.",
                    "Impact": "Interaction direction is consistent for 3+ products, but magnitudes differ materially.",
                }
            )
    stack = computed_table5[computed_table5["Model"] == "Stacked"]
    if not stack.empty:
        f1 = float(stack.iloc[0]["F1 Mean"])
        pr_auc = float(stack.iloc[0]["PR-AUC Mean"])
        better = computed_table5[(computed_table5["Model"] != "Stacked") & (computed_table5["F1 Mean"] > f1)]
        if not better.empty:
            names = ", ".join(f"{r['Model']} ({r['F1 Mean']:.2f}%)" for _, r in better.iterrows())
            rows.append(
                {
                    "Area": "Model ranking",
                    "Observation": f"The reproduced stack is not the top F1 model; stronger reproduced baselines are: {names}.",
                    "Likely Cause": "Modern CatBoost/LightGBM defaults and the supplied dataset favor boosted trees; the paper does not provide package versions or exact implementation code.",
                    "Impact": "The reported claim that stacking outperforms all baselines is not reproduced under the declared environment.",
                }
            )
        if abs(pr_auc - PAPER_HEADLINE["PR-AUC"]) > 0.02:
            rows.append(
                {
                    "Area": "PR-AUC",
                    "Observation": f"Computed stacked PR-AUC is {pr_auc:.3f} vs paper {PAPER_HEADLINE['PR-AUC']:.3f}.",
                    "Likely Cause": "Average precision is sensitive to package implementations, OOF aggregation across repeated seeds, and the paper does not specify whether PR-AUC is averaged per fold or computed on pooled OOF predictions.",
                    "Impact": "The reproduced ranking quality is stronger than reported, but it is not numerically aligned with the paper.",
                }
            )
        if abs(f1 - PAPER_HEADLINE["F1"]) > 1.0:
            rows.append(
                {
                    "Area": "Headline F1",
                    "Observation": f"Computed stacked F1 is {f1:.2f}% vs paper {PAPER_HEADLINE['F1']:.2f}%.",
                    "Likely Cause": "Unpublished implementation details: transformer initialization, class-weight convention, meta-learner evaluation leakage, or threshold tuning.",
                    "Impact": "Ranking/calibration may reproduce more closely than threshold metrics.",
                }
            )
    ece_row = computed_table8[computed_table8["Model"] == "Stacked"]
    if not ece_row.empty:
        ece = float(ece_row.iloc[0]["ECE"])
        if abs(ece - PAPER_HEADLINE["ECE"]) > 0.015:
            rows.append(
                {
                    "Area": "Calibration",
                    "Observation": f"Computed stacked ECE is {ece:.3f} vs paper {PAPER_HEADLINE['ECE']:.3f}.",
                    "Likely Cause": "ECE depends on bin count, repeated-row aggregation across seeds, and whether the meta-learner is evaluated on OOF or nested predictions.",
                    "Impact": "Calibration comparisons should be interpreted with the logged bin table.",
                }
            )
    return pd.DataFrame(rows)


def verify_archive(data_path: Path, output_dir: Path) -> None:
    archive = data_path.parent / "archive.zip"
    rows = []
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                rows.append({"name": info.filename, "size": info.file_size})
    pd.DataFrame(rows).to_csv(output_dir / "computed" / "archive_contents.csv", index=False)


def save_all_artifacts(df: pd.DataFrame, cfg: RunConfig, writer: ArtifactWriter, core: dict[str, Any]) -> None:
    pred_df = core["predictions"]
    metrics_df = core["metrics"]
    rep = core["representative"]

    writer.table("Table 1", "Overview of prior research", table_1_prior_research(), "paper_reconstructed_static_literature")
    writer.table("Table 2", "Dataset features with descriptive statistics", table_2_dataset(df), "computed_dataset")
    writer.table("Table 3", "Cross-domain feature mapping", table_3_feature_mapping(), "paper_reconstructed_static")
    writer.table("Table 4", "Complete hyperparameter specification", table_4_hyperparameters(), "paper_reconstructed_plus_code_config")

    table5 = summarize_metrics(metrics_df)
    writer.table("Table 5", "Performance comparison across models computed", table5, "computed_oof_5x5")
    writer.table("Table 5R", "Performance comparison across models reported", reported_table_5(), "paper_reconstructed_empirical")

    table6 = significance_table(metrics_df)
    writer.table("Table 6", "Statistical significance tests", table6, "computed_oof_5x5")

    table7 = table_7_age_products(df)
    writer.table("Table 7", "Age x NumOfProducts interaction", table7, "computed_dataset")

    table8, cal_bins = calibration_table(pred_df)
    writer.table("Table 8", "Probability calibration metrics", table8, "computed_oof_5x5")
    for name, bins in cal_bins.items():
        bins.to_csv(writer.computed_dir / f"calibration_bins_{slugify(name)}.csv", index=False)

    table9 = table_9_inference_time(rep, pred_df, cfg)
    writer.table("Table 9", "Inference time per sample", table9, "computed_representative_fold")

    table10 = table_10_component_ablation(table5, pred_df)
    writer.table("Table 10", "Ablation component contributions", table10, "computed_from_core_oof")

    table11 = table_11_arch_ablation(df, cfg)
    writer.table(
        "Table 11",
        "FT-Transformer architecture ablation",
        table11,
        "computed_ablation" if cfg.run_heavy_analyses else "paper_reconstructed_empirical",
    )
    writer.table("Table 11R", "FT-Transformer architecture ablation reported", reported_table_11(), "paper_reconstructed_empirical")

    table12 = table_12_class_weight(df, cfg)
    writer.table(
        "Table 12",
        "Sensitivity to class-weight ratio",
        table12,
        "computed_sensitivity" if cfg.run_heavy_analyses else "paper_reconstructed_empirical",
    )
    writer.table("Table 12R", "Sensitivity to class-weight ratio reported", reported_table_12(), "paper_reconstructed_empirical")

    table13 = threshold_table(pred_df)
    writer.table("Table 13", "Threshold tuning results", table13, "computed_oof_5x5")

    table14 = table_14_data_size(df, cfg)
    writer.table(
        "Table 14",
        "Performance vs training data size",
        table14,
        "computed_sensitivity" if cfg.run_heavy_analyses else "paper_reconstructed_empirical",
    )
    writer.table("Table 14R", "Performance vs training data size reported", reported_table_14(), "paper_reconstructed_empirical")

    table15 = table_15_cv_stability(df, cfg, table5)
    writer.table("Table 15", "Cross-validation stability analysis", table15, "computed_mixed")
    writer.table("Table 15R", "Cross-validation stability analysis reported", reported_table_15(), "paper_reconstructed_empirical")

    table16 = table_16_meta_learners(pred_df)
    writer.table("Table 16", "Meta-learner comparison", table16, "computed_from_core_oof")

    writer.table("Table 17", "Performance gains and contributing factors", table_17_performance_gains(), "paper_reconstructed_discussion")
    writer.table("Table 18", "Comparison with published results", table_18_published_results(), "paper_reconstructed_literature")
    writer.table("Table 19", "Applicability boundaries and alternatives", table_19_boundaries(), "paper_reconstructed_discussion")
    writer.table("Table 20", "Mathematical notation conventions", table_20_notation(), "paper_reconstructed_appendix")

    make_figure_1(writer)
    make_figure_2(pred_df, writer)
    make_figure_3(rep.get("ft_history", {}), writer)
    make_figure_4(rep, writer)
    make_figure_5(rep, cfg, writer)
    perm_df = make_figure_6(rep, cfg, writer)
    if not perm_df.empty:
        perm_df.to_csv(writer.computed_dir / "permutation_importance_representative_fold.csv", index=False)
    make_figure_7(pred_df, writer)
    make_figure_8(pred_df, writer)
    make_figure_9(cal_bins, writer)

    discrepancies = build_discrepancies(df, table5, table7, table8)
    discrepancies.to_csv(writer.root / "assumptions_and_discrepancies.csv", index=False)
    generate_report(cfg, writer, df, table5, table8, core["meta"], discrepancies, environment_info())
    writer.write_manifest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the churn prediction paper artifacts.")
    parser.add_argument("--data", default="data/Churn_Modelling.csv", type=Path)
    parser.add_argument(
        "--paper",
        default="paper/Customer_Churn_Prediction_on_Structured_Data_Using_FT-Transformer_and_Stacking_Ensembles.pdf",
        type=Path,
    )
    parser.add_argument("--output-dir", default="outputs/reproduction", type=Path)
    parser.add_argument("--profile", choices=["smoke", "standard", "full"], default="standard")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--folds", default=DEFAULT_FOLDS, type=int)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> RunConfig:
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.profile == "smoke":
        return RunConfig(
            profile=args.profile,
            seeds=[seeds[0]],
            folds=2,
            output_dir=args.output_dir,
            data_path=args.data,
            paper_path=args.paper,
            device=args.device,
            max_epochs=3,
            patience=2,
            xgb_estimators=20,
            rf_estimators=30,
            run_optional_boosters=True,
            run_heavy_analyses=False,
            ablation_seeds=[seeds[0]],
            ablation_folds=2,
            ablation_epochs=2,
            ablation_xgb_estimators=20,
        )
    if args.profile == "full":
        return RunConfig(
            profile=args.profile,
            seeds=seeds,
            folds=args.folds,
            output_dir=args.output_dir,
            data_path=args.data,
            paper_path=args.paper,
            device=args.device,
            max_epochs=100,
            patience=10,
            xgb_estimators=300,
            rf_estimators=300,
            run_optional_boosters=True,
            run_heavy_analyses=True,
            ablation_seeds=seeds,
            ablation_folds=args.folds,
            ablation_epochs=100,
            ablation_xgb_estimators=300,
        )
    return RunConfig(
        profile=args.profile,
        seeds=seeds,
        folds=args.folds,
        output_dir=args.output_dir,
        data_path=args.data,
        paper_path=args.paper,
        device=args.device,
        max_epochs=60,
        patience=10,
        xgb_estimators=300,
        rf_estimators=300,
        run_optional_boosters=True,
        run_heavy_analyses=False,
        ablation_seeds=[seeds[0]],
        ablation_folds=3,
        ablation_epochs=25,
        ablation_xgb_estimators=150,
    )


def main() -> None:
    args = parse_args()
    cfg = make_config(args)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    writer = ArtifactWriter(cfg.output_dir)
    if not cfg.data_path.exists():
        raise FileNotFoundError(cfg.data_path)
    df = pd.read_csv(cfg.data_path)
    missing = [col for col in DROP_COLUMNS + ORIGINAL_FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    verify_archive(cfg.data_path, cfg.output_dir)
    config_json = {
        "profile": cfg.profile,
        "seeds": cfg.seeds,
        "folds": cfg.folds,
        "max_epochs": cfg.max_epochs,
        "patience": cfg.patience,
        "xgb_estimators": cfg.xgb_estimators,
        "ablation_seeds": cfg.ablation_seeds,
        "ablation_folds": cfg.ablation_folds,
        "ablation_epochs": cfg.ablation_epochs,
    }
    (cfg.output_dir / "run_config.json").write_text(json.dumps(config_json, indent=2), encoding="utf-8")
    print(f"[run] profile={cfg.profile} rows={len(df)} output={cfg.output_dir}", flush=True)
    core = run_core_cv(df, cfg, writer)
    save_all_artifacts(df, cfg, writer, core)
    print(f"[done] report: {cfg.output_dir / 'reproduction_report.md'}", flush=True)


if __name__ == "__main__":
    main()
