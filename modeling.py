from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

@dataclass
class TrainedModels:
    clf_escalation: LogisticRegression
    clf_long_resolution: LogisticRegression
    clf_reopen: LogisticRegression
    long_resolution_threshold_75: float
    hashing_n_features: int = 2**18

def _build_sparse_matrix(df: pd.DataFrame, hashing_n_features: int = 2**18):
    """
    Memory-safe text features + numeric features, inspired by your notebook's HashingVectorizer usage.
    """
    hv = HashingVectorizer(
        n_features=hashing_n_features,
        alternate_sign=False,
        norm=None
    )
    # If content isn't available in the minimal feature table, we fall back to empty strings
    text = df.get("content", pd.Series([""] * len(df))).astype(str).values
    X_text = hv.transform(text)

    # numeric features (the early-window features)
    num_cols = [
        "time_to_first_response_hours",
        "num_events_window",
        "num_comments_window",
        "num_unique_users_window",
        "initial_text_length",
        "time_since_last_comment_hours",
    ]
    X_num = df[num_cols].copy()

    # impute
    for c in ["time_to_first_response_hours", "time_since_last_comment_hours"]:
        if c in X_num.columns:
            if X_num[c].isna().any():
                X_num[c] = X_num[c].fillna(X_num[c].max())

    X_num = X_num.fillna(0.0).astype(float).values
    return hstack([X_text, X_num])

def train_models(df_train: pd.DataFrame) -> TrainedModels:
    # compute long-resolution 75th percentile on rows with resolution_hours
    df_resolved = df_train.dropna(subset=["resolution_hours"]).copy()
    thr75 = float(np.percentile(df_resolved["resolution_hours"].values, 75)) if len(df_resolved) else 0.0
    df_train = df_train.copy()
    df_train["y_long_resolution"] = ((df_train["resolution_hours"] > thr75).astype(int)).where(df_train["resolution_hours"].notna(), np.nan)

    X = _build_sparse_matrix(df_train)

    # Targets
    # (1) escalation is always derivable from users_all heuristic
    y_es = df_train["y_escalation"].astype(int).values
    clf_es = LogisticRegression(max_iter=200, n_jobs=-1)
    clf_es.fit(X, y_es)

    # (2) long-resolution: only rows with label
    df_lr = df_train.dropna(subset=["y_long_resolution"]).copy()
    X_lr = _build_sparse_matrix(df_lr)
    y_lr = df_lr["y_long_resolution"].astype(int).values
    clf_lr = LogisticRegression(max_iter=200, n_jobs=-1)
    clf_lr.fit(X_lr, y_lr)

    # (3) reopen label
    y_ro = df_train["y_reopen"].astype(int).values
    clf_ro = LogisticRegression(max_iter=200, n_jobs=-1)
    clf_ro.fit(X, y_ro)

    return TrainedModels(
        clf_escalation=clf_es,
        clf_long_resolution=clf_lr,
        clf_reopen=clf_ro,
        long_resolution_threshold_75=thr75,
    )

def score(df: pd.DataFrame, models: TrainedModels) -> pd.DataFrame:
    X = _build_sparse_matrix(df, hashing_n_features=models.hashing_n_features)

    p_es = models.clf_escalation.predict_proba(X)[:, 1]
    p_ro = models.clf_reopen.predict_proba(X)[:, 1]

    # long-resolution needs same threshold-derived labeling schema; scoring works for all rows
    p_lr = models.clf_long_resolution.predict_proba(X)[:, 1]

    out = df.copy()
    out["p_escalation"] = p_es
    out["p_long_resolution"] = p_lr
    out["p_reopen"] = p_ro
    return out
