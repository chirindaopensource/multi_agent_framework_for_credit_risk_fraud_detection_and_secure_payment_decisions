"""
Learnability check for the synthetic tables.

Fits the study's logistic-regression and XGBoost baselines on the
synthetic data with a light reconstruction of the preprocessing the
specification pre-registers (stratified 80/20 split with seed 42, 10 %
validation fold carved from train, median imputation, a ``MISSING``
level, one-hot encoding for at most 100 levels, frequency encoding
above that, standard scaling for the linear model). It reports
ROC-AUC and average precision next to the paper's targets so the
generator's signal strength can be calibrated and audited.

This is a calibration aid for the synthetic data only. It is not the
reproduction pipeline and its numbers are not reproduction results.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from lightgbm import early_stopping as lgb_early_stopping
from xgboost import DMatrix, XGBClassifier

LOGGER: logging.Logger = logging.getLogger("tfd_synthetic.learn")


def _freq_key(series: pd.Series) -> pd.Series:
    """
    String key for frequency encoding with nulls as their own level.

    Parameters
    ----------
    series : pandas.Series
        Raw column.

    Returns
    -------
    pandas.Series
        object Series where nulls read ``"MISSING"``.
    """
    obj = series.astype(object)
    return obj.where(obj.notna(), "MISSING").astype(str).astype(object)


def _design(train: pd.DataFrame, others: List[pd.DataFrame],
            drop: List[str], high_card: List[str]
            ) -> Tuple[np.ndarray, List[np.ndarray], List[str]]:
    """
    Build train-fitted numeric design matrices.

    Parameters
    ----------
    train : pandas.DataFrame
        Training rows (features only plus columns named in ``drop``).
    others : list of pandas.DataFrame
        Validation and test rows with the same columns.
    drop : list of str
        Key and label columns to exclude.
    high_card : list of str
        Columns to frequency-encode regardless of dtype.

    Returns
    -------
    x_train : numpy.ndarray
        float32 training design.
    x_others : list of numpy.ndarray
        float32 designs for ``others``.
    names : list of str
        Column names of the design.
    """
    # Feature audit as pre-registered: drop > 95 % missing (train only).
    feats = [c for c in train.columns if c not in drop
             and train[c].isna().mean() <= 0.95]
    blocks_tr: List[np.ndarray] = []
    blocks_ot: List[List[np.ndarray]] = [[] for _ in others]
    names: List[str] = []
    for c in feats:
        s_tr = train[c]
        if c in high_card:
            key_tr = _freq_key(s_tr)
            freq = key_tr.value_counts(normalize=True)
            blocks_tr.append(key_tr.map(freq).to_numpy(np.float32)[:, None])
            for i, o in enumerate(others):
                blocks_ot[i].append(_freq_key(o[c]).map(freq).fillna(0.0)
                                    .to_numpy(np.float32)[:, None])
            names.append(f"{c}__freq")
        elif not pd.api.types.is_numeric_dtype(s_tr):
            lv_tr = s_tr.astype(object).fillna("MISSING")
            levels = sorted(lv_tr.unique().tolist())
            cat = pd.CategoricalDtype(levels)
            d_tr = pd.get_dummies(lv_tr.astype(cat), dtype=np.float32)
            blocks_tr.append(d_tr.to_numpy())
            for i, o in enumerate(others):
                d_o = pd.get_dummies(o[c].astype(object).fillna("MISSING").astype(cat),
                                     dtype=np.float32)
                blocks_ot[i].append(d_o.to_numpy())
            names += [f"{c}_{lv}" for lv in levels]
        else:
            med = float(np.nanmedian(s_tr.to_numpy(np.float64)))
            med = 0.0 if not np.isfinite(med) else med
            blocks_tr.append(s_tr.fillna(med).to_numpy(np.float32)[:, None])
            for i, o in enumerate(others):
                blocks_ot[i].append(o[c].fillna(med).to_numpy(
                    np.float32)[:, None])
            names.append(c)
    x_tr = np.hstack(blocks_tr)
    x_ot = [np.hstack(b) for b in blocks_ot]
    return x_tr, x_ot, names


def evaluate(frame: pd.DataFrame, label: str, drop: List[str],
             high_card: List[str], seed: int = 42,
             subsample: Optional[int] = None,
             fit_lr: bool = True, fit_lgbm: bool = False,
             shap_rows: int = 0) -> Dict[str, object]:
    """
    Fit LR and XGBoost baselines and report test metrics.

    Parameters
    ----------
    frame : pandas.DataFrame
        Full table including key and label.
    label : str
        Label column.
    drop : list of str
        Key and label columns.
    high_card : list of str
        Frequency-encoded columns.
    seed : int, default 42
        Split and model seed.
    subsample : int, optional
        Stratified row subsample for fast calibration runs.
    fit_lr : bool, default True
        Also fit the logistic-regression baseline.
    fit_lgbm : bool, default False
        Also fit the study's LightGBM baseline (Task 18 parameters).
    shap_rows : int, default 0
        When positive, rank features by mean absolute TreeSHAP value
        of the XGBoost model over this many seeded test rows and
        return the top 20 as ``shap_top_20``.

    Returns
    -------
    dict
        ``xgb_roc_auc``, ``xgb_ap``, ``xgb_best_iteration`` and, when
        requested, ``lr_roc_auc``, ``lr_ap``; plus ``p`` and timings.
    """
    t0 = time.perf_counter()
    y_all = frame[label].to_numpy()
    idx = np.arange(len(frame))
    if subsample is not None and subsample < len(frame):
        idx, _ = train_test_split(idx, train_size=subsample, stratify=y_all,
                                  random_state=seed)
    tr_pool, te = train_test_split(idx, test_size=0.20,
                                   stratify=y_all[idx], random_state=seed)
    tr, va = train_test_split(tr_pool, test_size=0.10,
                              stratify=y_all[tr_pool], random_state=seed)
    x_tr, (x_va, x_te), names = _design(
        frame.iloc[tr], [frame.iloc[va], frame.iloc[te]], drop, high_card)
    y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
    out: Dict[str, float] = {"p": float(x_tr.shape[1])}
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    xgb = XGBClassifier(
        objective="binary:logistic", tree_method="hist", n_estimators=2000,
        learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=ratio,
        eval_metric="auc", early_stopping_rounds=50, n_jobs=4,
        random_state=seed)
    xgb.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    proba = xgb.predict_proba(
        x_te, iteration_range=(0, xgb.best_iteration + 1))[:, 1]
    out["xgb_roc_auc"] = float(roc_auc_score(y_te, proba))
    out["xgb_ap"] = float(average_precision_score(y_te, proba))
    out["xgb_best_iteration"] = float(xgb.best_iteration)
    if shap_rows > 0:
        # TreeSHAP (path-dependent) contributions from the booster;
        # the last column is the bias term and is dropped.
        pick = np.random.default_rng(seed).choice(
            len(x_te), size=min(shap_rows, len(x_te)), replace=False)
        contrib = xgb.get_booster().predict(
            DMatrix(x_te[np.sort(pick)]), pred_contribs=True,
            iteration_range=(0, xgb.best_iteration + 1))[:, :-1]
        mean_abs = np.abs(contrib).mean(axis=0)
        order = np.argsort(-mean_abs, kind="stable")[:20]
        out["shap_top_20"] = [names[i] for i in order]
        out["shap_mean_abs_top_20"] = [round(float(mean_abs[i]), 5)
                                       for i in order]
    if fit_lgbm:
        lgbm = LGBMClassifier(
            boosting_type="gbdt", num_leaves=64, learning_rate=0.05,
            max_bin=255, min_child_samples=20, colsample_bytree=0.8,
            subsample=0.8, subsample_freq=1, reg_lambda=1.0,
            is_unbalance=True, n_estimators=2000, n_jobs=4,
            random_state=seed, deterministic=True, force_col_wise=True,
            metric="auc", verbose=-1)
        lgbm.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="auc",
                 callbacks=[lgb_early_stopping(50, first_metric_only=True,
                                               verbose=False)])
        p_gb = lgbm.predict_proba(
            x_te, num_iteration=lgbm.best_iteration_)[:, 1]
        out["lgbm_roc_auc"] = float(roc_auc_score(y_te, p_gb))
        out["lgbm_ap"] = float(average_precision_score(y_te, p_gb))
    if fit_lr:
        scaler = StandardScaler().fit(x_tr)
        lr = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000,
                                class_weight="balanced", random_state=seed)
        lr.fit(scaler.transform(x_tr), y_tr)
        p_lr = lr.predict_proba(scaler.transform(x_te))[:, 1]
        out["lr_roc_auc"] = float(roc_auc_score(y_te, p_lr))
        out["lr_ap"] = float(average_precision_score(y_te, p_lr))
    out["seconds"] = time.perf_counter() - t0
    return out
