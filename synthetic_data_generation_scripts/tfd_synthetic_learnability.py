"""
Learnability check for the synthetic tables.

Fits the study's logistic-regression, XGBoost and (optionally) LightGBM
baselines on the synthetic data with a light reconstruction of the
preprocessing the specification pre-registers: a stratified 80/20
split with seed 42, a 10 % validation fold carved from the training
part, a train-only feature audit that drops columns more than 95 %
missing, median imputation of numeric columns, a ``MISSING`` level
for text columns, and standard scaling for the linear model.

Encoding is simpler than the pre-registered rule. Every text column
that is not named in ``high_card`` is one-hot encoded, whatever its
number of levels; only the columns named in ``high_card`` are
frequency-encoded (numeric or text). There is no 100-level cut-off.

The module reports ROC-AUC and average precision next to the paper's
targets so the generator's signal strength can be calibrated and
audited.

This is a calibration aid for the synthetic data only. It is not the
reproduction pipeline and its numbers are not reproduction results.
"""

# Postpone evaluation of annotations (no run-time cost for the hints).
from __future__ import annotations

# Module logger.
import logging
# Wall-clock timing of a call to ``evaluate``.
import time
# Generic typing constructs used in the signatures of this module.
from typing import Any, Dict, List, Optional, Tuple

# NumPy for the design matrices.
import numpy as np
# ``numpy.typing`` provides the parametrised ``NDArray`` annotation.
import numpy.typing as npt
# pandas for encoding the frames.
import pandas as pd
# The linear baseline.
from sklearn.linear_model import LogisticRegression
# The two reported metrics.
from sklearn.metrics import average_precision_score, roc_auc_score
# Stratified splitting.
from sklearn.model_selection import train_test_split
# Feature scaling for the linear baseline.
from sklearn.preprocessing import StandardScaler
# The LightGBM baseline.
from lightgbm import LGBMClassifier
# LightGBM's early-stopping callback.
from lightgbm import early_stopping as lgb_early_stopping
# The XGBoost baseline and its matrix type (for TreeSHAP).
from xgboost import DMatrix, XGBClassifier

# Module logger.
LOGGER: logging.Logger = logging.getLogger("tfd_synthetic.learn")

# Type alias: float32 design matrix (float32 halves the memory use).
Float32Array = npt.NDArray[np.float32]


def _freq_key(series: pd.Series) -> pd.Series:
    """
    Return a string key for frequency encoding, nulls as their own level.

    Parameters
    ----------
    series : pandas.Series
        Raw column.

    Returns
    -------
    pandas.Series
        object Series where nulls read ``"MISSING"``.
    """
    # View the column as Python objects.
    obj = series.astype(object)
    # Nulls become "MISSING"; every value becomes its string form.
    return obj.where(obj.notna(), "MISSING").astype(str).astype(object)


def _design(train: pd.DataFrame, others: List[pd.DataFrame],
            drop: List[str], high_card: List[str]
            ) -> Tuple[Float32Array, List[Float32Array], List[str]]:
    """
    Build train-fitted numeric design matrices.

    Every statistic (missing shares, levels, frequencies, medians) is
    computed on ``train`` only and then applied to ``others``.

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
    x_train : numpy.ndarray of float32
        Training design.
    x_others : list of numpy.ndarray of float32
        Designs for ``others``, in the same order.
    names : list of str
        Column names of the design.
    """
    # Feature audit as pre-registered: drop > 95 % missing (train only).
    feats = [c for c in train.columns if c not in drop
             and train[c].isna().mean() <= 0.95]
    # Training design blocks, one or more columns per feature.
    blocks_tr: List[Float32Array] = []
    # Design blocks of each frame in ``others``.
    blocks_ot: List[List[Float32Array]] = [[] for _ in others]
    # Names of the design columns.
    names: List[str] = []
    # Encode each retained feature.
    for c in feats:
        # Training values of the feature.
        s_tr = train[c]
        # Frequency encoding for the named high-cardinality columns.
        if c in high_card:
            # String keys with "MISSING" for nulls.
            key_tr = _freq_key(s_tr)
            # Training frequency of each key.
            freq = key_tr.value_counts(normalize=True)
            # Replace each training value by its frequency.
            blocks_tr.append(key_tr.map(freq).to_numpy(np.float32)[:, None])
            # Same mapping on the other frames.
            for i, o in enumerate(others):
                # Keys unseen in training get frequency 0.
                blocks_ot[i].append(_freq_key(o[c]).map(freq).fillna(0.0)
                                    .to_numpy(np.float32)[:, None])
            # One design column named "<feature>__freq".
            names.append(f"{c}__freq")
        # One-hot encoding for every other text column.
        elif not pd.api.types.is_numeric_dtype(s_tr):
            # Training levels with nulls as "MISSING".
            lv_tr = s_tr.astype(object).fillna("MISSING")
            # Sorted training levels.
            levels = sorted(lv_tr.unique().tolist())
            # Categorical dtype fixed to those levels.
            cat = pd.CategoricalDtype(levels)
            # Training dummies, one column per level.
            d_tr = pd.get_dummies(lv_tr.astype(cat), dtype=np.float32)
            # Add them to the training design.
            blocks_tr.append(d_tr.to_numpy())
            # Same dummies on the other frames.
            for i, o in enumerate(others):
                # Unseen levels become NaN under ``cat``: all-zero rows.
                d_o = pd.get_dummies(
                    o[c].astype(object).fillna("MISSING").astype(cat),
                    dtype=np.float32)
                # Add them to that frame's design.
                blocks_ot[i].append(d_o.to_numpy())
            # Design columns named "<feature>_<level>".
            names += [f"{c}_{lv}" for lv in levels]
        # Numeric columns: median imputation.
        else:
            # Training median, ignoring NaN.
            med = float(np.nanmedian(s_tr.to_numpy(np.float64)))
            # Fall back to 0 if the median is not finite.
            med = 0.0 if not np.isfinite(med) else med
            # Imputed training column.
            blocks_tr.append(s_tr.fillna(med).to_numpy(np.float32)[:, None])
            # Same imputation on the other frames.
            for i, o in enumerate(others):
                # Fill with the training median.
                blocks_ot[i].append(o[c].fillna(med).to_numpy(
                    np.float32)[:, None])
            # One design column with the feature's own name.
            names.append(c)
    # Concatenate the training blocks column-wise.
    x_tr = np.hstack(blocks_tr)
    # Concatenate each other frame's blocks.
    x_ot = [np.hstack(b) for b in blocks_ot]
    # Return the designs and the column names.
    return x_tr, x_ot, names


def evaluate(frame: pd.DataFrame, label: str, drop: List[str],
             high_card: List[str], seed: int = 42,
             subsample: Optional[int] = None,
             fit_lr: bool = True, fit_lgbm: bool = False,
             shap_rows: int = 0) -> Dict[str, Any]:
    """
    Fit the baselines and report test metrics.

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
    dict of str to Any
        Always ``p`` (encoded width), ``xgb_roc_auc``, ``xgb_ap``,
        ``xgb_best_iteration`` and ``seconds``; ``lr_roc_auc`` and
        ``lr_ap`` when ``fit_lr``; ``lgbm_roc_auc`` and ``lgbm_ap``
        when ``fit_lgbm``; ``shap_top_20`` and ``shap_mean_abs_top_20``
        when ``shap_rows > 0``.

    Notes
    -----
    XGBoost uses the histogram method, at most 2,000 rounds, learning
    rate 0.05, depth 6, row and column subsampling 0.8, and
    ``scale_pos_weight`` equal to the training negative-to-positive
    ratio, with early stopping after 50 rounds on validation AUC.
    TreeSHAP here is XGBoost's path-dependent ``pred_contribs``.
    """
    # Start the timer.
    t0 = time.perf_counter()
    # Labels of every row.
    y_all = frame[label].to_numpy()
    # Row positions.
    idx = np.arange(len(frame))
    # Optional stratified subsample.
    if subsample is not None and subsample < len(frame):
        # Keep ``subsample`` rows with the class balance preserved.
        idx, _ = train_test_split(idx, train_size=subsample, stratify=y_all,
                                  random_state=seed)
    # Stratified 80/20 train-pool / test split.
    tr_pool, te = train_test_split(idx, test_size=0.20,
                                   stratify=y_all[idx], random_state=seed)
    # Stratified 90/10 train / validation split of the pool.
    tr, va = train_test_split(tr_pool, test_size=0.10,
                              stratify=y_all[tr_pool], random_state=seed)
    # Train-fitted designs for train, validation and test.
    x_tr, (x_va, x_te), names = _design(
        frame.iloc[tr], [frame.iloc[va], frame.iloc[te]], drop, high_card)
    # Labels of the three parts.
    y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
    # Results, starting with the encoded width p.
    out: Dict[str, Any] = {"p": float(x_tr.shape[1])}
    # Negative-to-positive ratio in the training part.
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    # XGBoost baseline.
    xgb = XGBClassifier(
        objective="binary:logistic", tree_method="hist", n_estimators=2000,
        learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=ratio,
        eval_metric="auc", early_stopping_rounds=50, n_jobs=4,
        random_state=seed)
    # Fit with early stopping on the validation fold.
    xgb.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    # Test probabilities from the best iteration.
    proba = xgb.predict_proba(
        x_te, iteration_range=(0, xgb.best_iteration + 1))[:, 1]
    # Test ROC-AUC.
    out["xgb_roc_auc"] = float(roc_auc_score(y_te, proba))
    # Test average precision (PR-AUC).
    out["xgb_ap"] = float(average_precision_score(y_te, proba))
    # Best boosting iteration.
    out["xgb_best_iteration"] = float(xgb.best_iteration)
    # Optional SHAP ranking.
    if shap_rows > 0:
        # Seeded sample of test rows, without replacement.
        pick = np.random.default_rng(seed).choice(
            len(x_te), size=min(shap_rows, len(x_te)), replace=False)
        # TreeSHAP (path-dependent) contributions from the booster;
        # the last column is the bias term and is dropped.
        contrib = xgb.get_booster().predict(
            DMatrix(x_te[np.sort(pick)]), pred_contribs=True,
            iteration_range=(0, xgb.best_iteration + 1))[:, :-1]
        # Mean absolute contribution per design column.
        mean_abs = np.abs(contrib).mean(axis=0)
        # The 20 largest, in descending order (stable ties).
        order = np.argsort(-mean_abs, kind="stable")[:20]
        # Their names.
        out["shap_top_20"] = [names[i] for i in order]
        # Their mean absolute values, to 5 decimals.
        out["shap_mean_abs_top_20"] = [round(float(mean_abs[i]), 5)
                                       for i in order]
    # Optional LightGBM baseline.
    if fit_lgbm:
        # LightGBM with the Task 18 parameters.
        lgbm = LGBMClassifier(
            boosting_type="gbdt", num_leaves=64, learning_rate=0.05,
            max_bin=255, min_child_samples=20, colsample_bytree=0.8,
            subsample=0.8, subsample_freq=1, reg_lambda=1.0,
            is_unbalance=True, n_estimators=2000, n_jobs=4,
            random_state=seed, deterministic=True, force_col_wise=True,
            metric="auc", verbose=-1)
        # Fit with early stopping after 50 rounds on validation AUC.
        lgbm.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="auc",
                 callbacks=[lgb_early_stopping(50, first_metric_only=True,
                                               verbose=False)])
        # Test probabilities from the best iteration (the LightGBM
        # stubs type the result as a list, so mypy rejects the slice).
        p_gb = lgbm.predict_proba(
            x_te,
            num_iteration=lgbm.best_iteration_)[:, 1]  # type: ignore
        # Test ROC-AUC.
        out["lgbm_roc_auc"] = float(roc_auc_score(y_te, p_gb))
        # Test average precision.
        out["lgbm_ap"] = float(average_precision_score(y_te, p_gb))
    # Optional logistic-regression baseline.
    if fit_lr:
        # Scaler fitted on the training design.
        scaler = StandardScaler().fit(x_tr)
        # Class-balanced L2 logistic regression.
        lr = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000,
                                class_weight="balanced", random_state=seed)
        # Fit on the scaled training design.
        lr.fit(scaler.transform(x_tr), y_tr)
        # Test probabilities.
        p_lr = lr.predict_proba(scaler.transform(x_te))[:, 1]
        # Test ROC-AUC.
        out["lr_roc_auc"] = float(roc_auc_score(y_te, p_lr))
        # Test average precision.
        out["lr_ap"] = float(average_precision_score(y_te, p_lr))
    # Elapsed seconds.
    out["seconds"] = time.perf_counter() - t0
    # Return the results.
    return out
