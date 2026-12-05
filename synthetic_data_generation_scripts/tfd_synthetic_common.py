"""
Shared primitives for the TFD synthetic input generators.

Every helper here is exact by construction: category counts are
allocated with the largest-remainder method, top-k selections never
depend on tie order, and level coverage is repaired deterministically.
The generators in ``tfd_synthetic_home_credit`` and
``tfd_synthetic_ieee`` build on these helpers so that every count the
study specification states (``study_revised_inputs_20261118_132748.md``)
is reproduced exactly rather than approximately.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

LOGGER: logging.Logger = logging.getLogger("tfd_synthetic")

# Master seed of the study (TFD_STUDY_CONFIG.partition_params.random_state_s).
MASTER_SEED: int = 42

# Stable child-stream indices so each table draws from its own stream.
STREAM_HOME_CREDIT: int = 0
STREAM_IEEE: int = 1


def child_rng(stream: int, sub: int = 0) -> np.random.Generator:
    """
    Return the generator for one named stream of the master seed.

    Parameters
    ----------
    stream : int
        Table-level stream index (``STREAM_HOME_CREDIT`` or
        ``STREAM_IEEE``).
    sub : int, default 0
        Sub-stream index within the table.

    Returns
    -------
    numpy.random.Generator
        A PCG64 generator seeded from ``SeedSequence(42)`` with the
        spawn key ``(stream, sub)``; identical on every run.
    """
    seq = np.random.SeedSequence(MASTER_SEED, spawn_key=(stream, sub))
    return np.random.default_rng(seq)


def largest_remainder(total: int, weights: Sequence[float]) -> np.ndarray:
    """
    Split an integer total into parts proportional to weights.

    Parameters
    ----------
    total : int
        Non-negative integer to split.
    weights : sequence of float
        Non-negative weights with a positive sum.

    Returns
    -------
    numpy.ndarray
        int64 array whose entries sum to ``total`` exactly.

    Raises
    ------
    ValueError
        If the weights are negative or sum to zero.
    """
    w = np.asarray(weights, dtype=np.float64)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    raw = w / w.sum() * total
    base = np.floor(raw).astype(np.int64)
    short = int(total - base.sum())
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:short]] += 1
    return base


def top_k(score: np.ndarray, k: int,
          eligible: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Boolean mask of the ``k`` highest-scoring eligible rows.

    Parameters
    ----------
    score : numpy.ndarray
        float64 vector of length ``n``.
    k : int
        Number of rows to select; must not exceed the eligible count.
    eligible : numpy.ndarray of bool, optional
        Rows allowed to be selected; all rows when omitted.

    Returns
    -------
    numpy.ndarray
        bool mask with exactly ``k`` True entries.

    Raises
    ------
    ValueError
        If ``k`` exceeds the number of eligible rows.
    """
    n = score.shape[0]
    elig = np.ones(n, dtype=bool) if eligible is None else eligible
    idx = np.flatnonzero(elig)
    if k > idx.size:
        raise ValueError(f"top_k: k={k} exceeds eligible={idx.size}")
    order = np.argsort(-score[idx], kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[idx[order[:k]]] = True
    return mask


def allocate_by_score(score: np.ndarray, labels: Sequence[object],
                      counts: Sequence[int],
                      eligible: Optional[np.ndarray] = None,
                      fill: object = None) -> np.ndarray:
    """
    Assign labels with exact counts, highest scores to the first label.

    Rows are ranked by descending ``score``; the first ``counts[0]``
    eligible rows receive ``labels[0]``, the next ``counts[1]`` receive
    ``labels[1]`` and so on. Noise in the score controls how strongly
    the assignment follows the latent ordering.

    Parameters
    ----------
    score : numpy.ndarray
        float64 ranking score, length ``n``.
    labels : sequence
        Labels in allocation order.
    counts : sequence of int
        Exact count per label; must sum to the eligible row count.
    eligible : numpy.ndarray of bool, optional
        Rows to allocate; other rows receive ``fill``.
    fill : object, optional
        Value for non-eligible rows.

    Returns
    -------
    numpy.ndarray
        object array of length ``n``.

    Raises
    ------
    ValueError
        If the counts do not sum to the eligible row count.
    """
    n = score.shape[0]
    elig = np.ones(n, dtype=bool) if eligible is None else eligible
    idx = np.flatnonzero(elig)
    if int(np.sum(counts)) != idx.size:
        raise ValueError(
            f"allocate_by_score: counts sum {int(np.sum(counts))} "
            f"!= eligible rows {idx.size}")
    out = np.full(n, fill, dtype=object)
    order = idx[np.argsort(-score[idx], kind="stable")]
    start = 0
    for label, cnt in zip(labels, counts):
        out[order[start:start + int(cnt)]] = label
        start += int(cnt)
    return out


def exact_shuffle(rng: np.random.Generator, labels: Sequence[object],
                  counts: Sequence[int]) -> np.ndarray:
    """
    Random permutation of labels repeated to exact counts.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    labels : sequence
        Distinct labels.
    counts : sequence of int
        Exact count per label.

    Returns
    -------
    numpy.ndarray
        object array of length ``sum(counts)``.
    """
    arr = np.repeat(np.asarray(labels, dtype=object),
                    np.asarray(counts, dtype=np.int64))
    rng.shuffle(arr)
    return arr


def ensure_level_coverage(values: np.ndarray, levels: Sequence[object],
                          rng: np.random.Generator) -> int:
    """
    Make every level appear at least once among the non-null values.

    Absent levels are written over randomly chosen non-null rows whose
    current level occurs at least twice, so no other level is lost.
    The array is modified in place.

    Parameters
    ----------
    values : numpy.ndarray
        object or float array; nulls are ``None`` or NaN.
    levels : sequence
        Every level that must be present.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    int
        Number of rows that were rewritten.

    Raises
    ------
    RuntimeError
        If there are too few donor rows to place the absent levels.
    """
    ser = pd.Series(values)
    counts = ser.value_counts(dropna=True)
    present = set(counts.index.tolist())
    absent = [lv for lv in levels if lv not in present]
    if not absent:
        return 0
    donors_levels = set(counts[counts >= 2].index.tolist())
    donor_rows = np.flatnonzero(ser.isin(donors_levels).to_numpy())
    rng.shuffle(donor_rows)
    used: Dict[object, int] = dict(counts.items())
    placed = 0
    cursor = 0
    for lv in absent:
        while cursor < donor_rows.size:
            row = donor_rows[cursor]
            cursor += 1
            cur = values[row]
            if used.get(cur, 0) >= 2:
                used[cur] -= 1
                values[row] = lv
                used[lv] = 1
                placed += 1
                break
        else:
            raise RuntimeError("ensure_level_coverage: donors exhausted")
    return placed


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """
    Stream a file through SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.
    chunk : int, default 8 MiB
        Read size in bytes.

    Returns
    -------
    str
        Lower-case hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv_atomic(df: pd.DataFrame, path: Path, *, bom: bool,
                     object_na_rep: Optional[Mapping[str, str]] = None,
                     chunk_rows: int = 50_000) -> None:
    """
    Write a frame to CSV through a temporary file and ``os.replace``.

    Numeric nulls are written as empty fields. Object columns listed in
    ``object_na_rep`` have their nulls written as the given literal
    token instead (used for the IEEE-CIS ``NaN`` token convention).

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to write; column order is preserved.
    path : pathlib.Path
        Destination file.
    bom : bool
        Prefix the file with a UTF-8 byte-order mark.
    object_na_rep : mapping of str to str, optional
        Column name to literal null token.
    chunk_rows : int, default 50,000
        Rows per write call, bounding peak memory.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    encoding = "utf-8-sig" if bom else "utf-8"
    tokens = dict(object_na_rep or {})
    with open(tmp, "w", encoding=encoding, newline="") as handle:
        for start in range(0, len(df), chunk_rows):
            part = df.iloc[start:start + chunk_rows]
            if tokens:
                part = part.copy()
                for col, tok in tokens.items():
                    part[col] = part[col].astype(object).where(
                        part[col].notna(), tok)
            part.to_csv(handle, index=False, header=(start == 0),
                        lineterminator="\n")
    os.replace(tmp, path)


def round_half(x: np.ndarray) -> np.ndarray:
    """
    Round to the nearest multiple of 0.5.

    Parameters
    ----------
    x : numpy.ndarray
        float64 values.

    Returns
    -------
    numpy.ndarray
        float64 values on the half-unit grid.
    """
    return np.round(x * 2.0) / 2.0


def standardise(x: np.ndarray) -> np.ndarray:
    """
    Z-score a vector, ignoring NaN in the moments.

    Parameters
    ----------
    x : numpy.ndarray
        float64 values.

    Returns
    -------
    numpy.ndarray
        float64 z-scores; NaN stays NaN.
    """
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    return (x - mu) / (sd if sd > 0 else 1.0)


def logistic_labels(logit: np.ndarray, n_pos: int,
                    rng: np.random.Generator) -> np.ndarray:
    """
    Draw binary labels with an exact positive count.

    A standard-logistic disturbance is added to the latent logit and
    the ``n_pos`` largest perturbed values are labelled 1. This is the
    threshold form of a logistic Bernoulli model whose intercept is
    fixed by the exact class count.

    Parameters
    ----------
    logit : numpy.ndarray
        float64 latent log-odds, length ``n``.
    n_pos : int
        Exact number of positives.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        int64 labels in {0, 1} with ``sum == n_pos``.
    """
    noisy = logit + rng.logistic(size=logit.shape[0])
    return top_k(noisy, n_pos).astype(np.int64)


def list_levels(prefix: str, n: int) -> List[str]:
    """
    Build ``n`` distinct synthetic level strings.

    Parameters
    ----------
    prefix : str
        Leading text of every level.
    n : int
        Number of levels.

    Returns
    -------
    list of str
        ``[f"{prefix}{i}" for i in range(n)]``.
    """
    return [f"{prefix}{i}" for i in range(n)]
