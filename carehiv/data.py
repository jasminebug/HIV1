"""Dataset construction from the Stanford HIVDB genotype-phenotype datasets."""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from . import config as C

from .paths import RAW_DIR  # noqa: E402


def file_checksum(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_panel(panel: str) -> pd.DataFrame:
    """Load one HIVDB filtered genotype-phenotype panel (PI, NRTI or NNRTI)."""
    df = pd.read_csv(RAW_DIR / f"{panel}_DataSet.csv", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def position_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("P") and c[1:].isdigit()]


def parse_cell(value) -> list[str]:
    """Return the list of substituted amino acids encoded in one position cell."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip().upper()
    if s in ("", "NAN"):
        return []
    return [ch for ch in s if ch.isalpha() and ch not in C.NON_AA]


def encode_mutations(df: pd.DataFrame, min_count: int = C.MIN_FEATURE_COUNT):
    """Multi-hot encoding of amino-acid substitutions, mixtures preserved.

    Every (position, amino acid) pair observed in at least ``min_count``
    isolates becomes one binary feature.  An isolate carrying a mixture at a
    position activates every amino acid in that mixture, so partially
    resistant quasispecies are not discarded.
    """
    pcols = position_columns(df)
    records: dict[str, np.ndarray] = {}
    n = len(df)
    for col in pcols:
        pos = int(col[1:])
        values = df[col].astype(object).values
        parsed = [parse_cell(v) for v in values]
        observed = sorted({aa for lst in parsed for aa in lst})
        for aa in observed:
            vec = np.fromiter((1 if aa in lst else 0 for lst in parsed),
                              dtype=np.int8, count=n)
            if vec.sum() >= min_count:
                records[f"{pos}{aa}"] = vec
    X = pd.DataFrame(records, index=df.index)
    # stable ordering by position then amino acid
    order = sorted(X.columns, key=lambda f: (int(f[:-1]), f[-1]))
    return X[order]


def feature_position(feature: str) -> int:
    return int(feature[:-1])


def sequence_codes(df: pd.DataFrame) -> np.ndarray:
    """Integer-code the raw position matrix so sequences can be compared."""
    pcols = position_columns(df)
    codes = np.zeros((len(df), len(pcols)), dtype=np.int32)
    for j, col in enumerate(pcols):
        vals = df[col].astype(str).str.strip().str.upper().values
        _, inv = np.unique(vals, return_inverse=True)
        codes[:, j] = inv
    return codes


def cluster_sequences(df: pd.DataFrame,
                      identity_threshold: float = C.IDENTITY_THRESHOLD) -> np.ndarray:
    """Group near-identical isolates with single-linkage clustering.

    Two isolates fall in the same group when they agree at at least
    ``identity_threshold`` of sequenced positions.  Grouped cross-validation
    over these clusters prevents near-duplicate isolates from appearing in
    both the training and the test fold.
    """
    codes = sequence_codes(df)
    n, p = codes.shape
    dist = np.zeros((n, n), dtype=np.float32)
    step = 256
    for i in range(0, n, step):
        block = codes[i:i + step][:, None, :] != codes[None, :, :]
        dist[i:i + step] = block.mean(axis=2)
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method=C.LINKAGE_METHOD)
    return fcluster(Z, t=1.0 - identity_threshold, criterion="distance")


def build_drug_dataset(panel: str, drug: str, df: pd.DataFrame | None = None):
    """Return X, y, groups, fold-change values for one drug."""
    if df is None:
        df = load_panel(panel)
    mask = df[drug].notna().values
    sub = df.loc[mask].reset_index(drop=True)
    fold = sub[drug].astype(float).values
    y = (fold > C.CUTOFFS[drug]).astype(int)
    X = encode_mutations(sub)
    groups = cluster_sequences(sub)
    return X, y, groups, fold, sub


def drm_count_score(X: pd.DataFrame, panel: str) -> np.ndarray:
    """Knowledge baseline: number of distinct major DRMs carried by an isolate."""
    positions = C.MAJOR_DRM_POSITIONS[panel]
    explicit = C.MAJOR_DRM_MUTATIONS.get(panel)
    if explicit is not None:
        cols = [c for c in X.columns if c in explicit]
    else:
        cols = [c for c in X.columns if feature_position(c) in positions]
    if not cols:
        return np.zeros(len(X))
    return X[cols].values.sum(axis=1).astype(float)


def is_major_drm(feature: str, panel: str) -> bool:
    explicit = C.MAJOR_DRM_MUTATIONS.get(panel)
    if explicit is not None:
        return feature in explicit
    return feature_position(feature) in C.MAJOR_DRM_POSITIONS[panel]
