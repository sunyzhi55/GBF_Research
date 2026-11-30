"""Feature standardisation shared by every experiment (one implementation).

Before the refactor the same four-line z-score was inlined in five places
(``compactness``, ``mmd``, ``channel_metrics``, ``nongaze``, ``identity_probe``).
They were arithmetically identical — ``sd < 1e-12`` is replaced by 1 so a
constant column cannot divide by zero — so collapsing them is byte-neutral.

``ref`` exists because the LOSO/k-fold paths must standardise the TRAINING fold
and apply those statistics to the test fold (no leakage).  ``zscore(X)`` is the
full-sample variant used by the representation-level analyses.
"""

from __future__ import annotations

import numpy as np


def zscore(X: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """Column-wise z-score of ``X``.

    Parameters
    ----------
    X : array [n, d]
        Values to transform.
    ref : array [m, d] | None
        Statistics donor. ``None`` (default) standardises ``X`` by its own
        mean/std; pass the training fold to transform a held-out fold without
        leakage.

    Returns
    -------
    array [n, d] (float), with constant columns left unscaled (sd -> 1).
    """
    ref = X if ref is None else ref
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd
