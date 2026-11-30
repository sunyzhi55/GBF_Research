"""Subject-inclusion helpers (one parser for ``included_subjects.csv``).

The n=19 main-analysis gate is read in four places with three slightly different
policies, which is exactly the kind of drift that silently changes the sample:

* ``focus_operator.load_subject_inclusion`` — accepts ``true/1/yes``, no
  ``condition`` filter, returns a sorted **list**;
* ``data.io.load_included_subjects`` — same policy, returns a **set**;
* ``channel_comparison`` / ``tf_asymmetry`` — keep only ``condition == "all"``
  rows and only literal ``true`` (legacy CSV could carry several conditions per
  subject, so the filter matters), return a **set**;
* ``identity_probe`` — reads the file without an existence check.

``load_included`` covers all of them through explicit flags so each caller keeps
its historical behaviour; ``strict=True`` restores the "missing file raises"
behaviour of the identity probe.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TRUE_LITERALS = ("true", "1", "yes")


def load_included(
    path: str | Path | None,
    *,
    condition: str | None = None,
    accepted: tuple[str, ...] = TRUE_LITERALS,
    silent: bool = True,
    strict: bool = False,
) -> set[str] | None:
    """Subject ids of the main analysis, zero-padded to two digits.

    Parameters
    ----------
    path : str | Path | None
        ``included_subjects.csv``. ``None`` (or a missing file when ``silent``)
        returns ``None``, meaning "use the full sample".
    condition : str | None
        Keep only rows whose ``condition`` column equals this value (legacy
        files hold one row per condition; ``"all"`` is the primary gate).
    accepted : tuple[str, ...]
        Literal values of ``included_in_main`` treated as True (lower-cased).
    silent : bool
        Missing file -> ``None`` instead of raising.
    strict : bool
        Missing file always raises (identity probe behaviour).
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        if strict:
            raise FileNotFoundError(p)
        return None if silent else set()

    df = pd.read_csv(p, dtype=str)
    col = next((c for c in ("id", "subject_id") if c in df.columns), df.columns[0])
    ids = df[col].astype(str).str.zfill(2)
    keep = pd.Series(True, index=df.index)
    if "included_in_main" in df.columns:
        keep &= df["included_in_main"].astype(str).str.lower().isin(accepted)
    if condition is not None and "condition" in df.columns:
        keep &= df["condition"].astype(str) == condition
    return set(ids[keep].tolist())


def load_included_list(path: str | Path | None, **kwargs) -> list[str] | None:
    """``load_included`` as a sorted list (``focus_operator``'s public contract)."""
    ids = load_included(path, **kwargs)
    return None if ids is None else sorted(ids)
