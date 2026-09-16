"""Adapter for the plain-text calibration-result dataset.

New input format (Cali_result-style)::

    <root>/
    ├── 01_easy_alert/
    │   ├── all_errors.txt      <- one gaze-target deviation per line (the ONLY used file)
    │   ├── calibrated_results.txt, error_after.txt, ...  (ignored)
    ├── 01_easy_sleepy/
    │   └── all_errors.txt
    ├── 01_hard_alert/ ...
    └── 01_hard_sleepy/ ...

Directory naming: ``{subject_id}_{easy|hard}_{alert|sleep|sleepy}``.
The adapter maps ``alert -> alert`` and ``sleep/sleepy -> fatigue`` so the
output table matches the FatigueGuard JSONL schema exactly and feeds
``scripts/verify_h1_h2_core.py`` unchanged.

This format carries no facial landmarks, so the negative-control channel
is unavailable for it; the facial evidence from the JSONL dataset applies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

TXT_DIR_RE = re.compile(
    r"^(?P<subject>.+)_(?P<task>easy|hard)_(?P<label>alert|sleep|sleepy)$",
    re.I,
)
STATE_MAP = {"alert": "alert", "sleep": "fatigue", "sleepy": "fatigue"}
DEFAULT_ERROR_FILENAME = "all_errors.txt"


@dataclass(frozen=True)
class TxtSequenceInfo:
    dir_path: Path
    error_file: Path
    subject_id: str
    task_type: str
    label_name: str
    state: str
    n_lines: int = 0
    n_dropped_lines: int = 0
    n_multitoken_lines: int = 0


@dataclass(frozen=True)
class ErrorSeriesRead:
    values: np.ndarray
    n_lines: int
    n_dropped_lines: int
    n_multitoken_lines: int


def parse_txt_dir_name(name: str) -> tuple[str, str, str] | None:
    """Parse ``{subject}_{task}_{state}`` -> (subject, task, state) or None.

    The subject part may itself contain underscores; the regex anchors on
    the trailing ``_{task}_{label}`` portion. State mapping:
    alert -> alert, sleep/sleepy -> fatigue.
    """
    m = TXT_DIR_RE.match(name)
    if not m:
        return None
    return m.group("subject"), m.group("task").lower(), STATE_MAP[m.group("label").lower()]


def read_error_series(path: str | Path) -> ErrorSeriesRead:
    """Read one deviation per line, leniently.

    * blank lines are skipped;
    * a line that parses as a single float is one sample;
    * a multi-token line falls back to its first numeric token and is
      counted in ``n_multitoken_lines`` (kept, but reported);
    * unparseable lines are counted in ``n_dropped_lines`` and skipped.
    """
    values: list[float] = []
    n_lines = 0
    n_dropped = 0
    n_multitoken = 0
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            n_lines += 1
            try:
                values.append(float(s))
                continue
            except ValueError:
                pass
            tokens = s.split()
            parsed = False
            for tok in tokens:
                try:
                    values.append(float(tok))
                    parsed = True
                    break
                except ValueError:
                    continue
            if parsed:
                n_multitoken += 1
            else:
                n_dropped += 1
    return ErrorSeriesRead(
        values=np.asarray(values, dtype=np.float64),
        n_lines=n_lines,
        n_dropped_lines=n_dropped,
        n_multitoken_lines=n_multitoken,
    )


def discover_error_txt_sequences(
    root: str | Path,
    filename: str = DEFAULT_ERROR_FILENAME,
    reader: Callable[[Path], ErrorSeriesRead] | None = None,
) -> list[TxtSequenceInfo]:
    """Scan ``root`` for ``{subject}_{task}_{state}/{filename}`` directories.

    Each match is returned with its parsed series metadata (line counts
    included so callers can report data quality without re-reading).
    """
    root = Path(root)
    if not root.exists():
        return []
    if reader is None:
        reader = read_error_series
    out: list[TxtSequenceInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        parsed = parse_txt_dir_name(entry.name)
        if parsed is None:
            continue
        subject, task, state = parsed
        error_file = entry / filename
        if not error_file.is_file():
            continue
        read = reader(error_file)
        label_name = "alert" if state == "alert" else "sleepy"
        out.append(
            TxtSequenceInfo(
                dir_path=entry,
                error_file=error_file,
                subject_id=subject,
                task_type=task,
                label_name=label_name,
                state=state,
                n_lines=read.n_lines,
                n_dropped_lines=read.n_dropped_lines,
                n_multitoken_lines=read.n_multitoken_lines,
            )
        )
    return sorted(out, key=lambda s: (s.subject_id, s.task_type, s.label_name, str(s.dir_path)))
