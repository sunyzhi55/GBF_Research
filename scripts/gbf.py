#!/usr/bin/env python
"""Single entry point for the GBF pipeline.

    python scripts/gbf.py --list
    python scripts/gbf.py extract --data-root <JSONL root> --output-dir outputs/extraction/main
    python scripts/gbf.py ablate  --features outputs/operator/operator_features_n19.csv

Every command keeps the flags and defaults of the pre-refactor
``scripts/focus30_*.py`` script it replaces (the dispatcher only rewrites
``sys.argv``), so artefacts stay reproducible bit-for-bit.  The implementations
live in ``src/analysis/experiments/``; the estimators live in ``src/analysis/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.experiments import dispatch  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(dispatch(sys.argv[1:]))
