#!/usr/bin/env bash
# One-shot runner for the GBF pipeline (layout v2: one folder per result family).
#
# Usage:
#   bash scripts/run_all.sh <JSONL_DATA_ROOT> <EYE_METRICS_DIR> [GAIPAT_ROOT]
#
#   EYE_METRICS_DIR = the upstream FatigueGuard-Preprocess eye-metrics OUTPUT directory
#   (eye_metrics_by_condition.csv, eye_metrics_by_segment.csv, signals/*.npz,
#    eye_window_features_w{W}_s{S}.csv). It is the only data interface between the
#   two repos — no code coupling.
#
# Every experiment is invoked through the single entry point:
#     python scripts/gbf.py <command> [options]      (python scripts/gbf.py --list)
#
# Output locations come from src/analysis/paths.py; this script never spells a
# product path itself.  Variation (n=20 sample, before-calibration chain, GAIPAT
# window grid, convention, PCA fit) is passed as *flags*, and the artefacts land in
# the same family folder with a filename prefix.
#
# Env:
#   RUN_EXTRACT (default true)   set false to reuse an existing extraction
#   SKIP_CROSS  (default false)  set true to skip the GAIPAT cross-dataset stage
#   RUN_TF_SENSITIVITY (default false)  re-extract before-calibrate + [P0-2b]
#   STRICT      (default false)  stop at the first failing stage
set -uo pipefail

DATA_ROOT="${1:?need JSONL data root}"
EYE_METRICS_ARG="${2:?need upstream eye-metrics output dir (or legacy CSV path)}"
GAIPAT_ROOT="${3:-}"
RUN_EXTRACT="${RUN_EXTRACT:-true}"
SKIP_CROSS="${SKIP_CROSS:-false}"
RUN_TF_SENSITIVITY="${RUN_TF_SENSITIVITY:-false}"
STRICT="${STRICT:-false}"

if [ -d "$EYE_METRICS_ARG" ]; then
  EYE_METRICS_DIR="$EYE_METRICS_ARG"
else
  EYE_METRICS_DIR="$(cd "$(dirname "$EYE_METRICS_ARG")" && pwd)"
fi
EYE_CSV="${EYE_CSV:-$EYE_METRICS_DIR/eye_metrics_by_condition.csv}"
EYE_SIGNALS="${EYE_SIGNALS:-$EYE_METRICS_DIR/signals}"

# ── product paths: asked from analysis.paths, never hard-coded here ─────────
eval "$(python - <<'PY'
import sys
sys.path.insert(0, "src")
from analysis import paths

for name, path in paths.DIRS.items():
    print(f'{name.upper()}="{path}"')
for grid in paths.GAIPAT_GRIDS:
    print(f'GRID_{grid.upper()}="{paths.cross_dataset_file(grid, "gaipat_operator_features.csv")}"')
PY
)" || { echo "cannot import analysis.paths (run from the repo root)"; exit 1; }

INC="$GATE/included_subjects.csv"
FAILED=()
run() {  # run <label> <command...>
  local label="$1"; shift
  echo "--- $label"
  if ! "$@"; then
    echo "  [FAIL] $label"
    FAILED+=("$label")
    if [ "$STRICT" = "true" ]; then echo "STRICT=true -> stopping"; exit 1; fi
  fi
}
skip() { echo "--- $1"; echo "  [skip] $2"; }

mkdir -p "$EXTRACTION" "$OPERATOR" "$GATE" "$DISCRIMINABILITY" "$SEPARABILITY" \
         "$MMD" "$CROSS_DATASET" "$CONTROLS" "$BOUNDARY" "$SENSITIVITY" "$FIGURES" "$REPORTS"

# ── 0. extraction + gate ───────────────────────────────────────────────────
if [ "$RUN_EXTRACT" = "true" ]; then
  run "[0] extract main" python scripts/gbf.py extract \
      --data-root "$DATA_ROOT" --prefix main --output-dir "$EXTRACTION"
else
  skip "[0] extract main" "RUN_EXTRACT=false (reusing $EXTRACTION)"
fi

run "[0b] state-manipulation gate (MAIN GATE -> n=19)" python scripts/gbf.py gate \
    --eye-csv "$EYE_CSV" --output-dir "$GATE"

# ── 1. operator feature tables ────────────────────────────────────────────
run "[1] build operator tables" python scripts/gbf.py build \
    --results-dir "$EXTRACTION" --prefix main --include-csv "$INC" --output-dir "$OPERATOR"
FEAT19="$OPERATOR/operator_features_n19.csv"
FEAT20="$OPERATOR/operator_features_n20.csv"

# ── 2. LOSO family: ablation + compactness (+ n=20 sensitivity) ───────────
run "[2] feature ablation (n19)" python scripts/gbf.py ablate \
    --features "$FEAT19" --output-dir "$DISCRIMINABILITY"
run "[2] compactness (n19)" python scripts/gbf.py compactness \
    --features "$FEAT19" --output-dir "$DISCRIMINABILITY"
run "[2b] feature ablation (n20)" python scripts/gbf.py ablate \
    --features "$FEAT20" --out-prefix n20_ --output-dir "$DISCRIMINABILITY"
run "[2b] compactness (n20)" python scripts/gbf.py compactness \
    --features "$FEAT20" --out-prefix n20_ --output-dir "$DISCRIMINABILITY"

# ── 3. stability + measurement validity ──────────────────────────────────
run "[3] permutation (n19)" python scripts/gbf.py permutation \
    --features "$FEAT19" --output-dir "$DISCRIMINABILITY"
run "[3] permutation (n20)" python scripts/gbf.py permutation \
    --features "$FEAT20" --out-prefix n20_ --output-dir "$DISCRIMINABILITY"
run "[3] validity (incl. closed-eye check)" python scripts/gbf.py validity \
    --data-root "$DATA_ROOT" --include-subjects "$INC" --signals-dir "$EYE_SIGNALS" \
    --output-dir "$VALIDITY"

# ── 4. boundary + cross-dataset ──────────────────────────────────────────
run "[4] boundary profile" python scripts/gbf.py profile \
    --features-n20 "$FEAT20" \
    --per-subject-loso "$DISCRIMINABILITY/ablation_per_subject_loso.csv" \
    --per-subject-loso-n20 "$DISCRIMINABILITY/n20_ablation_per_subject_loso.csv" \
    --manipulation-dir "$GATE" --output-dir "$BOUNDARY"

if [ "$SKIP_CROSS" != "true" ] && [ -n "$GAIPAT_ROOT" ]; then
  for grid in w128_s64 w256_s128 w256_s256 w128_s128; do
    case "$grid" in
      w128_s64)  ws="--window-size 128 --stride 64"  ;;
      w256_s128) ws="--window-size 256 --stride 128" ;;
      w256_s256) ws="--window-size 256 --stride 256" ;;
      w128_s128) ws="--window-size 128 --stride 128" ;;
    esac
    run "[4] cross-dataset $grid" python scripts/gbf.py cross \
        --gaipat-root "$GAIPAT_ROOT" $ws --grid-name "$grid" --output-dir "$CROSS_DATASET"
  done
else
  skip "[4] cross-dataset" "no GAIPAT_ROOT or SKIP_CROSS=true"
fi

run "[4b] evaluation rigor" python scripts/gbf.py eval \
    --features "$FEAT19" --include-subjects "$INC" \
    --gaipat-grid "128_64=$GRID_W128_S64" \
    --gaipat-grid "256_128=$GRID_W256_S128" \
    --gaipat-grid "256_256=$GRID_W256_S256" \
    --gaipat-grid "128_128=$GRID_W128_S128" \
    --results-dir "$EXTRACTION" --output-dir "$DISCRIMINABILITY"

# ── 5. distribution-level MMD (includes the three-channel battery) ────────
run "[5] MMD (representations + channels)" python scripts/gbf.py mmd \
    --features "$FEAT19" --gaipat-features "$GRID_W128_S64" \
    --data-root "$DATA_ROOT" --gaipat-root "$GAIPAT_ROOT" \
    --include-subjects "$INC" --eye-metrics-dir "$EYE_METRICS_DIR" \
    --channels gbf facial eye --output-dir "$MMD"

# ── 6. joint separability (all channels, both conventions, both PCA fits) ─
run "[6] separability" python scripts/gbf.py separability \
    --features "$FEAT19" --results-dir "$EXTRACTION" \
    --data-root "$DATA_ROOT" --eye-metrics-dir "$EYE_METRICS_DIR" \
    --include-subjects "$INC" \
    --channels gbf facial eye --modes all easy hard \
    --grids 256:128 128:64 512:256 --conventions frozen battery --pca-fit 19 20 \
    --output-dir "$SEPARABILITY"

# ── 7. controls: non-gaze negative control + identity confound ───────────
run "[7] non-gaze negative control" python scripts/gbf.py nongaze \
    --data-root "$DATA_ROOT" --include-subjects "$INC" --output-dir "$CONTROLS"
run "[7] identity-confound statistics" python scripts/gbf.py identity \
    --results-dir "$EXTRACTION" --include-subjects "$INC" --output-dir "$BOUNDARY"

# ── P1. dynamics / time course / artefacts / closure ─────────────────────
run "[P1] gaze dynamics" python scripts/gbf.py dynamics \
    --data-root "$DATA_ROOT" --features "$FEAT19" \
    --include-subjects "$INC" --output-dir "$BOUNDARY"
run "[P1] time course" python scripts/gbf.py timecourse \
    --results-dir "$EXTRACTION" --include-subjects "$INC" --output-dir "$BOUNDARY"
run "[P1] artefact control" python scripts/gbf.py artifacts \
    --eye-csv "$EYE_CSV" --features "$FEAT19" \
    --include-subjects "$INC" --output-dir "$CONTROLS"
run "[P1] closure sensitivity" python scripts/gbf.py closure \
    --signals-dir "$EYE_SIGNALS" --results-dir "$EXTRACTION" \
    --include-subjects "$INC" --output-dir "$CONTROLS"
run "[P1] valid-frame check (local)" python scripts/gbf.py validframe \
    --results-dir "$EXTRACTION" --signals-dir "$EYE_SIGNALS" \
    --include-subjects "$INC" --output-dir "$VALIDITY"

# ── P2. main figures ─────────────────────────────────────────────────────
run "[P2] main figures" python scripts/gbf.py figures --base outputs --output-dir "$FIGURES"

# ── P0-1 identity probe ──────────────────────────────────────────────────
run "[P0-1] identity probe" python scripts/gbf.py identity-probe \
    --features "$EXTRACTION/main_gamma_params_table.csv" \
    --include-subjects "$INC" --output-dir "$BOUNDARY"

# ── P0-3 three-channel LOSO / direction / compactness ────────────────────
run "[P0-3] channel comparison" python scripts/gbf.py channels \
    --results-dir "$EXTRACTION" --data-root "$DATA_ROOT" \
    --eye-metrics-dir "$EYE_METRICS_DIR" --include-subjects "$INC" \
    --grids "256:128,128:64,512:256" --output-dir "$DISCRIMINABILITY"

# ── P0-2b TF-calibration asymmetry (opt-in) ──────────────────────────────
if [ "$RUN_TF_SENSITIVITY" = "true" ]; then
  run "[P0-2b] re-extract without TF" python scripts/gbf.py extract \
      --data-root "$DATA_ROOT" --deviation-field deviation_px_before_calibrate \
      --prefix before --output-dir "$EXTRACTION"
  run "[P0-2b] operator table (before)" python scripts/gbf.py build \
      --results-dir "$EXTRACTION" --prefix before --include-csv "$INC" \
      --out-prefix tf_before_ --output-dir "$SENSITIVITY"
  run "[P0-2b] ablation (before)" python scripts/gbf.py ablate \
      --features "$SENSITIVITY/tf_before_operator_features_n19.csv" \
      --out-prefix tf_before_ --output-dir "$SENSITIVITY"
  run "[P0-2b] TF asymmetry summary" python scripts/gbf.py tf \
      --before-gamma-table "$EXTRACTION/before_gamma_params_table.csv" \
      --before-loso "$SENSITIVITY/tf_before_ablation_loso.csv" \
      --after-loso "$DISCRIMINABILITY/ablation_loso.csv" \
      --include-subjects "$INC" --output-dir "$SENSITIVITY"
else
  skip "[P0-2b] TF sensitivity" "RUN_TF_SENSITIVITY=false"
fi

# [P0-2] calibration-truth validation runs STANDALONE in FatigueGuard-Preprocess:
#   python scripts/calibration_truth_validation.py --data-root <raw DATA tree> --output <dir>

echo
echo "Operator pipeline complete. Outputs: $PWD/outputs (layout: src/analysis/paths.py)"
echo "Families: extraction | operator | gate | validity | discriminability | separability"
echo "          mmd | cross_dataset | controls | boundary | sensitivity | figures | reports"
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo
  echo "FAILED stages (${#FAILED[@]}):"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
