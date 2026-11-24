#!/usr/bin/env bash
# One-shot runner for the OPERATOR-paradigm pipeline (plan 20260920, four steps).
#
# Usage:
#   bash scripts/focus30_operator_run_all.sh <JSONL_DATA_ROOT> <EYE_METRICS_CSV> <GAIPAT_ROOT> [OUT]
#
# Env:
#   EXTRACT (default outputs/core_experiment/extraction)  extraction artifacts dir
#   RUN_EXTRACT (default false)   set true to (re)run extract_gamma_params.py first
#   SKIP_CROSS (default false)    set true to skip GAIPAT cross-dataset
#
# Note: the (demoted) segment-level frequency analysis lives in supplementary/
#       (focus30_frequency.py / focus30_self_anchor.py) and is NOT run here.
set -euo pipefail

DATA_ROOT="${1:?need JSONL data root}"
EYE_CSV="${2:?need eye-metrics CSV}"
GAIPAT_ROOT="${3:-}"
OUT="${4:-outputs/focus30_n19}"
EXTRACT="${EXTRACT:-outputs/core_experiment/extraction}"
RUN_EXTRACT="${RUN_EXTRACT:-false}"
SKIP_CROSS="${SKIP_CROSS:-false}"
EYE_SIGNALS="${EYE_SIGNALS:-outputs/hongmo_eye_metrics/signals}"

mkdir -p "$OUT"

if [ "$RUN_EXTRACT" = "true" ]; then
  echo "=== [0] extraction ==="
  python scripts/extract_gamma_params.py --data-root "$DATA_ROOT" --output-dir "$EXTRACT" --seed 42
fi

echo "=== [0b] state manipulation -> n=19 included_subjects.csv (MAIN GATE) ==="
python scripts/focus30_state_manipulation.py --eye-csv "$EYE_CSV" --output-dir "$OUT/state_manipulation"
INC="$OUT/state_manipulation/included_subjects.csv"

echo "=== [1] build OPERATOR features (n19 main + n20 sensitivity) ==="
python scripts/focus30_operator_build.py --results-dir "$EXTRACT" \
    --include-csv "$INC" --output-dir "$OUT/operator"
FEAT="$OUT/operator/operator_features_n19.csv"
FEAT20="$OUT/operator/operator_features_n20.csv"

echo "=== [2] properties: compactness (T2) + feature ablation (T3) ==="
python scripts/focus30_compactness.py      --features "$FEAT" --output-dir "$OUT/compactness"
python scripts/focus30_feature_ablation.py --features "$FEAT" --output-dir "$OUT/ablation"

echo "=== [2b] n=20 FULL-SAMPLE SENSITIVITY (ablation + compactness; 13 号 held-out LOSO lives here) ==="
python scripts/focus30_feature_ablation.py --features "$FEAT20" --output-dir "$OUT/ablation_n20"
python scripts/focus30_compactness.py      --features "$FEAT20" --output-dir "$OUT/compactness_n20"

echo "=== [3] validation: permutation correct direction (T5) + validity n19 (T7) ==="
python scripts/focus30_permutation.py --features "$FEAT" --output-dir "$OUT/permutation"
python scripts/focus30_permutation.py --features "$FEAT20" --output-dir "$OUT/permutation_n20"
python scripts/focus30_validity.py --data-root "$DATA_ROOT" --include-subjects "$INC" --signals-dir "$EYE_SIGNALS" --output-dir "$OUT/validity"

echo "=== [4] boundary (T8) + cross-dataset GAIPAT (T10) ==="
python scripts/focus30_boundary.py --features-n20 "$FEAT20" \
    --per-subject-loso "$OUT/ablation/per_subject_loso.csv" \
    --per-subject-loso-n20 "$OUT/ablation_n20/per_subject_loso.csv" \
    --manipulation-dir "$OUT/state_manipulation" --output-dir "$OUT/boundary"
if [ "$SKIP_CROSS" != "true" ] && [ -n "$GAIPAT_ROOT" ]; then
  # primary: short-trial-faithful half window (128/64)
  python scripts/focus30_cross_dataset.py --gaipat-root "$GAIPAT_ROOT" --output-dir "$OUT/cross_dataset"
  # window-length sensitivity: full 256/128 grid (same window as the FatigueGuard main analysis)
  python scripts/focus30_cross_dataset.py --gaipat-root "$GAIPAT_ROOT" \
      --window-size 256 --stride 128 --output-dir "$OUT/cross_dataset_w256"
  # non-overlapping window sensitivity (stride = window; supervisor 20261120)
  python scripts/focus30_cross_dataset.py --gaipat-root "$GAIPAT_ROOT" \
      --window-size 256 --stride 256 --output-dir "$OUT/cross_dataset_w256_nonoverlap"
  python scripts/focus30_cross_dataset.py --gaipat-root "$GAIPAT_ROOT" \
      --window-size 128 --stride 128 --output-dir "$OUT/cross_dataset_w128_nonoverlap"
else
  echo "  [skip] cross-dataset (no GAIPAT_ROOT or SKIP_CROSS=true)"
fi

echo "=== [4b] evaluation rigor: protocol check + subject-level macro stats + confusion + CI + window/non-overlap sensitivity ==="
python scripts/focus30_eval_metrics.py --features "$FEAT" --include-subjects "$INC" \
    --gaipat-grid "128_64=$OUT/cross_dataset/gaipat_operator_features.csv" \
    --gaipat-grid "256_128=$OUT/cross_dataset_w256/gaipat_operator_features.csv" \
    --gaipat-grid "256_256=$OUT/cross_dataset_w256_nonoverlap/gaipat_operator_features.csv" \
    --gaipat-grid "128_128=$OUT/cross_dataset_w128_nonoverlap/gaipat_operator_features.csv" \
    --results-dir "$EXTRACT" --output-dir "$OUT/eval_metrics" || echo "  [warn] eval metrics failed"

echo "=== [5] MMD metric comparison (deviation / GBF / facial control; FG + GAIPAT) ==="
python scripts/focus30_mmd.py --features "$FEAT" \
    --gaipat-features "$OUT/cross_dataset/gaipat_operator_features.csv" \
    --data-root "$DATA_ROOT" --gaipat-root "$GAIPAT_ROOT" \
    --include-subjects "$INC" --output-dir "$OUT/mmd"

echo "=== [6] joint separability (GBF confidence ellipse vs facial negative control) ==="
python scripts/focus30_separability.py --features "$FEAT" --data-root "$DATA_ROOT" \
    --include-subjects "$INC" --output-dir "$OUT/separability"

echo "=== [7] channel-specific negative control (T9) + identity confound stats (T9b) ==="
python scripts/focus30_nongaze_control.py --data-root "$DATA_ROOT" --include-subjects "$INC" --output-dir "$OUT/nongaze" || echo "  [warn] nongaze control failed"
python scripts/focus30_identity_stats.py --results-dir "$EXTRACT" --include-subjects "$INC" --output-dir "$OUT/identity" || echo "  [warn] identity stats failed"

echo "=== [P1] gaze dynamics (T12) + timecourse (T13) + artifact control (T11) ==="
python scripts/focus30_gaze_dynamics.py   --data-root "$DATA_ROOT" --features "$FEAT" --include-subjects "$INC" --output-dir "$OUT/dynamics" || echo "  [warn] dynamics failed (gaze fields?)"
python scripts/focus30_timecourse.py      --results-dir "$EXTRACT" --include-subjects "$INC" --output-dir "$OUT/timecourse"
python scripts/focus30_artifact_control.py --eye-csv "$EYE_CSV" --features "$FEAT" --include-subjects "$INC" --output-dir "$OUT/artifact_control" || echo "  [warn] artifact control failed"
python scripts/focus30_closure_sensitivity.py --signals-dir "$EYE_SIGNALS" --results-dir "$EXTRACT" \
    --include-subjects "$INC" --output-dir "$OUT/closure_sensitivity" || echo "  [warn] closure sensitivity failed (signals npz?)"
python scripts/focus30_validframe_check.py --results-dir "$EXTRACT" --signals-dir "$EYE_SIGNALS" \
    --include-subjects "$INC" --output-dir "$OUT/validframe_check" || echo "  [warn] validframe check failed"

# focus30_main_figures.py 
echo "=== [P2] figure generation (T14) ==="
python scripts/focus30_main_figures.py --base "$OUT" --output-dir "$OUT/figures" || echo "  [warn] figure generation failed"


echo
echo "Operator pipeline complete. Outputs under: $OUT"
echo "Every stage except state_manipulation (gate, n=20 by design), boundary (n=20 incl. 13 号 for the"
echo "appendix) and artifact-control sensitivity runs is gated to the n=19 main analysis."
echo "Read in order: state_manipulation (gate) -> compactness + ablation + mmd + separability + nongaze (properties) -> identity -> boundary -> cross_dataset."
