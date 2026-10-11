#!/usr/bin/env bash
# One-shot runner for the 20260914 P0 pipeline (focus30_*).
#
# Usage:
#   bash supplementary/focus30_run_all.sh <JSONL_DATA_ROOT> <EYE_METRICS_CSV> [OUTPUT_BASE]
#
# Example:
#   bash supplementary/focus30_run_all.sh \
#       /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate \
#       hongmo_results/eye_metrics/eye_metrics_by_condition.csv \
#       outputs/focus30
#
# Assumes the old-pipeline extraction has already produced
#   <OUTPUT_BASE>/../core_experiment/extraction/{frame_deviations.npz,gamma_params_table.csv}
# (run scripts/extract_gamma_params.py first if not). Set --skip-extract false
# below to (re)run extraction here.


# python scripts/extract_gamma_params.py
# NPERSEG_MAIN=512 bash supplementary/focus30_run_all.sh /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate /root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/eye_metrics outputs/focus30
set -euo pipefail

DATA_ROOT="${1:?need JSONL data root}"
EYE_CSV="${2:?need eye-metrics CSV path}"
OUT="${3:-outputs/focus30}"
EXTRACT="${EXTRACT:-outputs/core_experiment/extraction}"
FPS="${FPS:-30}"
NPERSEG_MAIN="${NPERSEG_MAIN:-1024}"            # Welch primary window (samples); duration = NPERSEG_MAIN/FPS s
NPERSEG_CHOICES="${NPERSEG_CHOICES:-512 1024 2048}"  # robustness window lengths
RUN_EXTRACT="${RUN_EXTRACT:-false}"

mkdir -p "$OUT"

if [ "$RUN_EXTRACT" = "true" ]; then
  echo "=== [0] extraction (frame_deviations.npz + gamma_params_table.csv) ==="
  python scripts/extract_gamma_params.py --data-root "$DATA_ROOT" \
      --output-dir "$EXTRACT" --seed 42
fi

echo "=== [1] §12.1 validity (valid frames / calib RMSE proxy / split-half) ==="
python scripts/focus30_validity.py --data-root "$DATA_ROOT" \
    --output-dir "$OUT/validity" --fps "$FPS"

echo "=== [2] §12.2 state manipulation (independent objective channel) — MAIN GATE ==="
python scripts/focus30_state_manipulation.py --eye-csv "$EYE_CSV" \
    --output-dir "$OUT/state_manipulation"

echo "=== [3] §12.4/12.5/12.6/12.11 frequency + D_alert + permutation + freq LOSO ==="
python supplementary/focus30_frequency.py --results-dir "$EXTRACT" \
    --output-dir "$OUT/frequency" --fps "$FPS" \
    --nperseg-main "$NPERSEG_MAIN" --nperseg-choices $NPERSEG_CHOICES

echo "=== [4] §12.9 non-gaze video negative control ==="
python scripts/focus30_nongaze_control.py --data-root "$DATA_ROOT" \
    --output-dir "$OUT/nongaze"

echo "=== [5] §12.12 self-anchoring control S4.12 (needs frequency output) ==="
python supplementary/focus30_self_anchor.py --results-dir "$EXTRACT" \
    --freq-dir "$OUT/frequency" --output-dir "$OUT/self_anchor" --nperseg "$NPERSEG_MAIN"

echo "=== [6] §12.10/12.13 identity mixed models + multiple comparisons ==="
python scripts/focus30_identity_stats.py --results-dir "$EXTRACT" \
    --focus-dir "$OUT" --output-dir "$OUT/identity"

echo
echo "All P0 nodes complete. Outputs under: $OUT"
echo "Read $OUT/state_manipulation/manipulation_summary.json FIRST — it is the main-analysis gate."
