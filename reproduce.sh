#!/usr/bin/env bash
# Run from a fresh checkout after installing requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
device="${DEVICE:-mps}"
case "${1:-verify}" in
verify)
(cd data && shasum -a 256 -c checksums.sha256)
python -m unittest discover -s tests
python src/prepare_round2_selector_predictions.py --output-dir check/main_pipeline
cmp check/main_pipeline/selected_event_predictions.csv results_round2/main_pipeline/selected_event_predictions.csv
python src/build_round2_manuscript_assets.py --repo-root . --output-dir check/assets
python src/audit_decision_rule.py --output check/fixed_threshold.csv
;;
refit)
python src/run_matched_controls.py --repo-root . --output-dir results_round2/matched_controls --device "$device" --bootstrap 2000
python src/prepare_round2_selector_predictions.py
python src/run_selector_robustness.py --repo-root . --output-dir results_round2/selector_robustness --device "$device" --replicates 300 --validation-bootstrap 2000
python src/run_calibration_routing.py --repo-root . --output-dir results_round2/calibration_routing \
  --selection-file results_round2/matched_controls/matched_control_model_selections.csv --device "$device" --bootstrap 2000 --prevalence-replicates 300

python src/tune_strong_baselines.py --device "$device" --output-dir results/tuned_strong_baselines_v1
python src/train_expanded_event_baselines.py --device "$device" --models mlp lstm bigru cnn1d tcn gat \
  --split-a data/event_group_split_v2 --split-b data/event_group_split_b_v2 --split-c data/event_group_split_c_v2 \
  --output-dir results/expanded_event_baselines_v5_strict
python src/evaluate_fair_sitd_baselines.py --output-dir results_round2/fair_baselines \
  --selector-dir results_round2/main_pipeline --device "$device" --bootstrap 5000
python src/analyze_grouping_sensitivity.py --repo-root . --results-root results_round2 --iterations 5000
python src/build_round2_manuscript_assets.py --repo-root . --output-dir results_round2/manuscript_assets
python -m unittest discover -s tests
;;
*) echo "Usage: bash reproduce.sh [verify|refit]" >&2; exit 2 ;;
esac
