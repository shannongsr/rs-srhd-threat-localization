# RS-SRHD reproducibility package

This repository supports the experiments reported in **A Threat Localization Framework Based on Semantic-Relational Hierarchical Detection with Uncertainty Calibration for Financial and Service Workflows**.

The study evaluates inserted attack-event localization on controlled transformations of the public Agent Security Bench (ASB). It is an offline, batch-based, transductive benchmark study; it does not contain executed operational agent failures.

## Upstream data

- Repository: <https://github.com/agiresearch/ASB>
- Pinned commit: `1f561dccf92d55302368fa67679b4ba9d9c8fdc4`

The release contains the source-record manifest needed to reconstruct the derived events without redistributing the complete upstream repository.

## Repository layout

```text
configs/    Frozen experiment and split configurations
data/       Derived events, source manifest and split assignments
src/        Dataset construction, training and evaluation code
results/    Event-level predictions and manuscript result tables
```

## Reproduction scope

The release provides:

1. deterministic construction of the four-event trajectories;
2. source, instruction and base-task identifiers for every derived record;
3. train/validation/test assignments for splits A--C;
4. matched feature controls and construction-cue stress tests;
5. grouped uncertainty, expert-selection, calibration and routing analyses;
6. event-level predictions used to generate the reported tables and figures.
7. the full baseline training, validation-selection, structured-decoding and paired-comparison pipeline used for Table 2.

## Environment

Create a clean Python environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The revision experiments were run with Python 3.10.19 and Apple MPS for sentence encoding. The frozen encoders are not fine-tuned; the liblinear classifiers run on CPU. Exact package versions are pinned in `requirements.txt`.

## Execution

From the repository root, with a local ASB checkout at `third_party/ASB` pinned to the commit above:

```bash
python src/build_release_data.py \
  --asb-root third_party/ASB \
  --output-dir data \
  --reference-data-root /path/to/original/split/files

python src/run_matched_controls.py \
  --repo-root . --output-dir results_round2/matched_controls --device mps --bootstrap 5000

python src/run_selector_robustness.py \
  --repo-root . --output-dir results_round2/selector_robustness \
  --device mps --replicates 300 --validation-bootstrap 5000

python src/run_calibration_routing.py \
  --repo-root . --output-dir results_round2/calibration_routing \
  --selection-file results_round2/matched_controls/matched_control_model_selections.csv \
  --device mps --bootstrap 5000 --prevalence-replicates 300

python src/evaluate_fair_sitd_baselines.py \
  --output-dir results_round2/fair_baselines \
  --selector-dir results_round2/main_pipeline --device mps --bootstrap 5000

python src/analyze_grouping_sensitivity.py \
  --repo-root . --results-root results_round2 --iterations 5000
python src/build_round2_manuscript_assets.py --repo-root .
```

The generated `protocol.json` files record the sampling units, selection rules, calibration target and routing policy used by each analysis.

## Status

All revision analyses in this package have completed. The data reconstruction reproduces all 480 reported trajectories and 1,920 event labels exactly; checksums and event-level predictions are included.

## License

Code in this repository is released under the MIT License. Upstream ASB files remain subject to the ASB repository's license.

