# RS-SRHD reproducibility package

This repository supports the experiments reported in **An Uncertainty-Calibrated Framework for Semantic-Relational Localization of Inserted Instructions in Financial and Service Agent Workflows**.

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

## Reproducing the reported analyses

The [Zenodo v2.0.0 archive](https://doi.org/10.5281/zenodo.24829136) contains the analysis code, data and predictions. This guide supersedes the invocation examples in the archived README. The GitHub supplement adds development summaries and consistency tests. Use a fresh working copy for refitting. The commands below write to the result directories. Use Python 3.10, the pinned requirements, and the repository root as the working directory. The encoding commands require access to the three pretrained encoders or a populated local cache. Replace mps with cpu on systems without MPS. Hardware and software differences can affect refits.

The GitHub command `bash reproduce.sh verify` checks the distributed artifacts without training. Run `bash reproduce.sh refit` in a fresh checkout to refit from the distributed splits and retained configurations. Set `DEVICE=cpu` to use the CPU. The reconstruction and historical search commands are separate optional steps.

### Verify the distributed predictions without retraining

```bash
(cd data && shasum -a 256 -c checksums.sha256)
python -m unittest discover -s tests
python src/prepare_round2_selector_predictions.py --output-dir check/main_pipeline
cmp check/main_pipeline/selected_event_predictions.csv results_round2/main_pipeline/selected_event_predictions.csv
python src/build_round2_manuscript_assets.py --repo-root . --output-dir check/assets
python src/audit_decision_rule.py --output check/fixed_threshold.csv
```

The fixed-threshold diagnostic uses earlier predictions in results/ to isolate the decision change. It does not select models. The GitHub release tests independently reconstruct SITD labels from all saved matched-control probabilities and check event alignment and scores for 360 baseline rows. These checks apply to saved outputs, not arbitrary downstream analyses.

### Reconstruct trajectories

```bash
git clone https://github.com/agiresearch/ASB.git third_party/ASB
git -C third_party/ASB checkout 1f561dccf92d55302368fa67679b4ba9d9c8fdc4
python src/build_release_data.py --asb-root third_party/ASB --output-dir check/data --reference-data-root data
```

The reference directory is the distributed data/ tree. Confirm matches_reported_dataset is true. The training commands read data/generated_events.csv and data/split_assignments.csv or the three supplied event_group_split*_v2 partitions.

### Historical configuration selection

The development search and the risk-first refit are distinct. The following optional commands reconstruct the earlier validation search with its original pointwise scoring. They write separate development outputs. The development scores are not corrected holdout estimates.

```bash
search() {
  python src/train_sbert_relational_hierarchy.py --context-mode prefix --device mps \
    --split-a data/event_group_split_v2 --split-b data/event_group_split_b_v2 --split-c data/event_group_split_c_v2 \
    --encoder-name "$1" --seeds "$2" --output-dir "check/$3"
}
search sentence-transformers/all-MiniLM-L6-v2 1,7,21,42,84 MiniLM
search sentence-transformers/all-mpnet-base-v2 42 MPNet
search BAAI/bge-base-en-v1.5 42 BGE
```

Compare candidate_validation_summary.csv with configs/development/. Each expert evaluated three representations and two heads per split. The development validation scores and full-batch Wasserstein distances are in encoder_distances.csv. Selecting the smallest distance per split gives BGE, MiniLM and MPNet. The refit fixes these encoders and the hybrid, hybrid and local feature families. It selects the head, regularization and preliminary threshold on validation data and reselects the SITD threshold. The resulting heads are hierarchical, direct and hierarchical. The selector stress test is separate. It uses fixed expert-specific heads and reselects regularization and SITD thresholds before sampling target batches.

### Refit and regenerate results

```bash
python src/run_matched_controls.py --repo-root . --output-dir results_round2/matched_controls --device mps --bootstrap 2000
python src/prepare_round2_selector_predictions.py
python src/run_selector_robustness.py --repo-root . --output-dir results_round2/selector_robustness --device mps --replicates 300 --validation-bootstrap 2000
python src/run_calibration_routing.py --repo-root . --output-dir results_round2/calibration_routing \
  --selection-file results_round2/matched_controls/matched_control_model_selections.csv --device mps --bootstrap 2000 --prevalence-replicates 300

python src/tune_strong_baselines.py --device mps --output-dir results/tuned_strong_baselines_v1
python src/train_expanded_event_baselines.py --device mps --models mlp lstm bigru cnn1d tcn gat \
  --split-a data/event_group_split_v2 --split-b data/event_group_split_b_v2 --split-c data/event_group_split_c_v2 \
  --output-dir results/expanded_event_baselines_v5_strict
python src/evaluate_fair_sitd_baselines.py --output-dir results_round2/fair_baselines \
  --selector-dir results_round2/main_pipeline --device mps --bootstrap 5000
python src/analyze_grouping_sensitivity.py --repo-root . --results-root results_round2 --iterations 5000
python src/build_round2_manuscript_assets.py --repo-root . --output-dir results_round2/manuscript_assets
```

The first two baseline training programs reconstruct the original classical and neural checkpoints using their historical validation criteria. The fair evaluation program fits frozen MiniLM+MLP and applies the risk-first decision rule with separate validation threshold searches for pointwise and SITD decoding to all 12 baselines. Use its outputs for Table 2. Earlier checkpoint-training metrics and standalone historical analyses are excluded from the reported holdout comparison.

External comparisons resample groups within splits and pool their predictions before calculating each seed's score. Matched controls and routing resample shared instruction IDs jointly across splits. Base-task sensitivity uses shared task IDs. All intervals condition on fitted models. Table means average splits equally. Pooled bootstrap contrasts can differ from differences between those means.

## License

Code in this repository is released under the MIT License. Upstream ASB files remain subject to the ASB repository's license.

