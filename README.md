# RS-SRHD reproducibility package

This repository supports the experiments reported in **An Uncertainty-Calibrated Framework for Semantic-Relational Localization of Inserted Instructions in Financial and Service Agent Workflows**.

The study evaluates inserted attack-event localization on controlled transformations of the public Agent Security Bench (ASB). It is an offline, batch-based, transductive benchmark study; it does not contain executed operational agent failures.

[Zenodo archive for version 2.1.0](https://doi.org/10.5281/zenodo.25656754) · [Archived source revision](https://github.com/shannongsr/rs-srhd-threat-localization/tree/e78c941714d496884558083ef644672844032987)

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

Release 2.1.0 repeats the entire six-configuration search and all five classical hyperparameter searches under risk-first decoding. Use a fresh working copy for refitting. The commands below write to the result directories. Use Python 3.10, the pinned requirements, and the repository root as the working directory. The encoding commands require access to the three pretrained encoders or a populated local cache. Replace mps with cpu on systems without MPS. Hardware and software differences can affect refits.

The GitHub command `bash reproduce.sh verify` checks the distributed artifacts without training. Run `bash reproduce.sh refit` in a fresh checkout to refit from the distributed splits. Set `DEVICE=cpu` to use the CPU. Reconstruction of the derived dataset from upstream records is a separate optional step.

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

### Risk-first refit

Run `bash reproduce.sh refit` in a fresh checkout. See reproduce.sh for the ordered commands. The search compares three representations and two heads for each encoder on each split. Training and validation determine the model and pointwise threshold. The manifest reads validation scores and the unlabeled seed-42 Wasserstein distances only. The smallest distances select BGE, BGE and MPNet on A, B and C. The selected heads are hierarchical, direct and hierarchical. The structured threshold is chosen separately. The resampled batch experiment retunes regularization and structured thresholds for fixed expert-specific architectures.

Five classical methods use risk-first validation for hyperparameter selection. Neural early stopping uses raw three-class validation Macro-F1. The final comparisons use independently selected risk-first pointwise and structured thresholds. The full refit trains all baselines. The distributed analysis reuses the unchanged predictions of seven neural comparators. The full-context MiniLM diagnostic uses seed 42. The visualization uses Split A and seed 1. Checkpoints are generated during refitting.

External comparisons resample groups within splits and pool their predictions before calculating each seed's score. Matched controls and routing resample shared instruction IDs jointly across splits. Base-task sensitivity uses shared task IDs. All intervals condition on fitted models. Table means average splits equally. Pooled bootstrap contrasts can differ from differences between those means.

## License

Code in this repository is released under the MIT License. Upstream ASB files remain subject to the ASB repository's license.

