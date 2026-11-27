# Frozen configurations

The machine-readable protocols under `results/*/protocol.json` define:

- ASB source pin and input files;
- trajectory construction templates and cleaning rules;
- split A--C agent assignments;
- matched feature controls and validation grids;
- grouped resampling, prevalence and batch-size analyses;
- binary calibration and routing evaluation.

`revision_experiments.json` records the common device, seed and resampling settings. The result-specific protocol files remain authoritative for each analysis.

