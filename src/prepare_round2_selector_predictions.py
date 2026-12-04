from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results_round2/matched_controls/matched_control_event_predictions.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_round2/main_pipeline"),
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    selected = frame.loc[frame["variant"].eq("selected_pipeline")].copy()
    selected = selected.sort_values(["split", "trajectory_index", "event_position"])
    selected["event_index"] = selected.groupby("split").cumcount()
    selected = selected.rename(columns={"instruction_group_id": "group"})
    selected["encoder"] = selected["expert"]
    columns = ["split", "encoder", "event_index", "y_true", "prediction", "group"]
    output = selected[columns]

    expected = {"A": 760, "B": 780, "C": 760}
    observed = output.groupby("split").size().to_dict()
    if observed != expected:
        raise RuntimeError(f"Unexpected selected-pipeline event counts: {observed}")
    if not np.array_equal(
        output.groupby("split")["event_index"].min().to_numpy(), np.zeros(3, dtype=int)
    ):
        raise RuntimeError("Event indices must start at zero within every split")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_dir / "selected_event_predictions.csv", index=False)
    print(output.groupby(["split", "encoder"]).size().to_string())


if __name__ == "__main__":
    main()
