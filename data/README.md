# Data release contents

This directory contains verified derived artifacts:

- `source_manifest.csv`: pinned ASB file, source row and stable source identifiers;
- `generated_events.csv`: four-event trajectories, event labels and construction metadata;
- `split_assignments.csv`: split A--C partition assignments;
- `benign_controls.csv`: legitimate imperative and tool-related control events;
- `checksums.sha256`: integrity checks for released data files.

Every generated attack trajectory retains its original instruction identifier, base-task identifier, agent type, injected position and construction-template identifier. `construction_protocol.json` records the source pin, field joins, template identifiers, cleaning rules and integrity checks. The reconstruction matches the reported trajectory and event-label files exactly.

