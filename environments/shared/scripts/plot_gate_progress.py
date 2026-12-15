"""Plot a stage's ``gate_progress.npz`` mid-run, from a copy of its stage directory (a Drive download, say).

``generate_stage_artifacts`` draws the same figure into ``figures/gate_progress.png`` when the stage ends
(:func:`environments.shared.visualization.plot_gate_progress`).  This draws it from a stage directory at
any point: the declared bars come from its ``stage_config.json`` (``config.read_recorded_stage_config``,
the shared lenient reader), the model from the same record.  A ``[curriculum]`` key that decision D-D82
renamed (its third change, R3) is named on stderr: the record is read by the new names only, so where the
figure draws a bar from the key's replacement (:data:`FIGURE_BAR_KEYS`), that bar is not drawn and the note
says so.

The figure goes to the current directory by default (``gate_progress_<stage dir name>.png``), never into
the run: a result bundle's manifest hashes every file under the run directory
(``result_bundle/manifest.py``) and verification rejects a file it did not list, so a figure written
into a published run would make it fail verification. The destination must be outside every
directory holding ``provenance.json`` and outside the input stage, even for a downloaded copy.

Usage::

    python -m environments.shared.scripts.plot_gate_progress RUN/01_hold
    python -m environments.shared.scripts.plot_gate_progress RUN/01_hold --out /tmp/s60.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

#: The ``[curriculum]`` keys whose values the figure (:func:`environments.shared.visualization.plot_gate_progress`)
#: draws as bars: a renamed key's note says its bar is not drawn only when its replacement is one of these
#: (test_behavior_rename_r3 pins the set to the figure).
FIGURE_BAR_KEYS = frozenset({"max_sole_cop_fore_aft", "max_foot_cop_fore_aft", "min_clean_hold_lcb"})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("stage_dir", type=Path, help="the stage directory holding gate_progress.npz")
    parser.add_argument("--out", type=Path, default=None, help="the PNG to write (default: the current directory)")
    args = parser.parse_args(argv)
    stage_dir = args.stage_dir.resolve()
    if not (stage_dir / "gate_progress.npz").is_file():
        print(f"no gate_progress.npz in {stage_dir}", file=sys.stderr)
        return 1
    out = (args.out if args.out is not None else Path.cwd() / f"gate_progress_{stage_dir.name}.png").resolve()
    from environments.shared.result_bundle import ResultBundleError, refuse_output_inside_run

    try:
        refuse_output_inside_run(out, protected_dirs=[stage_dir])
    except ResultBundleError as exc:
        print(exc, file=sys.stderr)
        return 2
    from environments.shared.config import read_recorded_stage_config  # through file_io.read_json_object
    from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS, renamed_curriculum_key_message
    from environments.shared.model_id import ModelId

    record = read_recorded_stage_config(stage_dir) or {}
    curriculum = record.get("curriculum")
    if isinstance(curriculum, dict):
        # The figure is report-only, so a key decision D-D82 renamed (its third change, R3) is explained, not refused,
        # once; the note adds the bar only for a key whose replacement the figure draws as one.
        for key in sorted(set(curriculum) & set(RENAMED_CURRICULUM_KEYS)):
            note = f"{stage_dir / 'stage_config.json'}: {renamed_curriculum_key_message(key)}"
            if RENAMED_CURRICULUM_KEYS[key][0] in FIGURE_BAR_KEYS:
                note += "; its bar is drawn from the new key only, which this record does not set"
            print(note, file=sys.stderr)
    model_id = None
    if isinstance(record.get("species"), str) and isinstance(record.get("embodiment"), str):
        model_id = ModelId(record["species"], record["embodiment"])

    import matplotlib

    matplotlib.use("Agg")
    from environments.shared.visualization import plot_gate_progress

    figure = plot_gate_progress(
        stage_dir,
        curriculum_kwargs=curriculum if isinstance(curriculum, dict) else {},
        model_id=model_id,
        save_path=out,
        show=False,
    )
    if figure is None:
        print(f"gate_progress.npz in {stage_dir} holds no row to plot", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
