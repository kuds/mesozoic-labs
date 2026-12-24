#!/usr/bin/env python3
"""
Passive viewer for the Triceratops horridus models.

Usage (from the repository root):
    python -m environments.triceratops_horridus.scripts.view_model --embodiment robot

Controls:
    - Mouse drag: rotate view
    - Scroll: zoom
    - Double-click: track body
    - Ctrl+drag: pan
    - Space: pause/unpause
    - Backspace: reset
    - Tab: toggle UI panels
"""

import argparse

from environments.shared.harnesses.viewer import ViewerConfig, view_model
from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.shared.species_names import embodiments_of

SPECIES = "triceratops_horridus"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embodiment", required=True, choices=embodiments_of(SPECIES), help="The model to view")
    model_id = ModelId(SPECIES, parser.parse_args().embodiment)
    # The robot stands 0.6 m tall, and the adult is 6.8 m long.
    distance, height = {"robot": (1.6, 0.25), "anatomical": (9.0, 1.1)}[model_id.embodiment]
    view_model(
        ViewerConfig(
            model_path=model_id.asset_path(ENVIRONMENTS_ROOT),
            species_name=str(model_id),
            height_label="Torso height",
            camera_distance=distance,
            camera_lookat_z=height,
        )
    )
