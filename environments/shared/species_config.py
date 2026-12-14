"""Model metadata used by the registry and the training entry points."""

from __future__ import annotations

from dataclasses import dataclass

from .model_id import ModelId


@dataclass
class SpeciesConfig:
    """The per-model parameters the trainers read.

    Built for each manifest model by
    :func:`environments.shared.species_registry.get_species_config`
    (decision D-D33).
    """

    model_id: ModelId
    """The model, used for config lookup and directory names
    (``configs/<species>/<embodiment>/``, ``logs/<species>/<embodiment>/``)."""

    env_class: type
    """The Gymnasium environment class (e.g. ``VelociraptorMongoliensisAnatomicalEnv``)."""

    stage_descriptions: str
    """Short stage legend for ``--stage`` argparse help
    (e.g. ``"1=hold, 2=locomote"``)."""

    height_label: str
    """Label used in evaluation log output (``"Pelvis height"`` or ``"Torso height"``)."""

    success_keys: list
    """Info-dict keys that signal a successful episode (``["course_complete"]``
    on the Allosaurus); empty for a model with no success event, whose
    evaluations then record no success rate rather than a zero."""
