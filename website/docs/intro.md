---
sidebar_position: 1
slug: /
---

# Welcome to Mesozoic Labs

**Mesozoic Labs** designs physical robots inspired by Mesozoic animals. We start with anatomy, then develop robot models where a build is feasible. All current movement trials take place in simulation.

## What is Mesozoic Labs?

These docs cover the simulation tools behind the [animal collection](/animals). We use articulated MuJoCo models to study how animals walk, swim and control their limbs. In water, a giant finned octopus steers with paired fins. On a dry tabletop, a smaller octopus robot curls one arm with three tendons. Both trials have replays and measurements in [Aquatic models](/docs/aquatic-models).

The [fossil record](/docs/fossil-record) links each species to its specimens and published research, with notes on how the lab reconstructs the animal.

## Key Features

- **Physics-Based Models** - Articulated MuJoCo models inspired by Mesozoic animals
- **Reinforcement Learning** - PPO and SAC algorithms for training locomotion
- **Behavior Recipes** - Models train the behaviors in their own stage graph, including hold and locomote, declared in `configs/<species>/<embodiment>/stages.toml`
- **Nine training models across seven species** - Anatomical models of T-Rex, Velociraptor, Brachiosaurus, Dibothrosuchus, Compsognathus, Allosaurus and Triceratops, plus the Compsognathus robot and the 60 cm Triceratops robot. Each model has a species and an embodiment (`anatomical` or `robot`)
- **Sim-to-Real Roadmap** - Planned hardware, system-identification, and transfer experiments; not yet validated
- **Open Source** - Fully open codebase for research and education

The [animal collection](/animals) also includes scripted [Triceratops](/animals/triceratops) and [Stegosaurus](/animals/stegosaurus) studies alongside the [Nanaimoteuthis swimmer](/animals/nanaimoteuthis_haggarti) and [Keuppia tabletop model](/animals/keuppia_levante).

## Training catalog and published policy results

The model pages render observation and action dimensions, compiled-model facts,
current curriculum stages, and published result summaries from the generated
species catalog. Each stage row shows its recipe label (hold, recover or locomote),
whether it is a published deliverable, and the parent it warm-starts from;
published results list one row per deliverable, headlined by the metric its
gate kind certifies:

- [Velociraptor mongoliensis (Anatomical)](/docs/models/velociraptor_mongoliensis/anatomical)
- [Tyrannosaurus rex (Anatomical)](/docs/models/tyrannosaurus_rex/anatomical)
- [Brachiosaurus altithorax (Anatomical)](/docs/models/brachiosaurus_altithorax/anatomical)
- [Dibothrosuchus elaphros (Anatomical)](/docs/models/dibothrosuchus_elaphros/anatomical)
- [Compsognathus longipes (Anatomical)](/docs/models/compsognathus_longipes/anatomical)
- [Compsognathus longipes (Robot)](/docs/models/compsognathus_longipes/robot)
- [Allosaurus fragilis (Anatomical)](/docs/models/allosaurus_fragilis/anatomical)
- [Triceratops horridus (Anatomical)](/docs/models/triceratops_horridus/anatomical)
- [Triceratops horridus (Robot)](/docs/models/triceratops_horridus/robot)

No training result summary is published at present: the historical ladder runs,
which had no per-deliverable records and were marked unverified, were
deleted with the hunt nodes their last stage trained (decision D-D59), and
their schema is retired (decision D-D63). A published result certifies at
least one deliverable and lists one row per deliverable it records, and
each model page lists the provenance available for its run.

## Quick Links

- [Getting Started](/docs/getting-started/installation) - Set up your development environment
- [Animals](/animals) - Explore anatomical models, robot designs and movement studies
- [Behavior Recipes](/docs/training/recipes) - Train hold, recover and locomote on one certified trunk
- [Training](/docs/training/ppo) - Learn how to train your own dinosaur
- [GitHub](https://github.com/mesozoic-labs/mesozoic-labs) - View the source code

## Project Status

The project is actively under development. Core infrastructure includes
automated curriculum training, TensorBoard logging, and evaluation metrics.
See the repository roadmap for planned work, including hardware and sim-to-real
experiments that have not yet been validated.
