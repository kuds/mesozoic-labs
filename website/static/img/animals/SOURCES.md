# Animal model plates

The catalog model plates show each animal’s `home` keyframe with studio lighting. The framing scales each model independently.

The Allosaurus plate shows its standing keyframe in MuJoCo 3.10.0. The walking video uses the same anatomical model with live floor contacts. [Model source](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/allosaurus_fragilis/anatomical/assets/allosaurus_fragilis_anatomical.xml)

The anatomical Compsognathus plate shows physics and visual revision 3, rendered in MuJoCo 3.10.0. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/50208916d4e3266b58b005c972d2915ae8c89f08/environments/compsognathus_longipes/anatomical/assets/compsognathus_longipes_anatomical.xml)

The anatomical Brachiosaurus plate shows the `home` keyframe of physics revision 7 and visual revision 6 in MuJoCo 3.10.0. The evidence diagram uses a 1600 × 800 transparent plate with the animal centered at 720 pixels tall. Its perspective camera looks at (0, 0, 1.5) m from 4.886 m away, at azimuth 103.68° and elevation −8.93°. The rotating views and 3D specimen use the same model. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/brachiosaurus_altithorax/anatomical/assets/brachiosaurus_altithorax_anatomical.xml) · [Evidence and reconstruction](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/BRACHIOSAURUS_ANATOMICAL_REFERENCE.md)

The anatomical Velociraptor plate shows the home pose of physics revision 5 and visual revision 6, rendered in MuJoCo 3.10.0. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/185b2f5964b20335d6515a694df3b412eb6361ce/environments/velociraptor_mongoliensis/anatomical/assets/velociraptor_mongoliensis_anatomical.xml)

The Stegosaurus plate shows the standing pose of the specimen-scale reference model, rendered in MuJoCo 3.10.0. The walking clip follows the same model for ten simulated seconds, with the bars beneath it showing measured foot loads above 1% of body weight. [Source model and recording code](https://github.com/mesozoic-labs/mesozoic-labs/tree/93fe00ad606068056ff08607cce2cf3888010ded/examples/stegosaurus_stenops)

The anatomical Tyrannosaurus card and rotating views show the `home` keyframe of physics revision 13 and visual revision 7 in MuJoCo 3.10.0. The card is a 1600 × 800 photograph of the turntable's opening view, and `render_turntables.py tyrannosaurus_rex-anatomical` makes both. The 3D explorer uses the same pose at model scale. The skin is a lighter copy of a life-size adult sculpted in Blender. The walking film shows one simulated trial of the scripted walk, and `python -m environments.tyrannosaurus_rex.scripts.render_review film` records it. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/tyrannosaurus_rex/anatomical/assets/tyrannosaurus_rex_anatomical.xml) · [Life-size adult](https://github.com/mesozoic-labs/mesozoic-labs/blob/3833e91338a06d42bf0765108b35c0bfe16c59f3/art/tyrannosaurus_rex/sculpt/README.md) · [Measurements and evidence](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/TREX_ADULT_PROPORTIONS_2026_12.md)

The anatomical Dibothrosuchus plate and rotating views show the `home` keyframe of physics revision 4 and visual revision 4 in MuJoCo 3.10.0. The card is cropped from the opening frame of the turntable. The 3D explorer uses the same pose at model scale. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/dibothrosuchus_elaphros/anatomical/assets/dibothrosuchus_elaphros_anatomical.xml) · [Measurements and reconstruction](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/DIBOTHROSUCHUS_ANATOMICAL_REFERENCE.md)

The Compsognathus robot plate was rendered in MuJoCo 3.17.0. The robot includes Open Duck Mini hardware meshes. [Source revision](https://github.com/mesozoic-labs/mesozoic-labs/tree/4b86f5c6fec8d1b427ba86c1c9a7cc11855ec875/environments) · [Upstream license](https://github.com/mesozoic-labs/mesozoic-labs/blob/4b86f5c6fec8d1b427ba86c1c9a7cc11855ec875/environments/compsognathus_longipes/robot/references/LICENSE_Open_Duck_Mini)

The 60 cm Triceratops robot plate shows the `home` keyframe of the robot model `triceratops_horridus/robot` (physics and visual revision 1), rendered in MuJoCo 3.10.0 under the rotating views' studio lighting from a three-quarter view. The model is derived from the build's 60 cm option C model with the 128 mm upper foreleg. [Source model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/triceratops_horridus/robot/assets/triceratops_horridus_robot.xml) · [Derivation and provenance](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/environments/triceratops_horridus/README.md)

The adult Triceratops card and its rotating views show the neutral standing pose rendered in MuJoCo 3.10.0. The real-time replay follows the same model through standing and walking under its scripted controller. [Adult model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/triceratops_horridus/anatomical.xml) · [Walking study and measurements](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/triceratops_horridus/README.md)

The 75 cm robot plate is a crop from the original design study. [Original study figure](https://github.com/mesozoic-labs/mesozoic-labs/blob/84a13e1e7729ff4e92f1376db6464975836b3bcc/hardware/triceratops_design_study/models/preview.png)

## Rotating views

The *Nanaimoteuthis haggarti* plate shows the 8 m swimming model at rest. The paired fins sit beside the mantle and the eight arms trail behind it. Body proportions and surface colors are design choices. The swimming replay on the specimen page uses the recorded poses and center-of-mass tracks from the scripted trials. [Source model, measurements and replay](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/nanaimoteuthis_haggarti/README.md)

The *Keuppia levante* plate shows the tabletop robot in its unloaded reference pose, with the deck hidden to reveal the eight arms. The tendon replay marks the driven arm’s tip in two camera views. Each specimen has its own camera scale. [Source model, measurements and replay](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/keuppia_levante/README.md)

The Animals collection and specimen pages use 30-second camera orbits rendered from each model’s reference pose in MuJoCo 3.10.0. Each orbit has a light and dark H.264 version and a transparent WebP poster made from the opening frame. A keyframe every half second keeps the video responsive when visitors drag to change the view. The anatomical and robot Compsognathus views use their respective models, including the robot hardware meshes credited above. The Triceratops robot's view uses its robot model.

To regenerate all rotating views, install the repository’s rendering dependencies and an FFmpeg build with libx264, then run this command from the repository root.

```sh
python -m tools.render_turntables
```

## Triceratops scale comparison

The two transparent profiles show neutral standing poses in a level, orthographic side view. Each image is cropped from the tip of the tail to the tip of the brow horn and from the lowest foot surface to the crown of the frill. The adult model spans 7.19 m in this view. The selected 60 cm robot spans 1.20 m and its frill reaches 0.60 m above the soles. The rubber pads have a lighter studio finish so they remain visible on the dark background. [Adult reference model](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/examples/triceratops_horridus/anatomical.xml) · [60 cm option C model with roll ankles](https://github.com/mesozoic-labs/mesozoic-labs/blob/7bfeef5334d0d7484e5428f1b77d2d1847d35c8c/hardware/triceratops_build/sim/generated/trike60_C_closed_ankleroll.xml) · [60 cm dimensions and build report](https://github.com/mesozoic-labs/mesozoic-labs/blob/7bfeef5334d0d7484e5428f1b77d2d1847d35c8c/hardware/triceratops_build/sim/REPORT_60CM.md)

## Homepage Triceratops images

The current robot is shown standing on the capsule soles selected on 22 November 2026. The full-size JPEG is the [original simulation still](https://github.com/mesozoic-labs/mesozoic-labs/blob/0a4ce5e9c60ccfabbd7f77110082a73e4744b01d/hardware/triceratops_build/renders/stills_60cm_capsule_2026-11-22/robot_side.jpg). The [render notes](https://github.com/mesozoic-labs/mesozoic-labs/blob/0a4ce5e9c60ccfabbd7f77110082a73e4744b01d/hardware/triceratops_build/renders/README.md) describe the pose and model. The homepage’s `-800` images are half-width versions of that JPEG and the adult profile above. Run `python -m tools.render_turntables triceratops-anatomical` to regenerate the adult turntables, card and both sizes of its orthographic profile.
