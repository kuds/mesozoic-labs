# Mesozoic art

The sources of a life-size adult T. rex, built in Blender from published measurements, and the tools that make and
export skins. The training model gets its body and its skin from this animal.

This folder is laid out to become a repository of its own.

## What is here

| Path | Contents |
| --- | --- |
| [`tyrannosaurus_rex/sculpt/`](tyrannosaurus_rex/sculpt/) | The scripts that build the animal, with the evidence behind its anatomy |
| `tyrannosaurus_rex/adult.xml`, `walk.npz`, `view.py` | The same animal in MuJoCo: a display model, its walk and a script to watch or film it |
| `tools/export_skin.py` | Exports a skin from Blender to MuJoCo |
| `tools/export_training_skin.py` | Turns the adult's skin into the light one that the training model wears |
| `tools/build_starter.py` | Builds a starter `.blend` from a skeleton exported by `mesozoic-labs` |

**Git ignores the large files**, about 120 MB together, because the scripts rebuild them:

| Path | Size | How to get it |
| --- | --- | --- |
| `tyrannosaurus_rex/tyrannosaurus_rex.blend` | 80 MB | [Build it](#build-the-large-files) |
| `tyrannosaurus_rex/demo_skin/` | 32 MB | [Export it](#export) from the `.blend` |
| `training_model/` | 9 MB | [Build it](#make-a-skin-for-the-training-model) from the training model |

A repository for this folder should store `.blend` files and textures in [Git LFS](https://git-lfs.com).

**The adult is not the training model.** The training model is the adult at 21% scale, with fewer joints and each foot
12 mm further out. A skin fits only the skeleton it was made on, so the adult has its own MuJoCo model. That model is
for looking at: it has no gravity, contacts or motors, and no trained policy can drive it.

## Set up

Install [Blender](https://www.blender.org/download/) 5.2 LTS or newer. The commands below run from this folder and
call `blender`. If your system does not find it, use the full path: on macOS
`/Applications/Blender.app/Contents/MacOS/Blender`, on Windows the path to `blender.exe`.

## Build the large files

```bash
python3.13 -m venv venv
venv/bin/pip install bpy==5.2.6 mujoco==3.10.0 numpy numba scipy scikit-image pillow
for step in form rig skin blend; do venv/bin/python tyrannosaurus_rex/sculpt/make.py $step build; done
cp build/animal.blend tyrannosaurus_rex/tyrannosaurus_rex.blend
```

This takes about five minutes on four cores. The [sculpt guide](tyrannosaurus_rex/sculpt/README.md) explains each step.
Then [export](#export) the skin, so that MuJoCo can show it.

## Watch the adult in MuJoCo

In a Python environment with `mujoco`, `imageio` and `imageio-ffmpeg`, such as the one for `mesozoic-labs` with its
`viz` extra (`pip install -e ".[viz]"` in the root of that repository):

```bash
cd tyrannosaurus_rex
python view.py                          # walk in a window
python view.py --film walk.mp4          # save the walk as a video
python view.py --film pose.png --still  # save a picture of it standing
```

On macOS, open the window with `mjpython view.py`. Add `--camera ahead` to film from the front. Close-ups of the face
look cleaner without shadows: press S in the window to turn them off.

The walk is animated, not simulated. Its speed, stride and foot placement come from studies of T. rex and of
tyrannosaur tracks. The sway of the body and tail is drawn by eye.

## Render the adult in Blender

Open `tyrannosaurus_rex.blend` and press F12. The scene is lit, and the Stage collection renders even while its eye
icon is off. Two cameras follow the walking animal: `camera_whole`, which renders, and `camera_face`. To switch, show
the Stage collection, select the other camera and choose View > Cameras > Set Active Object as Camera.

It uses Cycles on the CPU, where one picture takes several minutes. If you have a supported graphics card, turn it on
under Preferences > System and choose GPU Compute in the Render properties. For a quick look, lower the samples or the
resolution there.

The adult and the starter are organized the same way:

| Collection | Contents |
| --- | --- |
| Rig | The MuJoCo skeleton, one bone per body |
| Skin | The skin, weighted to the bones, unwrapped and textured. Everything here is exported |
| Reference | A locked copy that the exporter can take missing bone weights from |
| Stage | Adult only: ground, trees, sun and cameras |

Reference and Stage are hidden while you work. Click the eye icon in the Outliner to show them.

The adult's rig has two animations. To switch, click the skeleton, open the Animation workspace, change Dope Sheet to
Action Editor and pick one from the list:

- `range_of_motion` moves each joint through its range, with markers that name the joint. Use it to check how a
  sculpt deforms at the hips, knees and neck. It is active when you open the file.
- `recorded_motion` is the walk. Set the end frame to 204 to play it. Render > Render Animation saves the frames in a
  `render` folder beside the file. Without a graphics card, all 204 can take a day or more.

## Change a skin

1. Choose `range_of_motion` and go to frame 1, where the skeleton is at rest.
2. **Sculpt.** Both ways keep the bone weights and the UV map:
   - Adult: sculpt the mesh directly, with Dyntopo off and without Remesh. The hide already has 200,000 vertices, and
     a Multires modifier on it runs out of memory on a 16 GB computer.
   - Starter: add a Multires modifier to a mesh in **Skin**, move it above the Armature modifier and set its
     *Quality* to 2, which needs half the memory. Save, press Subdivide two or three times and sculpt. The export
     uses the modifier's *Level Viewport*.
3. **Paint.** Use Texture Paint mode. Each mesh already has an image connected to **Base Color**.
   MuJoCo's renderer ignores normal and roughness maps, so paint wrinkles and scales into the color.
   Save the image, or pack it with Image > Pack, before you close Blender.

   The adult's hide has two color images. Blender renders `hide_color`, with the scales added as bumps. MuJoCo gets
   `hide_mujoco`, in the node named `MuJoCo`, which has the shading of scales and folds painted in. Paint a change
   into both.
4. Return to Object Mode, save and export.

Git does not keep a `.blend` in this folder, so back up any file you have painted or sculpted by hand.

Leave the bones where they are and keep their names. They must match MuJoCo.

You can also replace, split, join or delete the meshes. Each needs:

- one material, with a Principled BSDF whose Base Color is a plain color or an image. To give MuJoCo a different
  image, put it in an Image Texture node named `MuJoCo`. It needs no connection
- a UV map, if it has an image. *UV > Smart UV Project* makes one. Untick *Correct Aspect*
- an Armature modifier that points to `rig`, and vertex groups named after the bones. If a tool dropped
  all the groups, the export tells you and can copy them from the nearest point on the reference copy

To turn a node-based material into an image, add an Image Texture node with a new image of up to about
4096 x 4096, leave that node selected, and press Bake in the Render properties. The starter is set to bake
color only. Then connect the new node to Base Color.

MuJoCo smooths shading across a mesh but not across UV seams, so a coarse mesh can show a faint crease
there. Put seams on the belly and inner legs, or subdivide. If a part looks inside out in MuJoCo, use
*Mesh > Normals > Recalculate Outside*.

## Export

In Blender's Scripting workspace, open `tools/export_skin.py` and press the play button (Run Script). It
writes a `demo_skin` folder beside the `.blend`, or shows what to fix. To copy missing weights, first set
`FILL_WEIGHTS = True` at the top of the script. From a terminal, where `--fill-weights` does the same:

```bash
blender tyrannosaurus_rex/tyrannosaurus_rex.blend --background --python-exit-code 1 \
    --python tools/export_skin.py -- --output tyrannosaurus_rex/demo_skin
```

`adult.xml` picks up the new skin the next time you run `view.py`. It lists the three meshes by name, so if you add,
rename or remove one, change its `<skin>`, `<material>` and `<texture>` lines too.

To adjust the highlights, set the custom properties `mujoco_specular` and `mujoco_shininess` on the
material, each from 0 to 1. The exporter saves them in `skin.json`; copy them to the `<material>` lines of `adult.xml`.

## Update the skin of the training model

The training model wears a light copy of the adult's skin: 37,400 triangles and a 1024 x 1024 hide texture, 2.4 MB in
all. After you change the adult, export its skin as above, then:

```bash
venv/bin/python tools/export_training_skin.py tyrannosaurus_rex/tyrannosaurus_rex.blend \
    ../environments/tyrannosaurus_rex/anatomical/assets/tyrannosaurus_rex_anatomical.xml \
    ../environments/tyrannosaurus_rex/anatomical/assets/skins --textures tyrannosaurus_rex/demo_skin
```

Then record the new skin: raise the T. rex's `visual_revision` in `configs/plant_versions.toml` and run these in the
root of `mesozoic-labs`. The last one takes a few minutes.

```bash
python -m environments.shared.plant_contract --write
python -m environments.shared.species_catalog
python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write
```

A skin changes only the look, so trained policies keep working.

## Make a skin for the training model

To design a different skin, start from a `.blend` of the training model. In the root of `mesozoic-labs`, with its
[environment](https://github.com/kuds/mesozoic-labs#getting-started) active:

```bash
python -m environments.shared.scripts.demo_skin rig --species tyrannosaurus_rex \
    --embodiment anatomical --output art/training_model/rig.npz
cd art
blender --background --factory-startup --python-exit-code 1 --python tools/build_starter.py -- \
    training_model/rig.npz training_model/starter.blend
```

Change `training_model/starter.blend` as described above, [export](#export) it to `training_model/demo_skin` and look
at it from the root of `mesozoic-labs`:

```bash
python -m environments.tyrannosaurus_rex.scripts.view_model --embodiment anatomical \
    --skin art/training_model/demo_skin
```

On macOS, use `mjpython` instead of `python` for this command.

If the training model's skeleton changes, MuJoCo refuses the old skin and names the bodies that moved. Export
the skeleton again, build a starter under a new name and move your meshes over:

1. In the new file, delete the meshes in **Skin** and make that collection active.
2. Use File > Append to bring in your meshes from the old `.blend`. Their old rig comes along as `rig.001`.
3. In the Outliner, right-click `rig.001`, choose *ID Data > Remap Users* and pick `rig`. `rig.001` then disappears.
   If you append the meshes one at a time, do this for each extra rig.

The same commands make a starter for any other species that has a skin.
