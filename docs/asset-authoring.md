# Native asset authoring in Jolteon

`jolteon asset` edits a versioned JSON source file and writes GLB, FBX and PNG. The native binary runs the geometry, UV, bake, rig and export operations in Rust. The reference build for comparison and legacy migration is Blender 4.5.0, revision `8cb6b388974a817afedf1317ce26f0c75aa5f181`.

## Run the foliage example

From the Jolteon checkout, build once and work in a fresh directory. Each command below starts a fresh process. The source and both edit jobs can be opened in a text editor. The second job revises the same branch across a UV seam.

```sh
cargo build --release --locked -p jolteon-cli --bin jolteon
jolteon_bin="$PWD/target/release/jolteon"
job_dir=$(mktemp -d)
cp examples/authoring/* "$job_dir/"
cd "$job_dir"
"$jolteon_bin" asset edit canopy.jasset Canopy rev1.json first.jasset
"$jolteon_bin" asset edit first.jasset Canopy rev2.json revised.jasset
"$jolteon_bin" asset edit revised.jasset Canopy lods.json assembled.jasset
"$jolteon_bin" asset inspect assembled.jasset
"$jolteon_bin" asset lightmap assembled.jasset Canopy 1 256 2
"$jolteon_bin" asset layout assembled.jasset Canopy 1 256 uv1.png
"$jolteon_bin" asset checker assembled.jasset Canopy 1 checker.png
"$jolteon_bin" asset review assembled.jasset 0 true collision.png
"$jolteon_bin" asset review assembled.jasset 1 false lod1.png
"$jolteon_bin" asset bake assembled.jasset Canopy_LOD1 revised.jasset Canopy 1 128 2 0.1 normal normal.png
"$jolteon_bin" asset bake assembled.jasset Canopy_LOD1 revised.jasset Canopy 1 128 2 0.1 ao ao.png
"$jolteon_bin" asset export assembled.jasset canopy.glb
"$jolteon_bin" asset export-lods assembled.jasset Canopy canopy-lods.fbx
```

Expected visual triangle counts are 4, 3 and 2. The separate box has 12 triangles. The editable source retains the two quads until simplification, stable face names, pivot and material slots. UV0 and UV1 retain different corner coordinates. Bark uses colour on UV0 and occlusion on UV1. The two-sided Leaves slot uses alpha masking. The FBX report identifies slots whose texture bindings travel in the GLB. [Example source and jobs](../examples/authoring)

See [mesh selection, modeling, curves and collision](mesh-authoring.md) for whole-mesh edit jobs. See [editable mesh attributes and exchange](asset-attributes.md) for morph targets, socket attachments, vertex colors and native file conversion.

## Available operations

| Workflow | Jolteon controls and behaviour |
| --- | --- |
| Mesh authoring | Start with `new` or `import`. Inspect with `mesh`, `face` and `vertex`. Jobs can move or insert vertices, add, replace or delete named polygons, split edges with corner interpolation, extrude a discrete face, change normals and set the export pivot. |
| UV authoring | Mark or clear seams, unwrap a face selection, set individual corner coordinates, translate, rotate or scale a connected island, set pixels per metre, equalise island densities and pack one atlas with a pixel margin. Append, copy or remove the last channel. The checker uses the selected UVs on the mesh. The layout draws them in 2D. `lightmap` checks bounds, area, overlap and padding only on the requested channel. |
| Materials and baking | Assign slots per face and edit scalar PBR factors, colour, normal, occlusion and metallic-roughness bindings. Each binding has an explicit UV channel. PNG and JPEG textures embed in GLB. `mask` combines a colour image with the red channel of an opacity image. `bake` projects a detail mesh onto a low mesh with a distance in metres, generates tangent-space normals or AO, and dilates edges by the requested pixel count. Use nonoverlapping target UVs. |
| Static LOD and collision | `simplify` edits the current mesh to a budget. `lod` creates a separately editable lower-detail mesh, preserving slot boundaries and corner attributes. An unreachable budget returns an error. `collision_box` fits the referenced vertices. `review` uses the base mesh's framing at every LOD and can overlay hull edges. |
| Characters | Jobs create parented joints with local rest transforms, bind vertices, set up to four numeric influences and normalise their weights. A `key` creates a named clip or revises a joint at the given time in seconds. `rig`, `clip` and `vertex` inspect editable values. `pose` evaluates the clip at a time and writes the deformed mesh for inspection. `reuse-rig` checks joint names, hierarchy and rest transforms and remaps weights, inverse binds and tracks into the template's joint order. Use `retarget` to transfer motion to a different rig and `playback` to review the clip as an animated PNG. |
| Batch input and output | `asset --input-root DIR --output-root DIR` resolves relative paths, including external texture and buffer references. Both default to the working directory, so pass paths relative to the roots. URI references in glTF files are percent-decoded. Files publish atomically. On filesystems without hard links, a new output is created exclusively and copied instead. Add `--overwrite` before the command to replace an existing output. JSON reports name omitted bindings, missing channels and unsupported inputs. A failed edit job publishes no partial revision. |

Each job is an ordered JSON array. In a `weight` operation, string keys in `influences` are zero-based joint indices. In a `key` operation, rotation is a unit quaternion in XYZW order and translation is joint-local. The schema and executable examples include the exact fields. [Edit definitions](../crates/jolteon-author/src/edit.rs) · [Rig, UV, file-access and topology examples](../crates/jolteon-cli/tests/author.rs)

## Authoring through MCP

Call the `asset` tool with `{"command":"help"}` to list every native command and its argument order. Each element of `args` is a separate string, including numbers and paths with spaces. The result text contains the CLI's JSON report and warnings. Examples of tool arguments:

```json
{"command":"icon","args":["helmet.glb","1024","--az","55","--el","20","--roll","-30","helmet.png"]}
```

```json
{"command":"playback","args":["sway.jasset","Canopy","sway","24","front","256","sway.png"]}
```

For mesh edits, animation curves and other commands with JSON jobs or specs, pass a file under the input root or include its contents in `jobs`. The following arguments create a revised clip entirely through MCP:

```json
{"command":"edit","args":["sway.jasset","Canopy","changes.json","revised.jasset"],"jobs":{"changes.json":[{"op":"duplicate_clip","source":"sway","clip":"sway-variant"}]}}
```

Job documents are local to one call. Model and texture paths still resolve through the server input root. The host sets `JOLTEON_INPUT_ROOT`, `JOLTEON_OUTPUT_ROOT` and `JOLTEON_OVERWRITE`. To use one operation's output as the next operation's input, configure the output directory inside the input root or use the same root for both. The existing `inspect` tool inspects the current render scene. To inspect a file, use `asset` with command `inspect` and the asset path.

## Inventory icons

Render a square, transparent RGBA PNG from one item in its authored pose. The default is a 256 px three-quarter view. For a small inventory tile, preview at 64 px. Paths follow the same input-root, output-root and overwrite rules as other asset commands.

```sh
jolteon asset icon helmet.glb helmet-icon.png
jolteon asset icon helmet.glb front 64 helmet-tile.png
jolteon asset icon helmet.glb 2048 helmet-large.png
jolteon asset icon helmet.glb 1024 --az 55 --el 20 --roll -30 helmet-angled.png
```

Inputs can be editable `.jasset`, binary `.glb` or `.gltf` with local resources. All visible LOD 0 parts of the item share one orthographic frame, with collision hulls excluded. The longest projected dimension occupies 87.5% of the square. Choose `three-quarter`, `front`, `side`, `back` or `top` and an integer size from 16 to 2048. Item materials supply the colour under fixed studio lights. Partial alpha along silhouette edges lets the tile background show through.

Adjust any axis in degrees. `--az` orbits around the item (0° front, 90° side). `--el` sets the camera height angle (−90° directly below, 90° directly above). `--roll` tilts the item clockwise on the tile; negative values tilt it counterclockwise. Each flag overrides just that angle of the selected view. The renderer fits the rotated silhouette before export. The JSON report includes the resulting angles.

## Animation editing and playback

From the example directory above, these commands build a skinned canopy with a stepped translation, cubic rotation and independently timed scale. The PNG is animated and can be played in a browser. Each frame uses the same camera, framed for the whole clip.

```sh
"$jolteon_bin" asset edit canopy.jasset Canopy animation.json sway.jasset
"$jolteon_bin" asset playback sway.jasset Canopy sway 24 sway.png
"$jolteon_bin" asset export sway.jasset sway.glb
```

For a front or side review, pass the view and square image size before the output path. Jolteon renders the frames in Rust. FFmpeg can encode the resulting animation as an H.264 video.

```sh
"$jolteon_bin" asset playback sway.jasset Canopy sway 24 side 512 sway-side.png
ffmpeg -ignore_loop 1 -i sway-side.png -c:v libx264 -pix_fmt yuv420p -movflags +faststart sway-side.mp4
```

The following edit job moves only the translation key, removes the intermediate scale key, trims the clip to half a second, and enables repetition. Times are in seconds. Trimming rebases the first sample to zero and samples both cut boundaries. A trim clears the old loop setting. Playback repeats exactly the authored interval, so the artist controls whether the last pose meets the first. The GLB carries the loop preference in animation extras as `jolteonLoop`. Other players have their own repeat controls.

```json
[
  {"op":"move_key","clip":"sway","bone":0,"path":"translation","time":0.5,"to":0.6},
  {"op":"delete_key","clip":"sway","bone":0,"path":"scale","time":0.25},
  {"op":"trim_clip","clip":"sway","start":0.25,"end":0.75},
  {"op":"loop_clip","clip":"sway","enabled":true}
]
```

Omitting `path` moves or deletes all channels keyed at that instant on the selected joint. An occupied destination fails the edit. `set_curve` authors a complete channel. Each key has a time and value, plus `incoming` and `outgoing` derivatives per second for cubic curves. Rotation arrays use XYZW. The samplers support `STEP`, `LINEAR` and `CUBICSPLINE` on translation, rotation and scale. Rotation sampling uses spherical interpolation for linear keys and normalised quaternion Hermite interpolation for cubic keys. A cubic rotation trimmed between authored keys can gain intermediate keys to retain the shape after normalising the new endpoints. Version 1 editable sources with combined keys open directly. Saving a revised character writes version 2 curves. [Complete edit job](../examples/authoring/animation.json) · [glTF interpolation rules](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-c-interpolation)

### Revise and measure a clip

From the example directory, run these commands after creating `sway.jasset`. The edit job duplicates the clip with its loop setting, then changes one translation key on the named joint. The report lists the changed times and before/after scalar values and tangents. Other channels, components and key times are preserved.

```sh
"$jolteon_bin" asset edit sway.jasset Canopy sway-variant.json revised-sway.jasset
"$jolteon_bin" asset sample revised-sway.jasset sway-variant sway-sample.json
"$jolteon_bin" asset compare revised-sway.jasset Canopy sway sway-variant sway-compare.json sway-review.png > sway-review.json
```

```json
[
  {"op":"duplicate_clip","source":"sway","clip":"sway-variant"},
  {"op":"patch_component","clip":"sway-variant","joint":"stem","path":"translation","axis":"x",
   "keys":[{"time":0.5,"value":0.4}]}
]
```

`patch_component` matches existing key times in seconds. Set `incoming` or `outgoing` to replace the corresponding derivative of a cubic key. Omitted derivatives retain their original values. Translation and scale have XYZ components. Quaternion rotation has XYZW components and each edited key must still be a unit quaternion. Use `set_curve` for a complete rotation or a new timeline. The `bone` field in `set_curve`, `key`, `move_key` and `delete_key` accepts a joint name or its existing numeric index. Duplicate destinations, repeated patch times and missing keys fail the job before publication.

A sample request specifies a rate and the joints to return. Frames contain seconds and position arrays ordered by `joint_order`. Set `transforms` to true for column-major 4×4 affine matrices. Sampling includes time zero and the exact authored endpoint, including for loops. Each joint has sampled minimum, maximum and peak-to-peak XYZ position in metres. Model space uses the editable source origin and right-handed Y-up axes. Supply `relative_to` to express the samples in the named joint’s local axes, including its scale. A singular reference transform produces an error.

```json
{"fps":120,"joints":["Hips","LeftFoot","RightFoot"],
 "crossings":[{"first":"LeftFoot","second":"RightFoot","axis":"z"}]}
```

Crossings are estimates of when the signed separation of two joints along an axis changes sign. Times are linearly interpolated between samples. An exact zero plateau counts once if the two sides have opposite signs. Loop reports also include the interval from the last event to the first event of the next cycle. Foot-passing events measure cadence; ground contact requires a separate measurement.

### Compare two clips

The `compare` command renders both panels on a shared seconds timeline using one camera fitted to their combined motion. For clips with different durations, the shorter one holds its final pose. The options file selects the render rate, square panel size, and view (`front`, `side`, or `three-quarter`). Optional fields include two panel labels (defaulting to clip names), `passes` for the number of repetitions, `half_speed`, and a `measure` request with its own sample rate. By default, comparisons measure all joints at the video sampling rate in model space.

```json
{"fps":24,"size":384,"view":"front","labels":["Previous","Revised"],"passes":2,
 "half_speed":true,"measure":{"fps":120,"joints":["stem"]}}
```

The JSON report on stdout includes each clip’s measurements, the XYZ range differences (after minus before), and each joint’s maximum synchronized position difference and its time. The report always uses authored seconds. Half speed affects the presentation time only. A looping pass omits the repeated endpoint; a longest non-looping clip also shows its final pose. MP4 uses constant-rate frames, so an off-grid last interval rounds up to a frame. PNG preserves the fractional last interval.

Choose `.png` for native APNG. Choose `.mp4` to stream the native RGBA frames directly to an installed `ffmpeg` with `libx264` in an absolute directory on the host PATH. The optional encoder receives the rendered pixels over stdin. Jolteon writes the labeled output through the same scoped, atomic publication path as other exports. Save the returned JSON beside the video to keep its measurements.

```sh
"$jolteon_bin" asset compare revised-sway.jasset Canopy sway sway-variant sway-compare.json sway-review.mp4 > sway-review-mp4.json
```

### Transfer motion to a different skeleton

`retarget` writes a new clip on the destination character, keeping that character's geometry, rest pose, skin weights and existing clips. The map uses source joint names as keys and destination joint names as values. Map anatomical counterparts explicitly. Optional `alignment` is a unit quaternion from source to destination model axes. Optional `translation_scale` scales displacement in metres. Both default to identity.

```json
{"joints":{"Hips":"Pelvis","Spine":"Spine01","Head":"Head"},"translation_scale":1.0}
```

```sh
"$jolteon_bin" asset retarget source.jasset walk target.jasset joints.json transferred_walk 30 result.jasset
"$jolteon_bin" asset export result.jasset animated-character.glb
```

Transfer bakes model-space changes in joint orientation relative to rest, local translation offsets and local scale ratios. The sampling rate is specified in frames per second. Source key times and the sides of step transitions are included. Unmapped destination joints inherit their parents' motion and retain their local rest transforms. The JSON report names unmapped animated source joints. This is forward-kinematic transfer. Foot locking and other IK constraints require a separate solve.

## Exchange and reimport

For a rig or animation revision that must retain the original draw vertices, export against the same self-contained GLB used for import:

```sh
jolteon asset export-rig revised.jasset original.glb revised.glb
```

The reference supplies the primitive order, indices, vertex attributes, material definitions and embedded image bytes. Revised weights are mapped back onto every original draw vertex, including UV and normal splits. Rest transforms, bind matrices and clips come from the editable source. A surface or material edit requires ordinary `export`. The reference must have one scene, embedded images and buffers, at most four influences per vertex, and a distinct mesh for each skinned instance. Existing joint names must remain. Use the original GLB on successive revisions because the exporter retains its binary data and appends the new rig and animation data.

The editable coordinate system and GLB use right-handed Y-up metres. Export places the chosen pivot at the origin. A GLB includes indexed triangles, material slots, all authored UV channels, embedded PBR textures and, for a character, the joint hierarchy, inverse binds, up to four weights and translation, rotation and scale animation. Normals use a MikkTSpace frame from the normal texture's selected UV channel. Use `export-mesh` to write a single visual mesh.

For static geometry, `export-lods` writes binary FBX 7.4 in Z-up centimetres. It emits a single LOD group with `Name`, `Name_LOD1`, `Name_LOD2` in numerical order, plus a sibling `UBX_Name_00` for a box. The FBX preserves slot names and UV layers. Use the GLB for PBR materials and bind those materials by slot name on the static mesh.

For Unreal Engine 5.8, the intended import recipe is to import the group FBX as a static mesh with **Import Mesh LODs** enabled, retain the authored collision and UVs, and bind the named materials. On a revision, overwrite the same exchange file and reimport the existing static mesh. Check the pivot, channel assignments, lightmap coordinate index, all three LODs and simple collision. For a character, import the skeletal GLB and its animation and select the matching project skeleton. In-editor import, reimport, LOD transitions, foot contact and project skeleton binding still need verification. Epic documents FBX 2020.2 as its importer version. The independent FBX round trip used Blender 4.5.0. [Epic LOD import](https://dev.epicgames.com/documentation/en-us/unreal-engine/importing-static-mesh-lods-using-fbx-in-unreal-engine) · [Epic static meshes and collision](https://dev.epicgames.com/documentation/en-us/unreal-engine/fbx-static-mesh-pipeline-in-unreal-engine)

## Migration and scope

The editable importer reads triangle primitives in the active glTF 2.0 scene. Supported joint transforms include translation, rotation and scale. Animated ancestors and nonuniformly scaled helper nodes are retained in the joint hierarchy. Mesh primitives must have common UV channel counts. Sparse accessors and required extensions outside this subset produce errors. Optional material extensions, morphs, extra influences and unsupported animation channels produce diagnostics. Native CPU shading supports texture-specific UV channels. The native GPU backend currently requires primary UVs.

Convert legacy FBX or evaluated procedural `.blend` assets to GLB once on a reference machine. Meshes, supported PBR inputs, skinning and baked linear joint tracks survive within the importer's subset. Keep the original for modifiers, Geometry Nodes, constraints, linked libraries and shader graphs. Their editable procedural graphs and Blender's interactive sculpting and weight-painting tools are outside this implementation. Numerical weight editing and the batch operations above run directly in Jolteon.

## Blender source and build dependencies

Recreate the exact reference source with the following commands.

```sh
git clone --depth 1 --branch v4.5.0 https://github.com/blender/blender.git blender-4.5.0
git -C blender-4.5.0 rev-parse HEAD
```

| Rust implementation | Blender 4.5 source and scope |
| --- | --- |
| [blender.rs](../crates/jolteon-author/src/blender.rs) | BMesh face normals from `bmesh_polygon.cc`, edge split from `bmesh_mods.cc`, discrete face extrusion from `bmo_extrude.cc`, and deform-weight normalisation from `deform.cc`. Adapts the editable position, seam, UV, face and weight layers. |
| [blender.rs](../crates/jolteon-author/src/blender.rs) and [uv.rs](../crates/jolteon-author/src/uv.rs) | Non-rotating `pack_islands_alpaca_turbo` from `geometry/intern/uv_pack.cc` and the uniform-scale branch of `uv_parametrizer_average`. Jolteon fits pixel margins to the requested atlas and uses the Rust `uvunwrap` solver for unwrapping. |
| [fbx.rs](../crates/jolteon-author/src/fbx.rs) | Static FBX geometry, normal, material and UV layer conventions from `scripts/addons_core/io_scene_fbx/export_fbx_bin.py`. The Rust writer assembles the LOD group and collision hierarchy. |

Source-adapted routines carry Blender's GPL-2.0-or-later notices. This workspace is distributed under GPL-3.0-or-later. The reference generator records Blender's split position, incident corner UVs, seams, extrusion topology and cap normal. Normal test runs read the committed golden data. [Pinned Blender tree](https://github.com/blender/blender/tree/8cb6b388974a817afedf1317ce26f0c75aa5f181) · [Reference generator](../scripts/authoring_blender_reference.py) · [Reference data](../crates/jolteon-cli/tests/blender-4.5-reference.json)

The native build uses Cargo, Rust and a platform linker. The CPU renderer supplies PNG and baseline JPEG decoding. Direct authoring dependencies include Serde, serde_json, glam, earcutr, meshopt-rs, uvunwrap, bevy_mikktspace, gltf, fbxcel, png, font8x8 and base64. The native file layer uses cap-std and cap-tempfile. The optional legacy bridge uses tempfile. Cargo.lock pins the full graph. After fetching dependencies, run `cargo test --workspace --all-features --locked --offline`. [Authoring manifest](../crates/jolteon-author/Cargo.toml) · [Lockfile](../Cargo.lock) · [Security review](security-review.md)

## Revising existing character rigs

Use the [rig edit operations](rig-edits.md) to extend an imported skeleton or adjust its rest pose. To replay a complete action, `delete_clip` removes the old channels, loop preference and extras. Subsequent `set_curve` operations in the same job authored under that name create the replacement. `set_clip_extras` replaces the clip’s glTF extras. For example, use `{"op":"set_clip_extras","clip":"roll","extras":{"groundSpeedMetersPerSecond":2.06}}`. Use `loop_clip` for the loop flag. Extras survive normal export, import and duplication. Emissive colour factors and texture bindings also survive character exchange.

`asset sample-surface SOURCE.jasset MESH CLIP REQUEST.json` samples the actual weighted vertices through the exact endpoint. A request such as `{"fps":120,"regions":{"toe":[14,15]}}` produces signed triangle volume in cubic metres and whole-mesh and regional bounds in model-space metres for each frame. Region indices refer to that editable mesh. Signed volume measures enclosed bulk for consistently wound closed surfaces. On open surfaces it depends on orientation and origin.

`asset compare-assets LEFT.jasset LEFT_MESH LEFT_CLIP RIGHT.jasset RIGHT_MESH RIGHT_CLIP OPTIONS.json OUT.png` renders independent revisions with the same framing and timing options as `compare`. It measures common joints by name, even if their indices changed. Supply a joint selection in the options to limit the report. For rigs whose names differ, such as a retarget source and target, add `"joint_map":{"LEFT_JOINT":"RIGHT_JOINT"}`; `measure` then uses left names and the map translates them for the right rig. Without a map or shared names, the panels still render and the report has a `no_shared_joints` warning in place of joint measurements. Both sources resolve their textures relative to their own asset paths under the input root.

For a takeoff, flight and landing sequence use `asset sequence SOURCE.jasset MESH OPTIONS.json OUT.png`. The options specify `fps`, `size`, `view`, a nonempty ordered `clips` array and optionally `stage` (a static .jasset under the input root) and `follow_joint` (a character joint). The actor carries each completed clip’s `actorTravelMeters` into the next clip. Review props stay in world space. Omitting the follow joint gives one fixed camera fitted to the full movement. Following keeps the camera distance constant while tracking the chosen joint. The file is a native APNG.

## Wearables that replace body regions

Armor is placed on a rigged body and never reshaped; each worn slot hides the body region beneath it. The three commands live in [wear.rs](../crates/jolteon-author/src/wear.rs).

`asset fit-wear BODY.jasset BODY_MESH PIECE.jasset SPEC.json OUT.jasset` copies a textured piece onto the body and skins it from the body's own weights. It keeps the piece's triangles, UVs, materials and images and changes only one placement per copy. The spec lists `joints` the piece may follow, one `copies` entry per copy (two for boots, gloves and sleeves) and optionally a `stance`. Placements:

| Placement | Use |
| --- | --- |
| `guide` | Robust affine fit to an earlier fit that shares the piece's UVs, for `side` left, right or all. `size` with `region` caps the piece's mean extent at a multiple of that region's, shrinking an oversized helmet about the head. |
| `foot` | Boots: sole on the floor, toe along the foot, uniform scale to `fit` times the foot's length. |
| `limb` | Sleeves: the piece's top at `start`, its bottom at `end`, girth `girth` times the limb's 90th-percentile radius; `mirror` for the right side. `cover` starts the top where the region does when that is above `start`, so a sleeve takes in a deltoid that reaches past the socket. |
| `span` | Shoulder yokes: width `fit` times the body's width across the first `band` of each upper arm. `top` with `rise` hangs the piece's top that far above the highest body vertex of those joints, instead of centring it on the sockets. |
| `box` | Trousers and coats: between the `bottom` and `top` joints, width and depth `fit` times the region's. |
| `matrix` | An explicit column-major 4x4. |

`stance` lists limbs to swing sideways before placing, so the body stands the way the piece was modelled; the piece is bound there and carried back to rest by its own weights. Each entry names the `joint` to swing, the `region` joints that give the limb's centre line, the `copy` that limb wears, two height `bands` of the placed copy to compare, `level` joints that keep their rest orientation, and `centre` to also line the limb up with the copy front to back: the limb swings until the gap between their middles is the same at nine heights (at most 12 degrees), and the copy slides by that gap. Trousers modelled upright then follow a pelvis carried ahead of the ankles instead of sitting behind the thighs. Straight trousers then follow splayed legs (`joint` the hip), and an upright boot follows a leaning shin while its foot stays flat (`joint` the knee, `level` the foot). List a parent before its child. The report gives each swing as `stance_degrees` and `pitch_degrees`.

`asset wear-regions BODY.jasset BODY_MESH SPEC.json OUT.json` lists the body vertices each slot replaces, by the joint that dominates each vertex, for a spec of `{slot: [joint]}`.

`asset coverage BODY.jasset BODY_MESH SPEC.json OUT.json` poses the body and the fitted `pieces` at rest and at each `[clip, seconds]` in `poses`, casts rays outward from behind every `hidden` vertex and reports the hidden area no piece covers, per pose and slot. `exposed_vertices` lists the hidden vertices that face an opening in any pose; keep those visible, drawn as undersuit and not as skin. Three options shape that list:

- `solid` names slots whose piece is a closed shape (gloves, boots). Their uncovered area is still reported, but no vertex is listed: a hand kept under a glove shows as fingers through its plates.
- `rim` also lists hidden vertices within that many metres of a listed one. An opening such as a collar is looked into at an angle, past body whose own normal still meets the piece.
- `deep` starts each ray from the middle of the body where it is thicker than twice `behind`, at most that far in. A piece sitting inside a heavy limb then counts as standing in for it; without this, trousers narrower than a thigh leave the thigh listed and drawn over them.


## Asset checks, animation solving and texture transfer

The CLI and MCP share the same signatures, scoped files and ordered jobs. See [lint and structural diff](asset-analysis.md), [baked animation operations](asset-motion.md) and [texture baking, channel tools and atlas](asset-textures.md). Run `jolteon version` to identify the build. Native command reports include that identity under `tool`.

### Keyframed facial expressions

One clip can drive a mesh's morph targets alongside its joint animation. To author a blink and a mouth opening, run `asset edit face.jasset Face performance.json performance.jasset` with this job. Replace the mesh and target names with those reported by `asset inspect`.

```json
[
  {
    "op": "set_morph_curve",
    "clip": "Greeting",
    "curve": {
      "targets": ["Blink", "MouthOpen"],
      "interpolation": "LINEAR",
      "keys": [
        {"time": 0, "value": [0, 0]},
        {"time": 0.1, "value": [1, 0.2]},
        {"time": 0.2, "value": [0, 0.6]},
        {"time": 0.5, "value": [0, 0]}
      ]
    }
  }
]
```

Times are seconds. Values follow the order in `targets`. Each mesh has one weight curve per clip, and setting it replaces the previous curve on that mesh. Unlisted targets keep their defaults. `STEP` holds a key until the next key, `LINEAR` interpolates between keys, and `CUBICSPLINE` uses matching `incoming` and `outgoing` derivative arrays in weight units per second. A facial-only clip needs no skeleton. Use `delete_morph_curve` with the clip name to remove the selected mesh's curve.

Inspect authored keys with `asset clip performance.jasset Greeting --morphs`. Use `sample-surface` for per-frame weights and selected vertex positions, `playback` for an animated preview, and `sequence` to string clips together. An explicit preview weight overrides that target's animation. `export` writes a standard glTF weights channel in the GLB. Each command also runs through the MCP `asset` tool.
