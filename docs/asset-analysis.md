# Lint and structural comparison

Run `asset lint SOURCE PROFILE.json [OUT.json]` on an editable asset, GLB or glTF. The version 1 profile maps rule names to inclusive `min` and/or `max` values and an `error` or `warning` severity. For example:

```json
{"version":1,"rules":{"triangles":{"max":20000,"severity":"error"},"open_edges":{"max":0,"severity":"warning"}}}
```

The report contains each rule's measured range, number of observations, offending elements and status. Rules without applicable elements report `not_applicable`. The CLI prints the report and exits 1 on an error-level finding. The MCP `asset` call marks that report as an error. Malformed input and invalid profiles are command errors.

| Rules | Measurement |
| --- | --- |
| `triangles`, `draw_vertices`, `lod_ratio` | Sum by render LOD, and each LOD's triangle count divided by the previous level. Draw vertices account for material boundaries, normals, tangents, UVs, morph normals and colours. |
| `materials`, `textures`, `texture_dimension` | Material slots, unique bound images, both image dimensions in pixels. |
| `structure`, `degenerate_faces`, `nonmanifold_edges`, `open_edges`, `winding`, `inside_out`, `loose_vertices`, `self_intersection` | Zero for clean elements and one for a finding. Winding checks edge direction. Inside-out checks signed volume on each closed component. Intersection samples up to roughly 4,096 triangles, looking for crossing non-adjacent faces. |
| `missing_uv`, `uv_range`, `uv_overlap`, `uv_padding`, `texel_density` | UV channel index in `channel` (default 0), target pixel `resolution` (default 1024) and island `padding` in pixels. Set UV coordinate limits to 0 and 1 for a single tile. Density is pixels per model metre. |
| `material_factors`, `missing_texture`, `texture_uv`, `unused_materials` | Factor range and per-element findings for missing or unreadable images, unavailable UVs and unused slots. |
| `joints`, `influences`, `unweighted`, `rest_scale_nonuniformity`, `rig_hierarchy` | Counts, unweighted-vertex findings, largest minus smallest absolute rest scale and joint/parent mismatches against the `template` asset. |
| `duration`, `loop_position_seam`, `loop_angle_seam`, `root_travel_error`, `unknown_joint_tracks` | Seconds, model-space endpoint error in metres/degrees on looping takes, horizontal root displacement error in metres, and invalid track indices. |
| `size`, `pivot_offset`, `lod_naming`, `collision_naming` | Longest render-bounds dimension, pivot-to-bounds-centre distance and convention findings. Dimensions are in metres. |
| `hull_count`, `hull_vertices`, `hull_volume`, `hull_coverage` | Collider count, vertices per collider, volume per collider in cubic metres, and each render vertex's distance to the union of convex collision shapes. |
| `missing_morphs`, `missing_sockets` | One finding per missing name in `names`. Morphs are checked per mesh. |

`asset diff LEFT RIGHT [OUT.json]` reports added, removed and changed meshes, counts, bounds, material and image hashes, joints, skin weights and clips. Identical topology permits direct vertex displacement measurement. Different topology uses bidirectional BVH nearest-surface queries on sampled triangles. Hashes identify changes within the report and use FNV-1a 64.

Both commands accept inline MCP jobs for their JSON parameters. File outputs use the host output root.
