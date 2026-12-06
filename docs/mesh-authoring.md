# Mesh editing

Run an ordered JSON array with `asset edit SOURCE MESH JOB OUTPUT`. The MCP `asset` tool accepts the same command and an inline job. Distances are metres. Angles are degrees. Matrices are affine, column-major 4×4 arrays, including translation in the last column. A failed operation reports its index and publishes no output.

## Selectors

Omitting `select` selects the entire mesh. A selection resolves its faces, edges and vertices against the current topology when used. Name a reusable selector with `{"op":"select","name":"rim","select":{"prefix":"rim_"}}`, then refer to it as `{"named":"rim"}`.

| Selector | Result |
| --- | --- |
| `"all"`, `{"faces":["top"]}`, `{"prefix":"rim_"}`, `{"material":0}` | Whole mesh, listed face IDs, face-name prefix or material slot. |
| `{"island":"top"}` | Faces connected by shared edges. |
| `{"normal":{"direction":[0,1,0],"degrees":25}}` | Faces inside the angular cone. |
| `{"box":{"min":[-1,0,-1],"max":[1,2,1]}}` | Vertices inside the box, fully contained edges and faces. |
| `"boundary"`, `{"sharp":45}` | Open edges or two-sided edges exceeding the angle, with their incident vertices and faces. |
| `{"union":[A,B]}`, `{"intersection":[A,B]}`, `{"difference":[A,B]}` | Set operations resolved independently for each element kind. |

## Surface operations

| Operation | Fields and behaviour |
| --- | --- |
| `transform`, `flip`, `triangulate`, `recalculate_normals` | All take `select`. Transform takes `matrix` and uses inverse-transpose normal transport. Flip reverses every corner channel. Triangulation names triangles `FACE_tN`. Recalculation orients edge-connected faces consistently and uses signed volume for the outward orientation. |
| `weighted_normals` | Area and corner-angle weights. `sharp_angle` sets the maximum smoothing angle and `favor_large_faces` adds area emphasis. For the Blender flat-shaded Face Area modifier followed by Shade Smooth by Angle, use `post_smooth_angle`. Optional `face_order` gives the original face order for cyclic fan orientation when the angle uses custom polygon normals. |
| `mirror` | Plane `normal` and signed `offset`, optional `weld_distance`, `flip_uv` and `joint_remap` mapping source joint names to destination names. Adds reflected faces with prefix `mirror_`. |
| `weld` | `distance` merges selected positions, retaining separate face corners and removing collapsed loops. The lowest surviving vertex supplies its position and vertex attributes. |
| `join`, `separate` | Join takes `meshes` by name, consumes them and prefixes incoming face IDs. Separate accepts `by:"material"` or `"island"` and leaves the current mesh addressable. |
| `bevel` | Positive `width`, optional `segments` (1–64) and edge selector. Produces inset faces, chamfer strips and closed corner patches on two-sided edges. |
| `bisect` | Plane `normal`, optional `offset`, `keep` (both, positive, negative) and `cap` on a discarded side. Crossing edges get interpolated vertex and corner attributes. |
| `fill_holes`, `solidify` | Fill closed boundary loops up to optional `max_edges`. Positive shell `thickness` offsets an inner copy opposite the source normals and connects boundary rims. |
| `smooth`, `shrinkwrap` | Smooth accepts `iterations`, `factor` in [0,1] and `pin_boundary` (default true). Shrinkwrap uses the closest surface of the named `target` mesh and optional normal `offset`. |
| `boolean`, `remesh` | Boolean accepts another closed `target` mesh and `mode` (union, difference, intersection). Voxel remesh takes `cell_size` (16–160 cells on the longest side), optional `smooth` passes and `project`. Generated surfaces transfer material, UVs, corner normals, colours, weights and morphs using the source surface. UV discontinuities mark new seams. |

## Procedural geometry

`primitive`, `sweep`, `pipe`, `lathe` and `cable` accept optional `build` settings. `prefix` determines generated face names, `replace` clears the current mesh first, `matrix` places the result, and `material` selects the slot. UV scale is `pixels_per_meter / resolution`. Generated positions are unskinned and have no morph offsets.

| Operation | Fields |
| --- | --- |
| `primitive` | `shape` is box, plane, sphere, cylinder, cone or torus. Box and plane use `size` as full XYZ extents. Revolved shapes use `radius`, `height`, `top_radius`, `minor_radius`, `sides` and `rings` as applicable. The default axis is +Y. |
| `sweep` | `path`, `profile`, optional `steps`, `caps`, `twist` and endpoint `scale:[a,b]`. Profiles are circle (radius, sides), rectangle (width, height), l or i sections (width, height, thickness), or polygon (points, closed). Frames use minimal rotation between path tangents. |
| `pipe` | Circular sweep with `path`, `radius`, optional `sides`, `steps`, `caps`. Each longitudinal rail accumulates its own arc length for UV mapping through bends. |
| `cable` | `start`, `end`, total arc `length`, `radius`. Optional `up`, `segments`, `sides`. Slack follows a catenary with the given endpoints and length. |
| `lathe` | `profile` is a list of [radius, axial height] pairs. Optional `closed` connects last to first, `axis`, `origin`, `degrees` and `segments`. Axial profile points share a single vertex and full rotations share the seam ring. |
| `array` | `count` includes the source when repeating the active mesh. Set `source` to another mesh to make all copies in the active mesh. `placement` supports `{"line":{"offset":[x,y,z]}}`, `{"radial":{"axis":[x,y,z],"origin":[x,y,z],"degrees":360}}` and `{"path":{"path":PATH,"steps":8}}`. Optional `select`, `prefix`, `weld_distance`. |

The [pipe-run example](../examples/pipe-run.json) makes two filleted bends, a revolved flange and eight radially repeated bolts. It can replace the initial mesh in a new asset.

A polyline path is a list of XYZ points or `{"point":[x,y,z],"radius":0.2}` for a filleted interior corner. A cubic path is `{"bezier":[[P0,P1,P2,P3],...]}` with shared segment endpoints. A profile uses an externally tagged object, for example `{"circle":{"radius":0.1,"sides":24}}`.

## Static collision

Use `collision_hull` for one convex hull. Its `max_vertices` range is 4–256 and defaults to 16. Use `collision_box`, `collision_capsule` and `collision_sphere` for simple primitives. An oriented box uses `oriented:true` and principal axes.

`collision_decompose` runs tiered V-HACD. It retests with finer voxels, keeps cut points near the source surface, gives planar patches thickness, and adds convex patches where triangles remain uncovered. It picks the attempt with the smallest measured worst distance. The returned `production` report includes tier, attempts, tolerance, outward distance, outward 95th percentile, uncovered distance and pass status. Distance fields ending in `_cm` are centimetres at `placement_scale`, which defaults to 1.

| Tier | Tolerance | Target voxel edge | Hull budgets per attempt |
| --- | --- | --- | --- |
| `natural` | 30 cm | 60 cm | 16, 48, 128 |
| `exterior` (default) | 10 cm | 30 cm | 32, 96, 256 |
| `interior`, `platform` | 5 cm | 15 cm | 64, 128, 256 |
| `clutter` | One bounding box | — | 1 |

The default clutter cutoff is 60 cm across the largest dimension. Set `clutter_max_cm:0` to disable automatic clutter classification. Optional `max_hulls` (1–256), `max_vertices` (4–256, default 256) and `concavity` (0–1) override the tier budgets for constrained exports. A `rules` object supports `default_tier`, ordered case-insensitive substring matches in `tiers:[{"match":"door","tier":"interior"}]`, `clutter_max_cm`, `skip` and `skip_actors`. Use `actor` for actor-specific exclusions. A rules exclusion reports `production.skipped` and writes zero hulls.

The default names are `UCX_BASE_NN`, `UBX_BASE_NN`, `UCP_BASE_NN` and `USP_BASE_NN`. An explicit `name` is supported. GLB preserves the meshes, and `export-lods` writes named collision siblings in FBX. The edit report includes each name, vertex count and volume, summed hull volume, signed source volume magnitude and the maximum distance of a selected vertex outside the hull union in metres. The report also bounds the maximum gap over the entire rendered surface. The lower bound uses samples and the upper bound uses convexity over adaptively subdivided surface triangles. A gap between the reported bounds gives the remaining uncertainty.
