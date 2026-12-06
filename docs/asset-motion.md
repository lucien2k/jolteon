# Baked animation operations

Pass these operations to `asset edit SOURCE MESH JOB.json OUT`. They create ordinary translation, rotation and scale curves. Positions use model-space metres, time ranges use seconds and angles use degrees. The default bake rate is 24 Hz. Source key times are included, even between sampling ticks. Ordered constraints see the results of earlier operations.

```json
[
  {"op":"duplicate_clip","source":"idle","clip":"idle_grip"},
  {"op":"ik","clip":"idle_grip","chain":["UpperArm","Forearm","Hand"],"target":{"socket":"grip"},"pole":[0,0,1],"weight":1,"fps":60}
]
```

- `ik` names three successive joints. Give a model-space point, a named `joint`, or a named `socket` as the target. Joint and socket targets accept a local `offset` for a prop landmark. `effector_offset` identifies a landmark in the end joint's coordinates. The pole is a model-space direction. Unreachable targets stop at the chain's reach. The wrist/ankle retains its original world orientation at full weight.
- `look_at` takes `joint`, a joint-local `axis`, `target`, optional `limit_degrees` and `weight`. Both reaching operations accept `start` and `end`.
- `foot_lock` takes `chain`, `pelvis`, `pole` and `contact`. A contact specifies the end `joint`, a local landmark `offset`, the ground plane's unit `up` direction and `ground` offset, plus height and speed thresholds. The optional model-space `surface_velocity` accounts for a moving surface in an in-place clip. During contact the landmark follows its anchor and the pelvis moves if full extension cannot reach it. A `preserve_passing` object with the opposing `joint` and a model-space travel `axis` anchors a planted interval at its original passing time. Pass the same contact objects in the `contacts` array of a `sample` request to measure interval times and horizontal slide.
- `retarget` accepts `scale_by_limb: true` in its joint map to scale each joint's translation offset by the corresponding rest-length ratio. An ordered `constraints` array accepts IK specs without the `op`, `clip` or `fps` fields. Constraint targets use the destination skeleton.
- `root_motion` takes `hips`, `root`, `in_place`, an optional `up` axis and local measurement `offset`. Set `create_root: true` and supply a new root name when the existing root also carries the body's rotation. Existing joints, skin palettes, inverse binds and tracks retain their joint associations. The motion extras are horizontal endpoint displacement in `actorTravelMeters`, cumulative path length in `travelDistanceMeters`, and average `groundSpeedMetersPerSecond`. An in-place take has zero extracted travel.
- `mirror_clip` creates `name` across the model-space plane through the origin with normal `plane`. Supply disjoint left/right joint-name `pairs`. Reflection applies to motion relative to each joint's rest transform.
- `blend_clips` combines `clip` with `other` into `name`. A `crossfade` ramps across `start` and `end`. An `additive` layer applies the other pose relative to its rest pose in that window. Both accept `weight`.
- `loop_fix` spreads the endpoint correction over the final `window` seconds and marks the clip looping.
- `reduce_keys` simplifies linear channels within `position_m` and `angle_degrees`. It checks model-space transforms against the source at baked times, source keys and interval midpoints, retaining the original channel if accumulated error exceeds either tolerance. Step and cubic channels retain their interpolation.
- `time_warp` takes strictly increasing `points` of `[source_seconds,destination_seconds]`, starting at zero and covering the source duration. It remaps independent time streams and rescales cubic derivatives at each knot.

Comparison reports include peak positional and angular errors per joint and their timestamps.
