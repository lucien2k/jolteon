# Editing a bound skeleton

Run an ordered job using `jolteon asset edit SOURCE.jasset MESH JOB.json REVISED.jasset`. The following example adds a feather beneath joint 2, moves the wing rest pivot, and blends vertex 41 between joints 2 and 4. It assumes a four-joint initial skeleton.

```json
[
  {"op":"bone","bone":{"name":"feather","parent":2,"translation":[0,0,0.08]}},
  {"op":"set_rest","joint":"wing","translation":[0.14,0.02,0.01]},
  {"op":"weight","vertex":41,"influences":{"2":0.25,"4":0.75}}
]
```

`bone` appends a joint without renumbering the existing skeleton. The parent index must already exist. A child inherits that parent's bind space on each mesh. A new root binds in model space. Existing vertices keep their influences until a weight edit changes them. `bind` remains the explicit command to assign the entire selected mesh to one joint.

`set_rest` accepts a joint name or index and any subset of local translation, XYZW unit rotation and XYZ scale. The parent and descendant local transforms are retained, so a change in a parent's rest transform moves its descendants in model space. The edit adjusts each affected explicit inverse bind so the skin keeps its previous rest shape on every mesh. Implicit binds are still derived from the skeleton. Animation keys retain their joint-local values. Re-author any keys that should follow the new pivot.

A job can contain one `weight` per affected vertex and one `set_curve` per channel. Each input is checked locally, then the resulting asset is checked before publication. Use up to four nonnegative influences per vertex with a positive sum. Invalid jobs leave a pre-existing output intact.

For a skin whose intended bind pose differs from its default joint transforms, use `set_inverse_bind` on the selected mesh after the rest edit. Supply the joint name or index in `bone` and a finite invertible affine matrix in glTF column-major order. For example, `{"op":"set_inverse_bind","bone":"wing","matrix":[1,0,0,0,0,1,0,0,0,0,1,0,-0.14,-0.02,-0.01,1]}` changes the wing's inverse bind. Other joints and meshes preserve their existing binds. On a mesh with implicit binds the operation first materializes the skeleton's inverse rest matrices.
