"""Generate parity data for mesh operations using the pinned reference Blender."""
import json
import sys
from pathlib import Path

import bmesh
import bpy

if bpy.app.version != (4, 5, 0):
    raise ValueError("Use the Blender 4.5.0 reference build")
source, destination = map(Path, sys.argv[sys.argv.index("--") + 1:])
mesh = json.loads(source.read_text())["meshes"][0]
bm = bmesh.new()
verts = [bm.verts.new(p) for p in mesh["positions"]]
uv_layers = [bm.loops.layers.uv.new(f"UV{i}") for i in range(2)]
faces = {}
for name, data in mesh["faces"].items():
    face = bm.faces.new([verts[i] for i in data["vertices"]])
    faces[name] = face
    for loop_index, loop in enumerate(face.loops):
        for channel, layer in enumerate(uv_layers):
            loop[layer].uv = data["uv"][channel][loop_index]
bm.normal_update()
edge = bm.edges.get((verts[2], verts[3]))
edge.seam = True
_, new_vertex = bmesh.utils.edge_split(edge, verts[2], 0.25)
bm.normal_update()
result = {
    "source_revision": bpy.app.build_hash.decode(),
    "split_position": list(new_vertex.co),
    "split_seams": sum(edge.seam for edge in new_vertex.link_edges),
    "incident_faces": {}
}
for name, face in faces.items():
    loop = next(loop for loop in face.loops if loop.vert == new_vertex)
    result["incident_faces"][name] = {
        "uv": [list(loop[layer].uv) for layer in uv_layers],
        "normal": list(face.normal),
    }
out = bmesh.ops.extrude_discrete_faces(bm, faces=[faces["branch"]])["faces"][0]
bmesh.ops.translate(bm, verts=out.verts, vec=(0, 0, 0.2))
bm.normal_update()
result["after_extrude"] = {
    "faces": len(bm.faces),
    "vertices": len(bm.verts),
    "cap_normal": list(out.normal),
}
bm.free()
destination.write_text(json.dumps(result, indent=2) + "\n")
