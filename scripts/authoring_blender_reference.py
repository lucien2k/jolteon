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

# Reference whole-mesh edits using Blender's native bmesh operators. Uniform
# cubes also have matching area- and angle-weighted corner normals.
from mathutils import Matrix, Vector
mesh_cases = {"source_revision": bpy.app.build_hash.decode()}
def cube():
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    return bm

def dimensions(bm):
    return [max(v.co[i] for v in bm.verts)-min(v.co[i] for v in bm.verts) for i in range(3)]
def capture(name,bm):
    bm.normal_update()
    mesh_cases[name] = dict(vertices=len(bm.verts),faces=len(bm.faces),
                            triangles=sum(len(f.verts)-2 for f in bm.faces),
                            dimensions=dimensions(bm),volume=bm.calc_volume(signed=True))
    bm.free()
bm=cube();capture("box",bm)
bm=cube();bmesh.ops.triangulate(bm,faces=list(bm.faces));capture("triangulate",bm)
bm=cube();bmesh.ops.reverse_faces(bm,faces=list(bm.faces));capture("flip",bm)
bm=cube();bmesh.ops.reverse_faces(bm,faces=list(bm.faces));bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));capture("recalculate_normals",bm)
bm=cube();bmesh.ops.transform(bm,matrix=Matrix.Diagonal(Vector((2.,3.,4.,1.))),verts=list(bm.verts));capture("transform",bm)
bm=cube();bmesh.ops.duplicate(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces));bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0001);capture("weld",bm)
bm=cube();bmesh.ops.bevel(bm,geom=list(bm.edges),offset=.1,segments=1,affect='EDGES');capture("bevel",bm)
bm=cube();bmesh.ops.translate(bm,verts=list(bm.verts),vec=Vector((1.,0.,0.)));bmesh.ops.mirror(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),matrix=Matrix.Identity(4),axis='X',merge_dist=.0001);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));capture("mirror",bm)
bm=cube();dups=bmesh.ops.duplicate(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces))["geom"];bmesh.ops.translate(bm,verts=[v for v in dups if isinstance(v,bmesh.types.BMVert)],vec=(2,0,0));capture("join",bm)
bm=cube();bm.normal_update();mesh_cases["weighted_corner"]=sorted(abs(v) for v in next(iter(bm.verts)).normal);bm.free()
bm=bmesh.new();bmesh.ops.create_grid(bm,x_segments=1,y_segments=1,size=.5);capture("plane",bm)
for primitive,top in [("cone",0),("cylinder",1)]:
    bm=bmesh.new();bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=16,radius1=1,radius2=top,depth=1);capture(primitive,bm)
bm=bmesh.new();bmesh.ops.create_uvsphere(bm,u_segments=16,v_segments=8,radius=1);capture("sphere",bm)
bpy.ops.mesh.primitive_torus_add(major_segments=16,minor_segments=8,major_radius=1,minor_radius=.25)
bm=bmesh.new();bm.from_mesh(bpy.context.object.data);capture("torus",bm)
destination.with_name("blender-4.5-mesh-reference.json").write_text(json.dumps(mesh_cases,indent=2)+"\n")
