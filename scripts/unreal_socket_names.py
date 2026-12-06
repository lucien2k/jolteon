"""Restore authored socket names and grouped LOD sockets after static FBX import."""
import json
from pathlib import Path


def restore_socket_names(mesh, export_report):
    """Apply the Jolteon static FBX export report to its imported Unreal mesh."""
    import unreal

    asset = json.loads(Path(export_report).read_text(encoding="utf-8"))["asset"]
    sockets = asset["sockets"]
    mesh_names = {m["name"] for m in asset["meshes"]}
    grouped = any(f"{name}_LOD1" in mesh_names for name in mesh_names)
    invalid = '"\' ,/.:|&!~\n\r\t@#(){}[]=;^%$`'
    sanitized = {name: "".join("_" if c in invalid else c for c in name) for name in sockets}
    if len({s.casefold() for s in sanitized.values()}) != len(sockets):
        raise ValueError("socket names collide after Unreal's object name sanitization")
    changes = []
    for name, label in sanitized.items():
        if mesh.find_socket(name):
            continue
        socket = mesh.find_socket(label)
        if socket is None and not grouped:
            raise ValueError(f"{mesh.get_name()}: missing imported socket {label}")
        if sockets[name].get("parent"):
            raise ValueError(f"{name} is joint-relative; expected a static mesh socket")
        changes.append((socket, name))
    if changes:
        mesh.modify()
    for socket, name in changes:
        if socket:
            socket.modify()
            socket.set_editor_property("socket_name", name)
            continue
        # Interchange drops empty objects when collecting an FBX LOD group's meshes.
        transform = sockets[name]
        x, y, z = [100 * (v - p) for v, p in zip(transform["translation"], asset["pivot"])]
        qx, qy, qz, qw = transform["rotation"]
        sx, sy, sz = transform["scale"]
        socket = unreal.StaticMeshSocket(outer=mesh)
        socket.set_editor_property("socket_name", name)
        socket.set_editor_property("relative_location", unreal.Vector(x, z, y))
        socket.set_editor_property("relative_rotation", unreal.Quat(-qx, -qz, -qy, qw).rotator())
        socket.set_editor_property("relative_scale", unreal.Vector(sx, sz, sy))
        mesh.add_socket(socket)
    return len(changes)
