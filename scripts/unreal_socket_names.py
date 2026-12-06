"""Restore catalog socket names after Unreal Interchange imports a static FBX."""
import json
from pathlib import Path


def restore_socket_names(mesh, export_report):
    """Match existing imported sockets, preserve their transforms and restore source FNames."""
    report = json.loads(Path(export_report).read_text(encoding="utf-8"))
    names = list(report["asset"]["sockets"])
    invalid = '"\' ,/.:|&!~\n\r\t@#(){}[]=;^%$`'
    sanitized = {name: "".join("_" if c in invalid else c for c in name) for name in names}
    if len({s.casefold() for s in sanitized.values()}) != len(names):
        raise ValueError("socket names collide after Unreal's object name sanitization")
    changes = []
    for name, label in sanitized.items():
        socket = mesh.find_socket(name)
        if socket:
            continue
        socket = mesh.find_socket(label)
        if socket is None:
            raise ValueError(f"{mesh.get_name()}: missing imported socket {label}")
        changes.append((socket, name))
    if changes:
        mesh.modify()
        for socket, name in changes:
            socket.modify()
            socket.set_editor_property("socket_name", name)
    return len(changes)
