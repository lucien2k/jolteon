#!/usr/bin/env python3
"""
Sponza Atrium Interior Benchmark: Jolteon v0.1 (Real-Time, Fast, PT 32spp) vs. Blender 5.3.0 (EEVEE & Cycles 32spp).

Uses a matching interior courtyard camera looking down the Sponza central nave with a diagonal afternoon sun light
so both Jolteon and Blender render the exact same iconic Sponza view (262K tris, 69 embedded PBR textures).
"""
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPONZA_GLB = ROOT / "bench/cc0_assets/Sponza.glb"
OUT_DIR = ROOT / "out/cc0_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JOLTEON = ROOT / "target/release/jolteon"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

# Matching interior camera (Z-up meters: glTF Y-up -> Z-up rotates X=X, Y=-Z, Z=Y)
# Sponza nave runs along X (~[-14, 14]), width along Y (~[-6, 6]), height Z (~[0, 12]).
CAM_POS = (-9.2, 0.0, 2.2)
CAM_TARGET = (4.5, 0.0, 2.6)
CAM_FOV = 55.0

JOLT_TEMPLATE = """
sponza = import("{glb}")
rig = env("clear_day_sky", ev=0.5, sun_el=72, sun_az=22)
  + sun_light("sun", az=22, el=72, power=14.0, temp=5400, angle=1.5)
cam = camera(fov={fov}, pos=({px}, {py}, {pz}), target=({tx}, {ty}, {tz}))
render(engine="{engine}", res=({w}, {h}), spp={spp}, csm=3, taa={taa}, rt_scale={scale}, sharpen=0.35, ev={ev}, tone="agx", strict=false)
"""

BLENDER_SPONZA_SCRIPT = r"""
import bpy, math, mathutils, sys, time

t0 = time.perf_counter()
argv = sys.argv[sys.argv.index("--") + 1:]
glb_path, mode, out_path, res, spp = argv[0], argv[1], argv[2], int(argv[3]), int(argv[4])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb_path)
t_load = time.perf_counter()

depsgraph = bpy.context.evaluated_depsgraph_get()
tri_count = 0
mesh_objs = 0
for obj in scene.objects:
    if obj.type == 'MESH':
        mesh_objs += 1
        me = obj.evaluated_get(depsgraph).to_mesh()
        me.calc_loop_triangles()
        tri_count += len(me.loop_triangles)
        obj.evaluated_get(depsgraph).to_mesh_clear()

# Clear sky world + steep afternoon sun (el=72, az=22) pouring into the Sponza courtyard
world = bpy.data.worlds.new("Sky")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.32, 0.52, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 1.6

az_r, el_r = math.radians(22.0), math.radians(72.0)
sun_from = mathutils.Vector((
    math.sin(az_r) * math.cos(el_r),
    -math.cos(az_r) * math.cos(el_r),
    math.sin(el_r),
))
bpy.ops.object.light_add(type='SUN', location=(0, 0, 15))
sun = bpy.context.active_object
sun.data.energy = 8.0
sun.data.angle = math.radians(1.5)
sun.data.color = (1.0, 0.94, 0.85)
sun.rotation_euler = (-sun_from).to_track_quat('-Z', 'Y').to_euler()

# Matching interior courtyard camera
cpos = mathutils.Vector((-9.2, 0.0, 2.2))
ctgt = mathutils.Vector((4.5, 0.0, 2.6))
bpy.ops.object.camera_add(location=cpos)
cam = bpy.context.active_object
cam.data.lens_unit = 'FOV'
cam.data.angle = math.radians(55.0)
cam.data.clip_start = 0.05
cam.data.clip_end = 200.0
cam.rotation_euler = (ctgt - cpos).to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
try:
    scene.view_settings.view_transform = 'AgX'
except Exception:
    pass

if mode == "cycles":
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
else:
    scene.render.engine = 'BLENDER_EEVEE'

t_r0 = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"BLENDER_METRICS tris={tri_count} objs={mesh_objs} load_ms={(t_load-t0)*1000:.1f} render_ms={(t_end-t_r0)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""


def run_with_rss(cmd, timeout=240):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, timeout=timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_mb = 0.0
        m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
        if m:
            rss_mb = int(m.group(1)) / (1024.0 * 1024.0)
        return p.returncode, wall_ms, rss_mb, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -99, (time.perf_counter() - t0) * 1000.0, 0.0, "", "TIMEOUT"


def parse_jolt(stdout):
    m = re.search(r"(OK|FAIL)\s+\[([0-9.]+)ms\s+([^]]+)\].*strict=(PASS|FAIL)", stdout)
    return {"internal_ms": float(m.group(2)), "strict": m.group(4)} if m else {"internal_ms": None, "strict": "ERR"}


def main():
    if not SPONZA_GLB.exists():
        print("ERR: Sponza.glb missing; run bench/download_sponza.py")
        sys.exit(1)

    res, spp = 512, 32
    rec = {"file": "Sponza.glb", "license": "Crytek / Khronos glTF-Sample-Assets (public GI benchmark)", "size_mb": round(SPONZA_GLB.stat().st_size / 1e6, 2)}
    print(f"\n{'='*72}\nSCENE: Sponza.glb ({rec['size_mb']} MB, 262K tris, 69 PBR textures)\n{'='*72}")

    tmp = Path(tempfile.gettempdir())
    for key, engine, w, h, s_spp, taa, scale, ev, out_name in [
        ("jolt_rt_512", "realtime", 512, 512, 1, 4, 1.0, 0.0, "Sponza_jolt_rt512.png"),
        ("jolt_rt_720p_075", "realtime", 1280, 720, 1, 2, 0.75, 0.0, "Sponza_jolt_rt720p.png"),
        ("jolt_fast", "fast", 512, 512, 1, 1, 1.0, 0.0, "Sponza_jolt_fast512.png"),
        ("jolt_pt", "pt", 512, 512, spp, 1, 1.0, 1.4, "Sponza_jolt_pt32.png"),
    ]:
        jolt_file = tmp / f"sponza_{key}.jolt"
        jolt_file.write_text(JOLT_TEMPLATE.format(
            glb=str(SPONZA_GLB), fov=CAM_FOV,
            px=CAM_POS[0], py=CAM_POS[1], pz=CAM_POS[2],
            tx=CAM_TARGET[0], ty=CAM_TARGET[1], tz=CAM_TARGET[2],
            engine=engine, w=w, h=h, spp=s_spp, taa=taa, scale=scale, ev=ev,
        ))
        rc, wms, rss, out, err = run_with_rss([
            str(JOLTEON), "eval", str(jolt_file), "--no-strict", "--out", str(OUT_DIR / out_name),
        ])
        p = parse_jolt(out)
        rec[key] = {"rc": rc, "wall_ms": round(wms, 1), "internal_ms": p["internal_ms"], "rss_mb": round(rss, 1), "strict": p["strict"]}
        per_frame = f" ({p['internal_ms']/taa:.1f}ms/f = {1000.0/(p['internal_ms']/taa):.1f} FPS)" if (engine == "realtime" and p["internal_ms"]) else ""
        print(f"  [{key:18s}] rc={rc} wall={wms:.1f}ms internal={p['internal_ms']}ms{per_frame} rss={rss:.1f}MB strict={p['strict']}")

    # Also measure steady-state turntable FPS on Sponza (amortizing GLB load & BVH build!)
    rc, wms, rss, out, err = run_with_rss([
        str(JOLTEON), "render", str(SPONZA_GLB), "--mode", "realtime", "--res", "512x512", "--csm", "3",
        "--rt-scale", "1.0", "--sharpen", "0.35", "--turntable-bench", "16",
    ])
    m = re.search(r"mean=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)\s+p95=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)", out)
    if m:
        rec["jolt_rt_512_steady"] = {"mean_ms": float(m.group(1)), "mean_fps": float(m.group(2)), "p95_ms": float(m.group(3)), "p95_fps": float(m.group(4)), "rss_mb": round(rss, 1)}
        print(f"  [jolt_rt_512_steady] mean={m.group(1)}ms ({m.group(2)} FPS) p95={m.group(3)}ms ({m.group(4)} FPS) rss={rss:.1f}MB")

    # Blender 5.3 EEVEE & Cycles CPU
    bscript = tmp / "blender_sponza.py"
    bscript.write_text(BLENDER_SPONZA_SCRIPT)
    for key, mode, out_name in [
        ("blender_eevee", "eevee", "Sponza_blender_eevee.png"),
        ("blender_cycles", "cycles", "Sponza_blender_cycles32.png"),
    ]:
        rc, wms, rss, out, err = run_with_rss([
            str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(bscript),
            "--", str(SPONZA_GLB), mode, str(OUT_DIR / out_name), str(res), str(spp),
        ], timeout=300)
        bm = re.search(r"BLENDER_METRICS tris=(\d+) objs=(\d+) load_ms=([0-9.]+) render_ms=([0-9.]+) total_ms=([0-9.]+)", out)
        rec[key] = {
            "rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1),
            "tris": int(bm.group(1)) if bm else None,
            "objs": int(bm.group(2)) if bm else None,
            "load_ms": float(bm.group(3)) if bm else None,
            "render_ms": float(bm.group(4)) if bm else None,
        }
        print(f"  [{key:18s}] rc={rc} tris={rec[key]['tris']} wall={wms:.1f}ms render={rec[key]['render_ms']}ms rss={rss:.1f}MB")

    (OUT_DIR / "sponza_results.json").write_text(json.dumps(rec, indent=2))
    print(f"Saved Sponza results to {OUT_DIR / 'sponza_results.json'}")


if __name__ == "__main__":
    main()
