#!/usr/bin/env python3
"""
Post-Fix Real-Time & Fast (EEVEE-Lite) vs. Blender 5.3.0 Headless EEVEE Benchmark across all 8 assets.

Split cleanly into `--part jolteon` (runs 100% inside zero-GPU sandbox) and `--part eevee`
(so Blender EEVEE can be measured both inside sandbox and with host Metal GPU access if blocked).
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "bench/cc0_assets"
OUT_DIR = ROOT / "out/cc0_bench_rt_eevee"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JOLTEON = ROOT / "target/release/jolteon"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

ASSETS = [
    ("WaterBottle.glb", "CC0-1.0", 4510, "object"),
    ("Lantern.glb", "CC0-1.0", 5394, "object"),
    ("AntiqueCamera.glb", "CC0-1.0", 20066, "object"),
    ("SheenChair.glb", "CC0-1.0", 39936, "object"),
    ("ToyCar.glb", "CC0-1.0", 108936, "object"),
    ("bmw27_cpu.blend", "CC0-1.0", 228316, "blend"),
    ("Sponza.glb", "Crytek/Khronos", 262267, "sponza"),
    ("cube_diorama.blend", "CC0-1.0", 2209614, "blend"),
]

SPONZA_JOLT_TEMPLATE = """
sponza = import("{glb}")
rig = env("clear_day_sky", ev=0.5, sun_el=72, sun_az=22)
  + sun_light("sun", az=22, el=72, power=14.0, temp=5400, angle=1.5)
cam = camera(fov=55.0, pos=(-9.2, 0.0, 2.2), target=(4.5, 0.0, 2.6))
render(engine="{engine}", res=({w}, {h}), csm=3, taa={taa}, rt_scale={scale}, sharpen=0.35, tone="agx", strict=false)
"""

BLENDER_EEVEE_HARNESS = r"""
import bpy, math, mathutils, sys, time

t0 = time.perf_counter()
argv = sys.argv[sys.argv.index("--") + 1:]
asset_path, kind, out_path, res = argv[0], argv[1], argv[2], int(argv[3])

if kind == "blend":
    bpy.ops.wm.open_mainfile(filepath=asset_path)
    scene = bpy.context.scene
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=asset_path)

t_load = time.perf_counter()

if kind == "sponza":
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.32, 0.52, 0.88, 1.0)
        bg.inputs["Strength"].default_value = 1.6
    az_r, el_r = math.radians(22.0), math.radians(72.0)
    sun_from = mathutils.Vector((math.sin(az_r)*math.cos(el_r), -math.cos(az_r)*math.cos(el_r), math.sin(el_r)))
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 15))
    sun = bpy.context.active_object
    sun.data.energy = 8.0
    sun.data.angle = math.radians(1.5)
    sun.data.color = (1.0, 0.94, 0.85)
    sun.rotation_euler = (-sun_from).to_track_quat('-Z', 'Y').to_euler()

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
elif kind == "object":
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bmin = mathutils.Vector((1e18, 1e18, 1e18))
    bmax = mathutils.Vector((-1e18, -1e18, -1e18))
    for obj in scene.objects:
        if obj.type == 'MESH':
            me = obj.evaluated_get(depsgraph).to_mesh()
            for v in me.vertices:
                wp = obj.matrix_world @ v.co
                bmin.x = min(bmin.x, wp.x); bmin.y = min(bmin.y, wp.y); bmin.z = min(bmin.z, wp.z)
                bmax.x = max(bmax.x, wp.x); bmax.y = max(bmax.y, wp.y); bmax.z = max(bmax.z, wp.z)
            obj.evaluated_get(depsgraph).to_mesh_clear()
    center = (bmin + bmax) * 0.5 if bmin.x < 1e17 else mathutils.Vector((0, 0, 0))
    rad = max((bmax - bmin).length * 0.5, 0.1) if bmin.x < 1e17 else 0.5

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.18, 0.19, 0.22, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    for name, az, el, dist_m, energy, size_m in [
        ("Key", 38, 42, 3.2, 45.0 * rad * rad, 1.4 * rad),
        ("Rim", -138, 28, 3.0, 28.0 * rad * rad, 1.2 * rad),
    ]:
        az_r, el_r = math.radians(az), math.radians(el)
        pos = center + mathutils.Vector((math.sin(az_r)*math.cos(el_r), -math.cos(az_r)*math.cos(el_r), math.sin(el_r))) * (rad * dist_m)
        bpy.ops.object.light_add(type='AREA', location=pos)
        lo = bpy.context.active_object
        lo.name = name
        lo.data.energy = energy
        lo.data.size = size_m
        lo.rotation_euler = (center - pos).to_track_quat('-Z', 'Y').to_euler()

    az_r, el_r = math.radians(32), math.radians(22)
    fov_r = math.radians(45.0)
    dist = (rad / math.sin(fov_r * 0.5)) * 1.15
    cpos = center + mathutils.Vector((math.sin(az_r)*math.cos(el_r), -math.cos(az_r)*math.cos(el_r), math.sin(el_r))) * dist
    bpy.ops.object.camera_add(location=cpos)
    cam = bpy.context.active_object
    cam.data.lens_unit = 'FOV'
    cam.data.angle = fov_r
    cam.data.clip_start = max(dist * 0.002, 1e-4)
    cam.data.clip_end = max(dist * 20.0, 100.0)
    cam.rotation_euler = (center - cpos).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
elif scene.camera is None:
    bpy.ops.object.camera_add(location=(4, -6, 3))
    cam = bpy.context.active_object
    cam.rotation_euler = (mathutils.Vector((0,0,0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam

scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
try:
    scene.view_settings.view_transform = 'AgX'
except Exception:
    pass

t_r0 = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"EEVEE_METRICS load_ms={(t_load-t0)*1000:.1f} render_ms={(t_end-t_r0)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""


def run_with_rss(cmd, timeout=180):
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


def parse_rt(stdout):
    m = re.search(r"mean=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)\s+p95=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)", stdout)
    return {"mean_ms": float(m.group(1)), "mean_fps": float(m.group(2)), "p95_ms": float(m.group(3)), "p95_fps": float(m.group(4))} if m else None


def parse_fast(stdout):
    m = re.search(r"\[([0-9.]+)ms.*strict=(PASS|FAIL)", stdout)
    return {"internal_ms": float(m.group(1)), "strict": m.group(2)} if m else {"internal_ms": None, "strict": "ERR"}


def run_jolteon():
    out = {}
    tmp = Path(tempfile.gettempdir())
    for fname, lic, tris, kind in ASSETS:
        fpath = ASSETS_DIR / fname
        if not fpath.exists():
            continue
        stem = fpath.stem
        extra = ["--eval-blender"] if kind == "blend" else []
        print(f"\n=== JOLTEON: {fname} ({tris:,} tris) ===")
        rec = {"file": fname, "tris": tris, "license": lic}

        # 1. Fast / EEVEE-Lite 512x512
        if kind == "sponza":
            jf = tmp / "sponza_fast_eval.jolt"
            jf.write_text(SPONZA_JOLT_TEMPLATE.format(glb=str(fpath), engine="fast", w=512, h=512, taa=1, scale=1.0))
            cmd_fast = [str(JOLTEON), "eval", str(jf), "--no-strict", "--out", str(OUT_DIR / f"{stem}_jolt_fast.png")]
        else:
            cmd_fast = [str(JOLTEON), "render", str(fpath), *extra, "--mode", "fast", "--res", "512x512", "--tone", "agx", "--no-strict", "--out", str(OUT_DIR / f"{stem}_jolt_fast.png")]
        rc, wms, rss, stdout, _ = run_with_rss(cmd_fast)
        pf = parse_fast(stdout)
        rec["jolt_fast"] = {"rc": rc, "wall_ms": round(wms, 1), "internal_ms": pf["internal_ms"], "rss_mb": round(rss, 1), "strict": pf["strict"]}
        print(f"  Fast 512:      wall={wms:.1f}ms internal={pf['internal_ms']}ms rss={rss:.1f}MB strict={pf['strict']}")

        # 2. Real-Time 512x512 turntable (20 frames for <200K tris, 12 frames for heavier)
        nf = 12 if tris >= 200000 else 20
        rc, wms, rss, stdout, _ = run_with_rss([
            str(JOLTEON), "render", str(fpath), *extra, "--mode", "realtime", "--res", "512x512",
            "--csm", "3", "--rt-scale", "1.0", "--sharpen", "0.35", "--turntable-bench", str(nf),
            "--out", str(OUT_DIR / f"{stem}_jolt_rt512.png"),
        ])
        rt5 = parse_rt(stdout)
        rec["jolt_rt_512"] = {**(rt5 or {}), "rc": rc, "rss_mb": round(rss, 1)}
        if rt5:
            print(f"  RT 512:        mean={rt5['mean_ms']:.2f}ms ({rt5['mean_fps']:.1f} FPS) p95={rt5['p95_ms']:.2f}ms ({rt5['p95_fps']:.1f} FPS) rss={rss:.1f}MB")

        # 3. Real-Time 720p @ 0.75 scale + CAS turntable (12 frames)
        rc, wms, rss, stdout, _ = run_with_rss([
            str(JOLTEON), "render", str(fpath), *extra, "--mode", "realtime", "--res", "1280x720",
            "--csm", "3", "--rt-scale", "0.75", "--sharpen", "0.35", "--turntable-bench", "12",
            "--out", str(OUT_DIR / f"{stem}_jolt_rt720p.png"),
        ])
        rt7 = parse_rt(stdout)
        rec["jolt_rt_720p_075"] = {**(rt7 or {}), "rc": rc, "rss_mb": round(rss, 1)}
        if rt7:
            print(f"  RT 720p 0.75:  mean={rt7['mean_ms']:.2f}ms ({rt7['mean_fps']:.1f} FPS) p95={rt7['p95_ms']:.2f}ms ({rt7['p95_fps']:.1f} FPS) rss={rss:.1f}MB")

        out[fname] = rec

    (OUT_DIR / "jolteon_rt_fast.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_DIR / 'jolteon_rt_fast.json'}")


def run_eevee(tag: str):
    out = {}
    script = OUT_DIR / "blender_eevee_harness.py"
    script.write_text(BLENDER_EEVEE_HARNESS)
    for fname, lic, tris, kind in ASSETS:
        fpath = ASSETS_DIR / fname
        if not fpath.exists():
            continue
        stem = fpath.stem
        out_png = OUT_DIR / f"{stem}_blender_eevee_{tag}.png"
        print(f"\n=== BLENDER 5.3 EEVEE ({tag}): {fname} ({tris:,} tris) ===")
        rc, wms, rss, stdout, stderr = run_with_rss([
            str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(script),
            "--", str(fpath), kind, str(out_png), "512",
        ], timeout=120)
        m = re.search(r"EEVEE_METRICS load_ms=([0-9.]+) render_ms=([0-9.]+) total_ms=([0-9.]+)", stdout)
        rec = {
            "rc": rc,
            "wall_ms": round(wms, 1),
            "rss_mb": round(rss, 1),
            "load_ms": float(m.group(1)) if m else None,
            "render_ms": float(m.group(2)) if m else None,
            "total_ms": float(m.group(3)) if m else None,
        }
        print(f"  EEVEE ({tag}): rc={rc} wall={wms:.1f}ms load={rec['load_ms']}ms render={rec['render_ms']}ms rss={rss:.1f}MB")
        out[fname] = rec

    (OUT_DIR / f"blender_eevee_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_DIR / f'blender_eevee_{tag}.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["jolteon", "eevee"], required=True)
    ap.add_argument("--tag", default="host")
    args = ap.parse_args()
    if args.part == "jolteon":
        run_jolteon()
    else:
        run_eevee(args.tag)


if __name__ == "__main__":
    main()
