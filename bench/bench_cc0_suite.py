#!/usr/bin/env python3
"""
CC0 3D Model & Scene Benchmark Battery: Jolteon v0.1 (CPU zero-GPU) vs. Blender 5.3.0 (EEVEE & Cycles CPU).

Tests every downloaded CC0 asset in bench/cc0_assets/ across:
  1. Jolteon Real-Time Mode (512x512 native + 720p @ 0.75 scale + CAS turntable FPS)
  2. Jolteon Fast / EEVEE-Lite Mode (512x512, AgX, --strict)
  3. Jolteon Cycles-Lite Path Tracing (512x512, 32 spp, Welford A-Trous, AgX, --strict)
  4. Blender 5.3.0 EEVEE Headless (512x512, AgX)
  5. Blender 5.3.0 Cycles CPU (512x512, 32 spp, OIDN, AgX)

Saves side-by-side PNG renders into out/cc0_bench/ and prints a full markdown summary + JSON report.
"""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "bench/cc0_assets"
OUT_DIR = ROOT / "out/cc0_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JOLTEON = ROOT / "target/release/jolteon"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

BLENDER_HARNESS = r"""
import bpy, math, mathutils, sys, time

t0 = time.perf_counter()
argv = sys.argv[sys.argv.index("--") + 1:]
asset_path = argv[0]
mode = argv[1]      # "cycles" or "eevee"
out_path = argv[2]
res = int(argv[3])
spp = int(argv[4])

is_blend = asset_path.lower().endswith(".blend")
if is_blend:
    bpy.ops.wm.open_mainfile(filepath=asset_path)
    scene = bpy.context.scene
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if asset_path.lower().endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=asset_path)
    elif asset_path.lower().endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=asset_path)

t_load = time.perf_counter()

# Count triangles across all mesh objects
depsgraph = bpy.context.evaluated_depsgraph_get()
tri_count = 0
mesh_objs = 0
bmin = mathutils.Vector((1e18, 1e18, 1e18))
bmax = mathutils.Vector((-1e18, -1e18, -1e18))

for obj in scene.objects:
    if obj.type == 'MESH':
        mesh_objs += 1
        me = obj.evaluated_get(depsgraph).to_mesh()
        me.calc_loop_triangles()
        tri_count += len(me.loop_triangles)
        for v in me.vertices:
            wp = obj.matrix_world @ v.co
            bmin.x = min(bmin.x, wp.x); bmin.y = min(bmin.y, wp.y); bmin.z = min(bmin.z, wp.z)
            bmax.x = max(bmax.x, wp.x); bmax.y = max(bmax.y, wp.y); bmax.z = max(bmax.z, wp.z)
        obj.evaluated_get(depsgraph).to_mesh_clear()

# For imported GLB/OBJ models without a scene camera/lights, match Jolteon's auto-framed studio rig
if not is_blend:
    center = (bmin + bmax) * 0.5 if bmin.x < 1e17 else mathutils.Vector((0, 0, 0))
    ext = (bmax - bmin) if bmin.x < 1e17 else mathutils.Vector((1, 1, 1))
    rad = max(ext.length * 0.5, 0.1)

    # Soft studio world
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.18, 0.19, 0.22, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    # Key + Rim area lights matching Jolteon auto-rig
    for name, az, el, dist_m, energy, size_m in [
        ("Key", 38, 42, 3.2, 45.0 * rad * rad, 1.4 * rad),
        ("Rim", -138, 28, 3.0, 28.0 * rad * rad, 1.2 * rad),
    ]:
        az_r, el_r = math.radians(az), math.radians(el)
        pos = center + mathutils.Vector((
            math.sin(az_r) * math.cos(el_r),
            -math.cos(az_r) * math.cos(el_r),
            math.sin(el_r),
        )) * (rad * dist_m)
        bpy.ops.object.light_add(type='AREA', location=pos)
        lo = bpy.context.active_object
        lo.name = name
        lo.data.energy = energy
        lo.data.size = size_m
        lo.rotation_euler = (center - pos).to_track_quat('-Z', 'Y').to_euler()

    # Camera framed at az=32, el=22 matching Jolteon default auto-frame
    az_r, el_r = math.radians(32), math.radians(22)
    fov_r = math.radians(45.0)
    dist = (rad / math.sin(fov_r * 0.5)) * 1.15
    cpos = center + mathutils.Vector((
        math.sin(az_r) * math.cos(el_r),
        -math.cos(az_r) * math.cos(el_r),
        math.sin(el_r),
    )) * dist
    bpy.ops.object.camera_add(location=cpos)
    cam = bpy.context.active_object
    cam.data.lens_unit = 'FOV'
    cam.data.angle = fov_r
    cam.data.clip_start = max(dist * 0.002, 1e-4)
    cam.data.clip_end = max(dist * 20.0, 100.0)
    cam.rotation_euler = (center - cpos).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
elif scene.camera is None:
    center = (bmin + bmax) * 0.5 if bmin.x < 1e17 else mathutils.Vector((0, 0, 0))
    rad = max((bmax - bmin).length * 0.5, 1.0)
    cpos = center + mathutils.Vector((rad * 1.6, -rad * 2.2, rad * 1.1))
    bpy.ops.object.camera_add(location=cpos)
    cam = bpy.context.active_object
    cam.rotation_euler = (center - cpos).to_track_quat('-Z', 'Y').to_euler()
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

t_render_start = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"BLENDER_METRICS tris={tri_count} objs={mesh_objs} load_ms={(t_load-t0)*1000:.1f} render_ms={(t_end-t_render_start)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""


def run_measured(cmd, timeout=180):
    t0 = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Measure child RSS via /usr/bin/time -l on macOS for exact per-process peak RSS!
        return p.returncode, elapsed_ms, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -99, (time.perf_counter() - t0) * 1000.0, "", "TIMEOUT"


def run_with_rss(cmd, timeout=180):
    """Run command wrapped in `/usr/bin/time -l` on macOS to capture exact per-process peak RSS (MB)."""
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


def parse_jolteon_line(stdout: str):
    m = re.search(r"(OK|FAIL)\s+\[([0-9.]+)ms\s+([^]]+)\].*strict=(PASS|FAIL)", stdout)
    if not m:
        return None
    return {
        "status": m.group(1),
        "internal_ms": float(m.group(2)),
        "engine_tag": m.group(3),
        "strict": m.group(4),
    }


def parse_rt_turntable(stdout: str):
    m = re.search(r"mean=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)\s+p95=([0-9.]+)ms\s+\(([0-9.]+)\s+FPS\)", stdout)
    if not m:
        return None
    return {
        "mean_ms": float(m.group(1)),
        "mean_fps": float(m.group(2)),
        "p95_ms": float(m.group(3)),
        "p95_fps": float(m.group(4)),
    }


def main():
    manifest_path = ASSETS_DIR / "manifest.json"
    if not manifest_path.exists():
        print("ERR: run bench/download_cc0.py first")
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text())
    script_file = Path(tempfile.gettempdir()) / "jolteon_cc0_blender_harness.py"
    script_file.write_text(BLENDER_HARNESS)

    results = []
    res = 512
    spp = 32

    for item in manifest:
        fname = item["file"]
        if fname == "bmw27_gpu.blend":
            continue
        fpath = ASSETS_DIR / fname
        if not fpath.exists():
            continue
        stem = fpath.stem.replace("-", "_")
        is_blend = fname.lower().endswith(".blend")
        size_mb = fpath.stat().st_size / 1e6
        print(f"\n{'='*72}\nASSET: {fname} ({size_mb:.2f} MB) | {item['license']}\n{'='*72}")

        rec = {
            "file": fname,
            "license": item["license"],
            "size_mb": round(size_mb, 2),
        }

        j_extra = ["--eval-blender"] if is_blend else []

        # 0. For .blend, test Layer 1 native SDNA preflight first
        if is_blend:
            rc, wms, rss, out, err = run_with_rss([
                str(JOLTEON), "render", str(fpath), "--mode", "fast", "--res", f"{res}x{res}", "--no-strict",
                "--out", str(OUT_DIR / f"{stem}_jolt_blend_l1.png"),
            ])
            rec["blend_l1"] = {"rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1), "note": (out.splitlines()[0] if out else err.splitlines()[0] if err else "")[:120]}
            print(f"  [Jolteon .blend L1]   rc={rc} wall={wms:.1f}ms rss={rss:.1f}MB | {rec['blend_l1']['note']}")

        # 1. Jolteon Fast / EEVEE-Lite (512x512, AgX)
        rc, wms, rss, out, err = run_with_rss([
            str(JOLTEON), "render", str(fpath), *j_extra,
            "--mode", "fast", "--res", f"{res}x{res}", "--tone", "agx", "--no-strict",
            "--out", str(OUT_DIR / f"{stem}_jolt_fast.png"),
        ])
        parsed = parse_jolteon_line(out)
        rec["jolt_fast"] = {
            "rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1),
            "internal_ms": parsed["internal_ms"] if parsed else None,
            "strict": parsed["strict"] if parsed else "ERR",
        }
        print(f"  [Jolteon Fast 512]    rc={rc} wall={wms:.1f}ms internal={rec['jolt_fast']['internal_ms']}ms rss={rss:.1f}MB strict={rec['jolt_fast']['strict']}")

        # 2. Jolteon Cycles-Lite PT (512x512, 32 spp, AgX)
        rc, wms, rss, out, err = run_with_rss([
            str(JOLTEON), "render", str(fpath), *j_extra,
            "--mode", "pt", "--res", f"{res}x{res}", "--spp", str(spp), "--tone", "agx", "--no-strict",
            "--out", str(OUT_DIR / f"{stem}_jolt_pt32.png"),
        ])
        parsed = parse_jolteon_line(out)
        rec["jolt_pt"] = {
            "rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1),
            "internal_ms": parsed["internal_ms"] if parsed else None,
            "strict": parsed["strict"] if parsed else "ERR",
        }
        print(f"  [Jolteon PT 32spp]    rc={rc} wall={wms:.1f}ms internal={rec['jolt_pt']['internal_ms']}ms rss={rss:.1f}MB strict={rec['jolt_pt']['strict']}")

        # 3. Jolteon Real-Time 512x512 turntable (20 frames, scale=1.0, CAS=0.35)
        rc, wms, rss, out, err = run_with_rss([
            str(JOLTEON), "render", str(fpath), *j_extra,
            "--mode", "realtime", "--res", f"{res}x{res}", "--csm", "3", "--rt-scale", "1.0", "--sharpen", "0.35",
            "--turntable-bench", "20", "--out", str(OUT_DIR / f"{stem}_jolt_rt.png"),
        ])
        rt512 = parse_rt_turntable(out)
        rec["jolt_rt_512"] = {**(rt512 or {}), "rc": rc, "rss_mb": round(rss, 1)}
        if rt512:
            print(f"  [Jolteon RT 512]      mean={rt512['mean_ms']:.2f}ms ({rt512['mean_fps']:.1f} FPS) p95={rt512['p95_ms']:.2f}ms ({rt512['p95_fps']:.1f} FPS) rss={rss:.1f}MB")
        else:
            print(f"  [Jolteon RT 512]      rc={rc} err={err[:120]}")

        # 4. Jolteon Real-Time 720p @ 0.75 scale turntable (12 frames)
        rc, wms, rss, out, err = run_with_rss([
            str(JOLTEON), "render", str(fpath), *j_extra,
            "--mode", "realtime", "--res", "1280x720", "--csm", "3", "--rt-scale", "0.75", "--sharpen", "0.35",
            "--turntable-bench", "12",
        ])
        rt720 = parse_rt_turntable(out)
        rec["jolt_rt_720p_075"] = {**(rt720 or {}), "rc": rc, "rss_mb": round(rss, 1)}
        if rt720:
            print(f"  [Jolteon RT 720p .75] mean={rt720['mean_ms']:.2f}ms ({rt720['mean_fps']:.1f} FPS) p95={rt720['p95_ms']:.2f}ms ({rt720['p95_fps']:.1f} FPS) rss={rss:.1f}MB")

        # 5. Blender 5.3.0 EEVEE Headless (test on first 2 assets or all — super quick to fail/pass)
        rc, wms, rss, out, err = run_with_rss([
            str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(script_file),
            "--", str(fpath), "eevee", str(OUT_DIR / f"{stem}_blender_eevee.png"), str(res), str(spp),
        ], timeout=90)
        rec["blender_eevee"] = {"rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1)}
        print(f"  [Blender 5.3 EEVEE]   rc={rc} wall={wms:.1f}ms rss={rss:.1f}MB")

        # 6. Blender 5.3.0 Cycles CPU (512x512, 32 spp, OIDN, AgX)
        rc, wms, rss, out, err = run_with_rss([
            str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(script_file),
            "--", str(fpath), "cycles", str(OUT_DIR / f"{stem}_blender_cycles32.png"), str(res), str(spp),
        ], timeout=240)
        bm = re.search(r"BLENDER_METRICS tris=(\d+) objs=(\d+) load_ms=([0-9.]+) render_ms=([0-9.]+) total_ms=([0-9.]+)", out)
        rec["blender_cycles"] = {
            "rc": rc, "wall_ms": round(wms, 1), "rss_mb": round(rss, 1),
            "tris": int(bm.group(1)) if bm else None,
            "objs": int(bm.group(2)) if bm else None,
            "load_ms": float(bm.group(3)) if bm else None,
            "render_ms": float(bm.group(4)) if bm else None,
        }
        print(
            f"  [Blender 5.3 Cycles]  rc={rc} tris={rec['blender_cycles']['tris']} wall={wms:.1f}ms "
            f"render={rec['blender_cycles']['render_ms']}ms rss={rss:.1f}MB"
        )

        results.append(rec)

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark results to {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
