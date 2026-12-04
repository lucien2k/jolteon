#!/usr/bin/env python3
"""Head-to-head benchmark: Jolteon v0.1 (CPU zero-GPU) vs. local Blender.app (EEVEE & Cycles)."""
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOLTEON = ROOT / "target/release/jolteon"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

BLENDER_SCRIPT = r"""
import bpy, math, sys, time
t0 = time.perf_counter()
mode = sys.argv[sys.argv.index("--") + 1]
out_path = sys.argv[sys.argv.index("--") + 2]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = 1024 if mode == "eevee" else 512
scene.render.resolution_y = 1024 if mode == "eevee" else 512
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
scene.view_settings.view_transform = 'AgX'

# Stage + Hero Torus + Car-Paint Sphere + Glass Cylinder (matching studio_showcase.jolt)
bpy.ops.mesh.primitive_plane_add(size=22, location=(0, 0, 0))
mat_floor = bpy.data.materials.new("Stage")
mat_floor.use_nodes = True
bsdf = mat_floor.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.14, 0.15, 0.18, 1.0)
bsdf.inputs["Roughness"].default_value = 0.82
bpy.context.active_object.data.materials.append(mat_floor)

bpy.ops.mesh.primitive_torus_add(major_radius=0.55, minor_radius=0.18, location=(-0.75, 0, 0.45), rotation=(math.radians(28), 0, math.radians(15)))
m_steel = bpy.data.materials.new("Steel")
m_steel.use_nodes = True
b = m_steel.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.72, 0.76, 0.82, 1.0)
b.inputs["Metallic"].default_value = 0.96
b.inputs["Roughness"].default_value = 0.20
bpy.context.active_object.data.materials.append(m_steel)

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, location=(0.35, -0.15, 0.45))
m_paint = bpy.data.materials.new("Paint")
m_paint.use_nodes = True
b = m_paint.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.62, 0.06, 0.08, 1.0)
b.inputs["Metallic"].default_value = 0.35
b.inputs["Roughness"].default_value = 0.26
if "Coat Weight" in b.inputs:
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.03
bpy.context.active_object.data.materials.append(m_paint)

bpy.ops.mesh.primitive_cylinder_add(radius=0.28, depth=0.85, location=(1.15, 0.25, 0.425))
m_glass = bpy.data.materials.new("Glass")
m_glass.use_nodes = True
b = m_glass.node_tree.nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 0.02
b.inputs["IOR"].default_value = 1.52
if "Transmission Weight" in b.inputs:
    b.inputs["Transmission Weight"].default_value = 1.0
bpy.context.active_object.data.materials.append(m_glass)

# Key & Rim Area Lights
bpy.ops.object.light_add(type='AREA', location=(3.2, -3.5, 3.6))
l1 = bpy.context.active_object
l1.data.energy = 350
l1.data.size = 2.0
bpy.ops.object.light_add(type='AREA', location=(-2.5, 3.2, 2.4))
l2 = bpy.context.active_object
l2.data.energy = 220
l2.data.size = 1.8

# Camera
bpy.ops.object.camera_add(location=(2.6, -6.9, 3.1))
cam = bpy.context.active_object
direction = bpy.data.objects["Sphere"].location - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

if mode == "eevee":
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            pass
else:
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True

t_setup = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"BLENDER_TIMING mode={mode} setup_ms={(t_setup-t0)*1000:.1f} render_ms={(t_end-t_setup)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""

def run_timed(cmd):
    t0 = time.perf_counter()
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_mb = 0.0
    for line in p.stderr.splitlines():
        if "maximum resident set size" in line:
            peak_mb = int(line.strip().split()[0]) / (1024 * 1024)
            break
    return p.returncode, wall_ms, peak_mb, p.stdout, p.stderr

def main():
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    print(f"Jolteon CLI size: {JOLTEON.stat().st_size / 1024:.1f} KB")
    wasm_path = ROOT / "target/wasm32-unknown-unknown/wasm-release/jolteon_wasm.wasm"
    if wasm_path.exists():
        print(f"Jolteon WASM size: {wasm_path.stat().st_size / 1024:.1f} KB")

    # 1. Jolteon Fast 1024x1024
    rc, w_jf, rss_jf, so_jf, _ = run_timed([
        str(JOLTEON), "eval", str(ROOT / "examples/studio_showcase.jolt"),
        "--out", str(out_dir / "bench_jolteon_fast.png"),
    ])
    print(f"[Jolteon Fast 1024²] rc={rc} wall={w_jf:.1f} ms  peak_rss={rss_jf:.1f} MB")
    print("  " + so_jf.splitlines()[0] if so_jf else "")

    # 2. Jolteon PT 512x512 32spp
    rc, w_jp, rss_jp, so_jp, _ = run_timed([
        str(JOLTEON), "eval", str(ROOT / "examples/studio_showcase_pt.jolt"),
        "--out", str(out_dir / "bench_jolteon_pt.png"),
    ])
    print(f"[Jolteon PT 512² 32spp] rc={rc} wall={w_jp:.1f} ms  peak_rss={rss_jp:.1f} MB")
    print("  " + so_jp.splitlines()[0] if so_jp else "")

    # 3. Local Blender.app EEVEE & Cycles CPU
    if BLENDER.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(BLENDER_SCRIPT)
            py_path = tf.name
        try:
            ver = subprocess.run([str(BLENDER), "--version"], capture_output=True, text=True).stdout.splitlines()[0]
            print(f"Local Blender: {ver}")
            for mode in ("eevee", "cycles"):
                out_f = str(out_dir / f"bench_blender_{mode}.png")
                rc, wb, rss_b, so_b, se_b = run_timed([
                    str(BLENDER), "--background", "--factory-startup",
                    "--python", py_path, "--", mode, out_f,
                ])
                tline = next((l for l in so_b.splitlines() if "BLENDER_TIMING" in l), "")
                print(f"[Blender {mode}] rc={rc} wall={wb:.1f} ms  peak_rss={rss_b:.1f} MB  {tline}")
                if rc != 0:
                    print("  stderr tail:", "\n".join(se_b.splitlines()[-5:]))
        finally:
            os.unlink(py_path)
    else:
        print("Blender not found at", BLENDER)

if __name__ == "__main__":
    main()
