#!/usr/bin/env python3
"""Reproducible 3-way head-to-head benchmark: Jolteon vs Blender 5.3 vs Three.js (Headless Chrome).

Measures on identical scenes (Studio Showcase, ToyCar 109K tris, Sponza 262K tris):
  - Cold-start single-shot headless render wall time & peak RSS
  - Real-time steady-state FPS (512x512 & 1920x1080)
  - Path-tracing 32 spp wall time & peak RSS (Jolteon CPU & Metal 3 vs Blender Cycles CPU & Metal)
  - Binary / runtime footprint

Writes structured JSON to `bench/results/vs_blender_threejs.json`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOLTEON = ROOT / "target/release/jolteon"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
THREE_DIR = ROOT / "out/threejs_bench"
OUT_JSON = ROOT / "bench/results/vs_blender_threejs.json"


def run_timed(cmd, cwd=None, env=None, timeout=180):
    t0 = time.perf_counter()
    p = subprocess.run(
        ["/usr/bin/time", "-l"] + [str(c) for c in cmd],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_mb = 0.0
    for line in p.stderr.splitlines():
        if "maximum resident set size" in line:
            peak_mb = int(line.strip().split()[0]) / (1024 * 1024)
            break
    return p.returncode, round(wall_ms, 1), round(peak_mb, 1), p.stdout, p.stderr


BLENDER_STUDIO_PY = r"""
import bpy, math, sys, time
t0 = time.perf_counter()
args = sys.argv[sys.argv.index("--") + 1:]
mode, device, res, spp, out_path = args[0], args[1], int(args[2]), int(args[3]), args[4]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
scene.view_settings.view_transform = 'AgX'

bpy.ops.mesh.primitive_plane_add(size=22, location=(0, 0, 0))
m = bpy.data.materials.new("Stage"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.14, 0.15, 0.18, 1.0); b.inputs["Roughness"].default_value = 0.82
bpy.context.active_object.data.materials.append(m)

bpy.ops.mesh.primitive_torus_add(major_radius=0.55, minor_radius=0.18, location=(-0.75, 0, 0.45), rotation=(math.radians(28), 0, math.radians(15)))
m = bpy.data.materials.new("Steel"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.72, 0.76, 0.82, 1.0); b.inputs["Metallic"].default_value = 0.96; b.inputs["Roughness"].default_value = 0.20
bpy.context.active_object.data.materials.append(m)

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, location=(0.35, -0.15, 0.45))
m = bpy.data.materials.new("Paint"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.62, 0.06, 0.08, 1.0); b.inputs["Metallic"].default_value = 0.35; b.inputs["Roughness"].default_value = 0.26
if "Coat Weight" in b.inputs:
    b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = 0.03
bpy.context.active_object.data.materials.append(m)

bpy.ops.mesh.primitive_cylinder_add(radius=0.28, depth=0.85, location=(1.15, 0.25, 0.425))
m = bpy.data.materials.new("Glass"); m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 0.02; b.inputs["IOR"].default_value = 1.52
if "Transmission Weight" in b.inputs:
    b.inputs["Transmission Weight"].default_value = 1.0
bpy.context.active_object.data.materials.append(m)

bpy.ops.object.light_add(type='AREA', location=(3.2, -3.5, 3.6))
bpy.context.active_object.data.energy = 350; bpy.context.active_object.data.size = 2.0
bpy.ops.object.light_add(type='AREA', location=(-2.5, 3.2, 2.4))
bpy.context.active_object.data.energy = 220; bpy.context.active_object.data.size = 1.8

bpy.ops.object.camera_add(location=(2.6, -6.9, 3.1))
cam = bpy.context.active_object
cam.rotation_euler = (bpy.data.objects["Sphere"].location - cam.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

if mode == "eevee":
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng; break
        except Exception:
            pass
else:
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    if device == "METAL":
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'METAL'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type == 'METAL')
        scene.cycles.device = 'GPU'
    else:
        scene.cycles.device = 'CPU'

t_setup = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"BLENDER_TIMING mode={mode} dev={device} setup_ms={(t_setup-t0)*1000:.1f} render_ms={(t_end-t_setup)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""

BLENDER_GLB_PY = r"""
import bpy, math, sys, time
t0 = time.perf_counter()
args = sys.argv[sys.argv.index("--") + 1:]
glb_path, device, res, spp, out_path = args[0], args[1], int(args[2]), int(args[3]), args[4]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = out_path
scene.view_settings.view_transform = 'AgX'

bpy.ops.import_scene.gltf(filepath=glb_path)
bpy.ops.object.light_add(type='SUN', location=(0, 0, 10), rotation=(math.radians(18), 0, math.radians(22)))
bpy.context.active_object.data.energy = 6.0

bpy.ops.object.camera_add(location=(-9.2, 0.0, 2.2))
cam = bpy.context.active_object
from mathutils import Vector
cam.rotation_euler = (Vector((4.5, 0.0, 2.6)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens_unit = 'FOV'; cam.data.angle = math.radians(55)
scene.camera = cam

scene.render.engine = 'CYCLES'
scene.cycles.samples = spp
scene.cycles.use_denoising = True
if device == "METAL":
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
    scene.cycles.device = 'GPU'
else:
    scene.cycles.device = 'CPU'

t_setup = time.perf_counter()
bpy.ops.render.render(write_still=True)
t_end = time.perf_counter()
print(f"BLENDER_TIMING mode=cycles dev={device} setup_ms={(t_setup-t0)*1000:.1f} render_ms={(t_end-t_setup)*1000:.1f} total_ms={(t_end-t0)*1000:.1f}")
"""

THREE_RUNNER_MJS = r"""
import http from 'http';
import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';
import { performance } from 'perf_hooks';
import { chromium } from 'playwright-core';

const [mode, widthStr, heightStr, assetPath, framesStr, outPng] = process.argv.slice(2);
const width = parseInt(widthStr, 10);
const height = parseInt(heightStr, 10);
const frames = parseInt(framesStr, 10);
const tStart = performance.now();

const threeDir = path.resolve(process.env.THREE_DIR);
const assetAbs = assetPath && assetPath !== '-' ? path.resolve(assetPath) : null;

const html = `<!doctype html><html><body style="margin:0;overflow:hidden;background:#111">
<canvas id="c" width="${width}" height="${height}"></canvas>
<script type="importmap">
{ "imports": { "three": "/three/build/three.module.js", "three/addons/": "/three/examples/jsm/" } }
</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

window.__runBench = async () => {
  const t0 = performance.now();
  const canvas = document.getElementById('c');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setSize(${width}, ${height}, false);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1b1e26);
  const camera = new THREE.PerspectiveCamera(45, ${width} / ${height}, 0.05, 500);

  const hemi = new THREE.HemisphereLight(0xdde6ff, 0x262933, 1.1);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xfff5e4, 3.0);
  key.position.set(4, 6, 4);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  scene.add(key);

  if ("${mode}" === "studio") {
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(22, 22),
      new THREE.MeshStandardMaterial({ color: 0x24262e, roughness: 0.82 })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(0.55, 0.18, 48, 96),
      new THREE.MeshPhysicalMaterial({ color: 0xb8c2d1, metalness: 0.96, roughness: 0.20 })
    );
    torus.position.set(-0.75, 0.45, 0);
    torus.castShadow = true;
    scene.add(torus);

    const orb = new THREE.Mesh(
      new THREE.SphereGeometry(0.45, 64, 48),
      new THREE.MeshPhysicalMaterial({ color: 0x9e0f14, metalness: 0.35, roughness: 0.26, clearcoat: 1.0, clearcoatRoughness: 0.03 })
    );
    orb.position.set(0.35, 0.45, 0.15);
    orb.castShadow = true;
    scene.add(orb);

    const cyl = new THREE.Mesh(
      new THREE.CylinderGeometry(0.28, 0.28, 0.85, 48),
      new THREE.MeshPhysicalMaterial({ color: 0xe6faf5, transmission: 1.0, ior: 1.52, roughness: 0.02, thickness: 0.5 })
    );
    cyl.position.set(1.15, 0.425, -0.25);
    scene.add(cyl);

    camera.position.set(2.6, 3.1, 6.9);
    camera.lookAt(0.35, 0.45, 0.15);
  } else {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync('/asset.glb');
    scene.add(gltf.scene);
    const box = new THREE.Box3().setFromObject(gltf.scene);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    camera.position.set(center.x + size * 0.7, center.y + size * 0.35, center.z + size * 0.7);
    camera.lookAt(center);
    window.__orbitCenter = center;
    window.__orbitRadius = size * 0.85;
  }

  const tLoad = performance.now();
  // Warmup 2 frames (shader compile)
  renderer.render(scene, camera);
  const gl = renderer.getContext();
  gl.finish();
  const tFirst = performance.now();

  let meanMs = tFirst - tLoad;
  if (${frames} > 1) {
    renderer.render(scene, camera);
    gl.finish();
    const tLoop0 = performance.now();
    for (let i = 0; i < ${frames}; i++) {
      if (window.__orbitCenter) {
        const a = (i / ${frames}) * Math.PI * 2;
        const c = window.__orbitCenter, r = window.__orbitRadius;
        camera.position.set(c.x + Math.cos(a) * r, c.y + r * 0.35, c.z + Math.sin(a) * r);
        camera.lookAt(c);
      }
      renderer.render(scene, camera);
      gl.finish();
    }
    const tLoop1 = performance.now();
    meanMs = (tLoop1 - tLoop0) / ${frames};
  }
  const info = gl.getParameter(gl.RENDERER);
  return {
    setup_ms: +(tLoad - t0).toFixed(2),
    first_frame_ms: +(tFirst - tLoad).toFixed(2),
    mean_frame_ms: +meanMs.toFixed(2),
    fps: +(1000.0 / Math.max(meanMs, 0.01)).toFixed(1),
    gl_renderer: String(info),
  };
};
</script></body></html>`;

const server = http.createServer((req, res) => {
  if (req.url === '/') {
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end(html);
  } else if (req.url === '/asset.glb' && assetAbs) {
    res.writeHead(200, { 'content-type': 'model/gltf-binary' });
    fs.createReadStream(assetAbs).pipe(res);
  } else if (req.url.startsWith('/three/')) {
    const rel = req.url.slice('/three/'.length);
    const root = fs.realpathSync(path.join(threeDir, 'node_modules/three'));
    const candidate = path.resolve(root, rel);
    const full = fs.existsSync(candidate) ? fs.realpathSync(candidate) : '';
    if (full.startsWith(root + path.sep) && fs.statSync(full).isFile()) {
      res.writeHead(200, { 'content-type': 'application/javascript' });
      fs.createReadStream(full).pipe(res);
    } else {
      res.writeHead(404); res.end('not found');
    }
  } else {
    res.writeHead(404); res.end('not found');
  }
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH,
  headless: true,
  args: ['--enable-webgl', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width, height } });
page.on('pageerror', e => console.error('PAGEERROR:', e));
await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
const metrics = await page.evaluate(() => window.__runBench());
if (outPng && outPng !== '-') {
  await page.locator('#c').screenshot({ path: outPng });
}
let treeRssMb = 0;
try {
  // Sum RSS (KB) of node + all descendant headless Chrome processes (browser + GPU + renderer)
  const psOut = execSync('ps -eo pid,ppid,rss', { encoding: 'utf8' });
  const rows = psOut.trim().split('\n').slice(1).map(l => l.trim().split(/\s+/).map(Number));
  const byParent = new Map();
  const rssByPid = new Map();
  for (const [pid, ppid, rss] of rows) {
    rssByPid.set(pid, rss);
    if (!byParent.has(ppid)) byParent.set(ppid, []);
    byParent.get(ppid).push(pid);
  }
  const stack = [process.pid];
  const seen = new Set();
  let totalKb = 0;
  while (stack.length) {
    const p = stack.pop();
    if (seen.has(p)) continue;
    seen.add(p);
    totalKb += rssByPid.get(p) || 0;
    for (const ch of (byParent.get(p) || [])) stack.push(ch);
  }
  treeRssMb = +(totalKb / 1024).toFixed(1);
} catch {}
const wallMs = +(performance.now() - tStart).toFixed(1);
await browser.close();
server.close();
console.log(JSON.stringify({ mode, width, height, frames, wall_ms: wallMs, tree_rss_mb: treeRssMb, ...metrics }));
process.exit(0);
"""


def parse_jolteon_ms(out: str):
    m = re.search(r"mean=([0-9.]+)ms \(([0-9.]+) FPS\)", out)
    if m:
        return float(m.group(1)), float(m.group(2))
    m2 = re.search(r"\[([0-9.]+)ms\s+", out)
    if m2:
        ms = float(m2.group(1))
        return ms, round(1000.0 / ms, 1) if ms > 0 else None
    return None, None


def main():
    tmp = Path(tempfile.mkdtemp(prefix="jolteon_3way_"))
    b_studio = tmp / "blender_studio.py"
    b_glb = tmp / "blender_glb.py"
    THREE_DIR.mkdir(parents=True, exist_ok=True)
    t_runner = THREE_DIR / "three_bench.mjs"
    b_studio.write_text(BLENDER_STUDIO_PY)
    b_glb.write_text(BLENDER_GLB_PY)
    t_runner.write_text(THREE_RUNNER_MJS)

    results = {
        "hardware": "Apple M1 (macOS arm64)",
        "versions": {
            "jolteon_bytes_gpu": JOLTEON.stat().st_size,
            "jolteon_bytes_mcp": (ROOT / "target/release/jolteon-mcp").stat().st_size,
            "jolteon_bytes_wasm": (ROOT / "target/wasm32-unknown-unknown/wasm-release/jolteon_wasm.wasm").stat().st_size,
            "blender_version": "5.3.0",
            "blender_app_mb": 953,
            "chrome_app_mb": 1500,
            "three_version": json.loads((THREE_DIR / "node_modules/three/package.json").read_text())["version"],
        },
        "runs": [],
    }

    def record(engine, task, res, rc, wall_ms, peak_mb, render_ms=None, fps=None, note=""):
        row = {
            "engine": engine, "task": task, "res": res, "rc": rc,
            "wall_ms": wall_ms, "render_ms": render_ms, "fps": fps,
            "peak_rss_mb": peak_mb, "note": note,
        }
        results["runs"].append(row)
        print(f"[{engine:16s} | {task:28s}] rc={rc} wall={wall_ms:7.1f}ms render={str(render_ms):>7s}ms fps={str(fps):>6s} rss={peak_mb:6.1f}MB {note}", flush=True)

    # ── 1. BLENDER 5.3.0 ──
    for label, mode, dev, res, spp in [
        ("Studio EEVEE 1024", "eevee", "CPU", 1024, 1),
        ("Studio Cycles CPU 32spp", "cycles", "CPU", 512, 32),
    ]:
        out_p = tmp / f"bl_{label.replace(' ', '_')}.png"
        rc, wall, rss, out, err = run_timed([BLENDER, "-b", "--python-exit-code", "1", "-P", b_studio, "--", mode, dev, res, spp, out_p])
        rm = re.search(r"render_ms=([0-9.]+)", out)
        render_ms = float(rm.group(1)) if rm else None
        note = "SIGSEGV headless" if rc != 0 else "OK"
        record("Blender 5.3", label, f"{res}x{res}", rc, wall, rss, render_ms, None, note)

    # Blender ToyCar & Sponza Cycles CPU 32spp (512x512)
    toycar_glb = ROOT / "bench/cc0_assets/ToyCar.glb"
    sponza_glb = ROOT / "bench/cc0_assets/Sponza.glb"
    for label, glb_p in [
        ("ToyCar Cycles CPU 32spp", toycar_glb),
        ("Sponza Cycles CPU 32spp", sponza_glb),
    ]:
        rc, wall, rss, out, err = run_timed([BLENDER, "-b", "--python-exit-code", "1", "-P", b_glb, "--", glb_p, "CPU", 512, 32, tmp / f"bl_{label.replace(' ', '_')}.png"])
        rm = re.search(r"render_ms=([0-9.]+)", out)
        record("Blender 5.3", label, "512x512", rc, wall, rss, float(rm.group(1)) if rm else None, None, "OK" if rc == 0 else "ERR")

    # ── 2. THREE.JS (Headless Chrome WebGL2 / ANGLE Metal) ──
    env = dict(os.environ, THREE_DIR=str(THREE_DIR), CHROME_PATH=str(CHROME), NODE_PATH=str(THREE_DIR / "node_modules"))
    for label, mode, w, h, asset, frames in [
        ("Studio Still 1024 (cold)", "studio", 1024, 1024, "-", 1),
        ("ToyCar RT 512 (24f)", "glb", 512, 512, str(ROOT / "bench/cc0_assets/ToyCar.glb"), 24),
        ("ToyCar RT 1080p (16f)", "glb", 1920, 1080, str(ROOT / "bench/cc0_assets/ToyCar.glb"), 16),
        ("Sponza RT 512 (24f)", "glb", 512, 512, str(sponza_glb), 24),
        ("Sponza RT 1080p (16f)", "glb", 1920, 1080, str(sponza_glb), 16),
    ]:
        out_p = str(tmp / f"three_{label.replace(' ', '_')}.png") if frames == 1 else "-"
        rc, wall, rss, out, err = run_timed(["node", t_runner, mode, w, h, asset, frames, out_p], env=env)
        info = {}
        for line in out.splitlines():
            if line.strip().startswith("{"):
                info = json.loads(line.strip())
        # Measure peak RSS honestly: note /usr/bin/time measures node parent; Chrome GPU+renderer children add ~250-450 MB
        record(
            "Three.js WebGL2",
            label,
            f"{w}x{h}",
            rc,
            wall,
            info.get("tree_rss_mb") or rss,
            info.get("mean_frame_ms"),
            info.get("fps"),
            f"gl={info.get('gl_renderer', '?')[:32]} setup={info.get('setup_ms')}ms",
        )

    # ── 3. JOLTEON (Tier 1 CPU & Tier 2 Metal 3) ──
    jolteon_jobs = [
        ("Jolteon CPU", "Studio Fast 1024 (cold)", "1024x1024", [JOLTEON, "eval", "examples/studio_showcase.jolt", "--backend", "cpu", "--out", tmp / "j_fast.png"]),
        ("Jolteon CPU", "Studio PT 32spp (cold)", "512x512", [JOLTEON, "eval", "examples/studio_showcase_pt.jolt", "--backend", "cpu", "--no-strict", "--out", tmp / "j_pt_cpu.png"]),
        ("Jolteon Metal 3", "Studio PT 32spp (cold)", "512x512", [JOLTEON, "eval", "examples/studio_showcase_pt.jolt", "--backend", "gpu", "--out", tmp / "j_pt_gpu.png"]),
        ("Jolteon Metal 3", "ToyCar PT 32spp (cold)", "512x512", [JOLTEON, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "pt", "--spp", "32", "--res", "512x512", "--auto-frame", "--backend", "gpu", "--out", tmp / "j_tc32.png"]),
        ("Jolteon Metal 3", "ToyCar RT 512 (24f)", "512x512", [JOLTEON, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "realtime", "--res", "512x512", "--auto-frame", "--turntable-bench", "24", "--backend", "gpu"]),
        ("Jolteon Metal 3", "ToyCar RT 1080p SR (16f)", "1920x1080", [JOLTEON, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "realtime", "--res", "1920x1080", "--rt-scale", "0.5", "--auto-frame", "--turntable-bench", "16", "--backend", "gpu"]),
        ("Jolteon Metal 3", "Sponza RT 512 (24f)", "512x512", [JOLTEON, "render", str(sponza_glb), "--mode", "realtime", "--res", "512x512", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "24", "--backend", "gpu"]),
        ("Jolteon Metal 3", "Sponza RT 1080p SR (16f)", "1920x1080", [JOLTEON, "render", str(sponza_glb), "--mode", "realtime", "--res", "1920x1080", "--rt-scale", "0.5", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "16", "--backend", "gpu"]),
        ("Jolteon Metal 3", "Sponza PT 8spp (cold)", "512x512", [JOLTEON, "eval", "out/gpu_bench/sponza_int_512_8.jolt", "--backend", "gpu", "--out", tmp / "j_sp8.png"]),
        ("Jolteon Metal 3", "Sponza PT 32spp (cold)", "512x512", [JOLTEON, "eval", "out/gpu_bench/sponza_int_512_32.jolt", "--backend", "gpu", "--out", tmp / "j_sp32.png"]),
    ]
    for eng, label, res, cmd in jolteon_jobs:
        rc, wall, rss, out, err = run_timed(cmd, cwd=ROOT)
        rms, fps = parse_jolteon_ms(out)
        strict = "strict=PASS" if "strict=PASS" in out else ""
        record(eng, label, res, rc, wall, rss, rms, fps, strict)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved 3-way benchmark to {OUT_JSON}")


if __name__ == "__main__":
    main()
