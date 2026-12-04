#!/usr/bin/env python3
"""Head-to-head benchmark: Jolteon Tier 2 (Metal 3 HW-BVH + MetalSR v6 + MetalRR v7) vs Tier 1 CPU."""
import os, re, subprocess, time, json

BIN = "./target/release/jolteon"
OUT = "out/gpu_bench"
os.makedirs(OUT, exist_ok=True)

def run(cmd, label):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    out = p.stdout.strip()
    err = p.stderr.strip()
    render_ms = None
    m = re.search(r"\[([0-9.]+)ms\s+([^\]]+)\]", out)
    if m:
        render_ms = float(m.group(1))
    fps = None
    m2 = re.search(r"mean=([0-9.]+)ms \(([0-9.]+) FPS\)", out)
    if m2:
        render_ms = float(m2.group(1))
        fps = float(m2.group(2))
    strict = "PASS" if "strict=PASS" in out else ("FAIL" if "strict=FAIL" in out else "-")
    print(f"[{label}] rc={p.returncode} wall={wall:.3f}s render_ms={render_ms} fps={fps} strict={strict}")
    if out:
        print("  " + out.splitlines()[0])
    if p.returncode != 0 and err:
        print("  STDERR:", err[:300])
    return {"label": label, "rc": p.returncode, "wall_s": round(wall, 3), "render_ms": render_ms, "fps": fps, "strict": strict, "line": out.splitlines()[0] if out else err}

# Fast preflight: verify Metal GPU access
pre = subprocess.run([BIN, "eval", "examples/studio_showcase_pt.jolt", "--backend", "gpu", "--out", f"{OUT}/studio_pt_gpu.png"], capture_output=True, text=True)
if pre.returncode != 0 and "Metal unavailable" in pre.stderr:
    print(pre.stderr.strip())
    raise SystemExit(1)

results = []

# 1. Studio Showcase PT (512x512 32spp) — Metal 3 HW-BVH + MetalRR v6 vs CPU
results.append(run([BIN, "eval", "examples/studio_showcase_pt.jolt", "--backend", "gpu", "--out", f"{OUT}/studio_pt_rr_gpu.png"], "Studio PT 512 32spp GPU+RR"))
results.append(run([BIN, "eval", "examples/studio_showcase_pt.jolt", "--backend", "cpu", "--out", f"{OUT}/studio_pt_cpu.png"], "Studio PT 512 32spp CPU"))

# 2. WaterBottle & ToyCar PT (8spp & 32spp) — Metal 3 HW-BVH + MetalRR v6
results.append(run([BIN, "render", "bench/cc0_assets/WaterBottle.glb", "--mode", "pt", "--spp", "32", "--res", "512x512", "--backend", "gpu", "--out", f"{OUT}/waterbottle_pt_rr_gpu.png"], "WaterBottle PT 512 32spp GPU+RR"))
results.append(run([BIN, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "pt", "--spp", "8", "--res", "512x512", "--auto-frame", "--backend", "gpu", "--out", f"{OUT}/toycar_pt_8spp_rr_gpu.png"], "ToyCar PT 512 8spp GPU+RR"))
results.append(run([BIN, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "pt", "--spp", "32", "--res", "512x512", "--auto-frame", "--backend", "gpu", "--out", f"{OUT}/toycar_pt_32spp_rr_gpu.png"], "ToyCar PT 512 32spp GPU+RR"))

# 3. ToyCar Real-Time Turntable — Native 1.0x vs MetalSR v6 0.5x
results.append(run([BIN, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "realtime", "--res", "512x512", "--auto-frame", "--turntable-bench", "24", "--backend", "gpu"], "ToyCar RT 512 1.0x GPU"))
results.append(run([BIN, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "realtime", "--res", "1920x1080", "--auto-frame", "--turntable-bench", "16", "--backend", "gpu"], "ToyCar RT 1080p 1.0x GPU"))
results.append(run([BIN, "render", "bench/cc0_assets/ToyCar.glb", "--mode", "realtime", "--res", "1920x1080", "--rt-scale", "0.5", "--auto-frame", "--turntable-bench", "16", "--backend", "gpu", "--out", f"{OUT}/toycar_rt_1080p_sr05.png"], "ToyCar RT 1080p MetalSR 0.5x"))

# 4. Sponza Interior Courtyard PT (8spp & 32spp at 512 and 1024!) + RT 1080p MetalSR 0.5x
sponza_abs = os.path.abspath("bench/cc0_assets/Sponza.glb")
def write_sponza(name, engine, w, h, spp, taa=1, scale=1.0):
    p = f"{OUT}/{name}.jolt"
    with open(p, "w") as f:
        f.write(f"""
sponza = import("{sponza_abs}")
rig = env("clear_day_sky", ev=0.5, sun_el=72, sun_az=22)
  + sun_light("sun", az=22, el=72, power=14.0, temp=5400, angle=1.5)
cam = camera(fov=55, pos=(-9.2, 0.0, 2.2), target=(4.5, 0.0, 2.6))
render(engine="{engine}", res=({w}, {h}), spp={spp}, taa={taa}, rt_scale={scale}, sharpen=0.35, ev=0.0, tone="agx", strict=true)
""")
    return p

results.append(run([BIN, "eval", write_sponza("sponza_int_512_8", "pt", 512, 512, 8), "--backend", "gpu", "--out", f"{OUT}/sponza_int_pt_512_8spp_rr.png"], "Sponza Interior PT 512 8spp GPU+RR"))
results.append(run([BIN, "eval", write_sponza("sponza_int_512_32", "pt", 512, 512, 32), "--backend", "gpu", "--out", f"{OUT}/sponza_int_pt_512_32spp_rr.png"], "Sponza Interior PT 512 32spp GPU+RR"))
results.append(run([BIN, "eval", write_sponza("sponza_int_1024_8", "pt", 1024, 1024, 8), "--backend", "gpu", "--out", f"{OUT}/sponza_int_pt_1024_8spp_rr.png"], "Sponza Interior PT 1024 8spp GPU+RR"))
results.append(run([BIN, "eval", write_sponza("sponza_int_1024_32", "pt", 1024, 1024, 32), "--backend", "gpu", "--out", f"{OUT}/sponza_int_pt_1024_32spp_rr.png"], "Sponza Interior PT 1024 32spp GPU+RR"))
results.append(run([BIN, "eval", write_sponza("sponza_int_rt_1080_sr05", "realtime", 1920, 1080, 1, taa=4, scale=0.5), "--backend", "gpu", "--out", f"{OUT}/sponza_int_rt_1080_sr05.png"], "Sponza Interior RT 1080p MetalSR 0.5x TAA4"))

# 5. Sponza Real-Time Turntable — Native 1.0x vs MetalSR v6 0.67x & 0.5x (512, 1080p, 4K!)
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "512x512", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "24", "--backend", "gpu"], "Sponza RT 512 1.0x GPU"))
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "1920x1080", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "16", "--backend", "gpu"], "Sponza RT 1080p 1.0x GPU"))
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "1920x1080", "--rt-scale", "0.67", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "16", "--backend", "gpu"], "Sponza RT 1080p MetalSR 0.67x"))
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "1920x1080", "--rt-scale", "0.5", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "16", "--backend", "gpu"], "Sponza RT 1080p MetalSR 0.5x"))
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "3840x2160", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "8", "--backend", "gpu"], "Sponza RT 4K 1.0x GPU"))
results.append(run([BIN, "render", "bench/cc0_assets/Sponza.glb", "--mode", "realtime", "--res", "3840x2160", "--rt-scale", "0.5", "--env", "clear_day_sky", "--az", "12", "--el", "16", "--fill", "0.95", "--turntable-bench", "8", "--backend", "gpu"], "Sponza RT 4K MetalSR 0.5x"))

os.makedirs("bench/results", exist_ok=True)
with open("bench/results/gpu_vs_cpu.json", "w") as f:
    json.dump(results, f, indent=2)
with open(f"{OUT}/results_v2.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} benchmark rows to bench/results/gpu_vs_cpu.json")
