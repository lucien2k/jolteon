# Jolteon Benchmark Suite

Reproducible scripts and committed JSON snapshots for every number reported in the root [`README.md`](../README.md).

## Scripts

| Script | What It Measures | Output |
|---|---|---|
| [`bench_vs_blender_threejs.py`](bench_vs_blender_threejs.py) | Live 3-way head-to-head: **Jolteon** (CPU + Metal 3) vs **Blender 5.3.0** (`EEVEE-Next` + `Cycles CPU`) vs **Three.js `v0.187`** (Headless Chrome WebGL2 / ANGLE Metal, full process-tree RSS) across `Studio`, `ToyCar`, and `Sponza` | [`results/vs_blender_threejs.json`](results/vs_blender_threejs.json) |
| [`bench_gpu_vs_cpu.py`](bench_gpu_vs_cpu.py) | Apple Metal 3 HW-BVH + `MetalSR` + `MetalRR` vs Tier 1 CPU across `Studio`, `WaterBottle`, `ToyCar`, and `Sponza` (`512²`, `1080p`, `4K`, real-time FPS & PT wall time) | [`results/gpu_vs_cpu.json`](results/gpu_vs_cpu.json) |
| [`bench_metalrr_v7.py`](bench_metalrr_v7.py) | Held-out photometric & perceptual evaluation of `MetalRR` (`7,080 B` 5-bank diffuse + specular KPCN) vs raw path tracing across 18 unseen `2 / 4 / 8 spp` shards against unbiased `8 × 32 = 256 spp` GT | [`results/metalrr_v7_eval.json`](results/metalrr_v7_eval.json) |
| [`bench_vs_blender.py`](bench_vs_blender.py) | Head-to-head cold-start, wall time, peak RSS, and headless stability against local `Blender 5.3.0` (`EEVEE-Next` & `Cycles CPU`) | stdout + `out/` |
| [`bench_rt_fast_vs_eevee.py`](bench_rt_fast_vs_eevee.py) | Real-Time 3-CSM + GTAO + TAA + CAS vs Fast EEVEE-Lite vs Blender EEVEE | stdout + `out/` |
| [`bench_cc0_suite.py`](bench_cc0_suite.py) | Multi-asset CC0 look-dev matrix (`ToyCar`, `WaterBottle`, `SheenChair`, `AntiqueCamera`, `Lantern`, `BMW27`) | stdout + `out/` |
| [`bench_sponza.py`](bench_sponza.py) | Crytek Sponza (`262K` tris, `69` PBR maps) interior & exterior stress suite | stdout + `out/` |
| [`verify_gate.py`](verify_gate.py) | Full regression gate covering determinism, `--strict` oracles, and radiometric invariants | stdout |

## Quick Reproduce

```bash
# 1. Build Tier 2 Metal 3 binary (macOS Apple Silicon, 0 external Rust crates)
cargo build --release --features gpu --bin jolteon

# 2. Download CC0 Khronos / Sponza assets (one-time)
python3 bench/download_cc0.py
python3 bench/download_sponza.py

# 3. Run live 3-way benchmark vs Blender 5.3.0 and Three.js (Headless Chrome)
python3 bench/bench_vs_blender_threejs.py

# 4. Run live Apple Silicon Metal 3 vs CPU throughput benchmark
python3 bench/bench_gpu_vs_cpu.py

# 5. Run MetalRR held-out photometric benchmark (requires baked AOV shards)
python3 autoresearch/generate_dataset.py --preset full --low-spps 2,4,8 --gt-spp 256 --gt-chunk-spp 32 --out out/autoresearch_data
python3 bench/bench_metalrr_v7.py

# 6. Run pure-Rust radiometry & oracle truth harness (all 7 workspace crates)
cargo test --workspace --release
```
