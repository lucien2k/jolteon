# 05 — Headless Engine Benchmarks, Rust / SIMD / WASM / `wgpu` Blueprint & Agent-Native Design

---

## (a) Lessons from Real Headless Renderers (2024–2026)

| Engine | Stack / Backend | Cold Start / Shader Compile | Footprint / Binary / RSS | Key Architectural Pattern | Headless / Agent Pitfalls |
|---|---|---|---|---|---|
| **`voyager-so/vork`** (v0.6–0.7, 2026) [GitHub](https://github.com/voyager-so/vork) · [Results](https://github.com/voyager-so/vork/blob/main/benchmarks/RESULTS.md) · [Blog](https://voyager.so/blog/vork-vs-blender) | Rust + `wgpu` + Slang (Vulkan / Metal) | **`vork setup`: 80–251 s**; cold variant (`rack-focus`): **82.1 s** (vs 1.79 s warm); `path-glass` cold: **50–60 s** | Requires real RT GPU (Apple Silicon macOS 15+, NVIDIA RT, AMD Linux); no CPU/WASM fallback | Hybrid raster visibility + HW RT lighting + PT; `blake3` disk cache + `wgpu::PipelineCache` | **Variant explosion trap:** per-scene Slang compilation caused multi-minute cold starts (forcing v0.7.0 to retreat to shared prebuilt engine); source-available (not OSS); no `--strict` oracles |
| **`marko-koljancic/solarxy`** (v0.9, 2026) [GitHub](https://github.com/marko-koljancic/solarxy) · [#132](https://github.com/marko-koljancic/solarxy/issues/132) | 15-crate Rust workspace on `wgpu` | Fast (fixed WGSL shaders, no per-material JIT) | Requires `wgpu` GPU; tiled still renderer bounds RSS | GPU-free `solarxy-bvh` (32 B binned-SAH BVH2); `--aov`, `--exr-space`, `--seed` | No pure-CPU fallback for GPU-less Docker/CI/Workers; hit host-divergence bug (`#262`: CLI dropped env handled by GUI/Web) |
| **Blender EEVEE Next** (4.2–5.2) [#146340](https://projects.blender.org/blender/blender/issues/146340) · [#139454](https://projects.blender.org/blender/blender/pulls/139454) · [#145347](https://projects.blender.org/blender/blender/issues/145347) | C++ / GLSL / Vulkan / Metal / GL | Default cube cold NVIDIA Linux: **21.5 s blocking** (AMD Mesa: 4.8 s; 8-thread PR: 6.2 s). 100 materials: **10–20+ s**; Mesa CPU containers: **~40 s first render** | ~953 MB app bundle; high RSS; requires EGL/GPU | Minimal deferred shader = **10,000 LoC** (~100 ms parse alone). Sept 2025 EEVEE SVM PoC compiled in **~1 s worst-case**, validating VM approach | Per-material topology compilation + OpenGL spec-constant double-compile; fails headless Windows |
| **Blender Cycles** (2025) [Sharybin GPC 2025](https://static.graphicsprogrammingconference.com/public/2025/talks/blender-cycles-architecture-of-a-unified-cpu-gpu-path-tracer/Sharybin-blender-cycles-architecture-of-a-unified-cpu-gpu-path-tracer.pdf) | C++ / CPU (Embree) + CUDA/OptiX/Metal | **Near-zero per-material compile** (SVM bytecode) | Heavy C++/Embree/OIDN (45 MB)/OSL stack | **Shader Virtual Machine (SVM):** compiles node graphs to `uint4` bytecode arrays executed by one precompiled mega-kernel | OSL re-introduces compile stutter; massive install footprint |
| **F3D** (v4.0.0) [Release](https://github.com/f3d-app/f3d/releases/tag/v4.0.0) | C++ / VTK / EGL-OSMesa + OSPRay | Sub-second raster; OSMesa slow | **47.7–126.7 MB** std; **115.6–175.5 MB** RT build | `--rendering-backend=egl|osmesa`, `--output=-` stdout PNG, `--reference` diff | Massive C++/VTK dependency footprint; fragile EGL/OSMesa driver matrix |
| **Google Filament** [gltfio](https://google.github.io/filament/dup/gltfio.html) · [#2135](https://github.com/google/filament/pull/2135) | C++ / GL / Vulkan / Metal / WebGL | **Zero runtime parse** via offline `matc` + `UbershaderProvider` | `libgltfio.so` arm64: **850 KB**; explicit 3–8 MB arenas | Strict split: `UbershaderProvider` (fast startup) vs `JitShaderProvider` | Still needs GL/Vulkan/Metal or OSMesa context |
| **Mitsuba 3** (v3.7.0, Aug 2025) [Release](https://github.com/mitsuba-renderer/mitsuba3/releases/tag/v3.7.0) | C++17 / Python / Dr.Jit | High first-render JIT trace + LLVM/PTX compile | Heavy LLVM + Python runtime | Added **`@drjit.freeze`** in v3.7.0 to cache & replay JIT kernels across edits | Re-tracing Python/Dr.Jit graphs kills interactive agent loops |
| **`pbrt-v4`** [Ch. 15](https://www.pbr-book.org/4ed/Wavefront_Rendering_on_GPUs/Mapping_Path_Tracing_to_the_GPU) | C++17 CPU + CUDA/OptiX | AOT C++/PTX | ~1,000 B/active wavefront sample (~1 GB queues capped via scanline passes) | Wavefront + SoA (`PixelSampleState`) fixes GPU warp divergence | CUDA/OptiX-only GPU; wavefront slower than megakernel on CPU |
| **Intel Embree / OSPRay** [SIGGRAPH](https://www.embree.org/papers/2016-Siggraph-Embree-talk.pdf) | C++ + ISPC (SSE/AVX2/AVX-512/NEON) | Zero shader compile | **50–100 B/tri** incl. BVH; heavy C++/ISPC/TBB/OIDN | `bvh4.triangle4` / `bvh8.triangle4`, native quads (`2×` lower RAM) | C++/ISPC incompatible with `<1 MB` pure-Rust WASM |
| **Helio (Pulsar)** (2026) [Compute](https://pulsarnative.com/blog/2026-06-29-compute-over-cpu) | Rust + `wgpu` | Static pass crates | Requires bindless + MDI `wgpu` | O(1) CPU frame cost; compute frustum/Hi-Z/meshlet culling (**397 µs** for 12k objs @ 1080p) | Bindless/MDI unavailable on core WebGPU & CPU |

### Verified `wgpu` & `rust-gpu` Engineering Findings (2026)
- **`gfx-rs/wgpu#9713` (June–Sept 2026):** Linking `wgpu` v29–30 even with `default-features = false`, fat LTO, `opt-level = "s"`, `strip = true` adds **~4.5 MiB** (`naga` alone = **863–906 KiB `.text`**, `wgpu_core` = 683 KiB). **Proves Tier 1 core MUST have zero `wgpu` dependency!**
- **`botBehavior/rustgpu-bench` (June 2026):** `rust-gpu` requires nightly `spirv-std 0.10-alpha` and ran **1.84× slower** than hand-written WGSL (1.098 ms vs 0.598 ms on RTX 5070 Ti). **Verdict:** Stay on **stable Rust** for Tier 1 (`jolteon-cpu`) + **hand-tuned WGSL** for Tier 2 (`jolteon-gpu`), sharing identical `#[repr(C)]` `jolteon-ir` structs.

---

## (b) Concrete Rust / SIMD / WASM / `wgpu` Engineering Blueprint

### 1. Zero-Dep Multi-Threading (`std::thread::scope` vs. `rayon`)
- Skip `rayon` in Tier 1 (saves ~80–150 KB binary, 0 external deps, ~10% faster on compute-bound tile loops with stack-local RNG/BVH stacks).
- Order tiles along a **2D Morton (Z-order) curve** (`16×16` PT / `32×32` raster) claimed via a single cache-line-aligned `#[repr(align(64))] AtomicUsize` (`fetch_add(1, Ordering::Relaxed)`). On `wasm32`, run the identical tile closure sequentially (or via Web Workers + `SharedArrayBuffer`).

### 2. Bounded-Memory Tiled Rendering: **4K (`3840×2160`) in `<32 MB` RSS**
| Buffer / Structure | Naive Full-Frame Engine | Bounded Tiled Tier 1 Engine |
|---|---|---|
| Float radiance + variance + aux (`W×H×32 B`) | **265.4 MB** | **128 KB** (`16 threads × 16×16 × 32 B` stack-local) |
| G-Buffer / AOVs | **265.4 MB** | **On-tile stack scratch** (or sliding `64`-row band = **7.8 MB** for À-Trous) |
| Output PNG pixel buffer (`3840×2160×3 B`) | **24.9 MB** | **184 KB** single tile-row strip streamed straight to incremental `fdeflate` PNG |
| Scene BVH + Mesh (100k tris) | ~12–20 MB | **~6.4 MB** compact indexed SoA + BVH4 |
| **Total 4K RSS (100k tris, 16 threads)** | **>570 MB RSS** | **~8–12 MB (raw) / ~18–28 MB (denoised) — strictly `<32 MB`!** |

### 3. Branchless 4-Wide SIMD (`NEON` / `AVX2` / `wasm32 simd128`)
- Never pack `(x, y, z, pad)` into 1 SIMD lane (wastes 25% + horizontal shuffles). Use **4-wide SoA (`F32x4`, `I32x4`)** (~150 LOC internal wrapper over `core::arch::{aarch64, x86_64, wasm32}` + scalar fallback) for:
  1. `BVH4_CPU` single-ray vs 4 child AABBs + WiVe octant permutation + `Tri4SoA` Woop intersection.
  2. `2×2` primary & shadow ray packets.
  3. `2×2` quad software rasterizer edge functions.

### 4. Tier 2 (`jolteon-gpu`): Zero-Stutter `wgpu` Compute / Raster
- **O(1) Pipelines (~4–6 total):** Single precompiled WGSL uber-shader + `array<vec4<u32>>` Cycles-style SVM interpreter → **~150–400 ms** cold compile once (`<20 ms` warm with `wgpu::PipelineCache`) regardless of material count (eliminates EEVEE's 21.5 s and `vork`'s 80–251 s stalls).
- Exact `#[repr(C)]` std140/std430 ABI parity with `jolteon-ir` verified by `const_assert_eq!`.

### 5. Ultra-Fast Zero-Dep PNG / QOI / EXR Encoding
- **PNG (`fdeflate` + `png-spark` zero-dep subset, ~400 LOC):** Branchless SIMD Paeth/Sub/Up filter + 64-bit zero-run RLE (`leading_zeros()`) + fixed 256-entry PNG-trained Huffman table (no LZ77 hash chains!). Hits **294 MP/s (0.99 GiB/s)** single-threaded (**~1–3 ms** @ `1024²`, `<0.5 ms` multi-threaded with associative Adler-32).
- **QOI:** ~150 LOC internal cache / contact-sheet staging.
- **OpenEXR:** ~250 LOC single-part scanline `f16`/`f32` RLE/ZIP writer (`<10 KB`).

---

## (c) Agent-Native Rendering Design (`--strict` Oracles, `inspect` & `<800`-Token MCP)

Measured 2026 benchmarks ([72 Claude Code `blender-mcp` runs](https://dev.to/jaehyun_cho_0dff271e0d2e5/how-many-tokens-does-blender-mcp-really-use-72-claude-code-runs-and-a-racing-scene-for-047-5hl3); [JQ Visions Benchmark](https://visions.joaoqueiros.com/blog/blender-mcp-vs-headless-ai-automation-benchmark/)) show `blender-mcp` burns **69,606–125,563 tokens (\$0.16–\$0.47)** on trivial edits because agents take screenshots to catch black, occluded, or cropped frames. Rule: *"If a question can be answered by a number, never spend a screenshot on it."*

### 1. The 9 Falsifiable Mathematical `--strict` Invariants

| Invariant | Stage | Mathematical Criterion | Catches |
|---|---|---|---|
| **1. `CAM_CLEAR`** | Pre-render (`<0.2 ms`) | Odd-even parity / winding exterior to all opaque solids + nearest surface $> 1.05 \cdot z_{\text{near}}$ | Camera inside mesh / clipping wall |
| **2. `FRAME_OK`** | Pre-render | Projected hero AABB in frustum; coverage `fill_u, fill_v` within `[min_fill, max_fill]` (default `0.20..0.92`) | Subject behind camera, tiny speck, or too close |
| **3. `CLIP=0`** | Pre-render + ID | Zero hero pixels on 1-px outer frame border | Awkwardly cropped parts at frame edge |
| **4. `VIS_OK`** | Primary / ID | Per named hero object: `visible_px / projected_px >= 0.05` (names exact occluder if hidden!) | Hero hidden behind foreground wall/prop |
| **5. `VAR_OK`** | Post-render | `nan=0`, `inf=0`, $\sigma_Y > 0.01$, $Y_{p99} - Y_{p01} > 0.05$ | Flat grey/black frames, missing lights, `NaN` fireflies |
| **6. `EXP_OK`** | Post-render | Median sRGB $Y_{p50} \in [0.08, 0.55]$, crushed blacks `<40%`, blown whites `<5%` | Under/over-exposure, nuclear lights |
| **7. `FURNACE_OK`** | Material compile | Non-absorbing white-furnace directional albedo $E(\omega_o) \in [0.98, 1.005]$ across angles/roughness | Broken energy-creating/darkening BSDFs |
| **8. `NOISE_OK`** | Adaptive PT | Cycles dual-buffer `p95_err < threshold` (e.g. `0.02`) + `% converged` | Returning unconverged noisy frames |
| **9. `HASH`** | Post-render | 64-bit `blake3`/FNV hash of linear pixels under fixed `--seed` | Race conditions, non-determinism, stale renders |

### 2. Compact ~95-Token Photometric & Spatial `inspect()` Summary
```text
OK [14.2ms cpu:pt 32spp] 1024x1024 hash=9f3a8c1d strict=PASS
cam: pos=(3.2,-4.1,2.4) fov=45 clear=2.84m clip=0 nan=0
photo: Y_p05=0.04 p50=0.22 p95=0.78 | black=1.2% blown=0.3% stdev=0.19 | noise_p95=0.014 (98.4% conv)
objs(3):
  hero_gear:  uv=[0.18..0.81, 0.14..0.86] fill=63x72% vis=94% border=0 dom=#7a8fa6
  base_plate: uv=[0.08..0.92, 0.62..0.95] fill=84x33% vis=71% border=0 dom=#3b3e42
  bolt_01:    OCCLUDED (vis=0% behind=hero_gear)
lights(3): key_area=64% rim_spot=22% env_studio=14% (shadow_cov=31%)
```

### 3. Declarative Pipe DSL & 4-Tool `<800`-Token MCP (`eval`, `inspect`, `tx`, `export`)
```python
import("flange.glb", as="hero")
hero | mat("brushed_steel", base=(0.68,0.72,0.78), metallic=0.95, rough=0.22, aniso=0.6)
     | place(z=0)
stage = studio_cyclorama(size=20, color=(0.14,0.15,0.17), rough=0.85)
rig = env("studio_soft", ev=0.0, rot=35)
    + area_light("key", size=(2.5,1.5), ev=4.2, temp=5600) | aim(hero, az=38, el=42, dist=5)
    + area_light("rim", size=(1.0,3.0), ev=3.5, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
cam = camera(fov=45, fstop=4.0, focus=hero) | frame(hero, fill=0.72, az=32, el=22)
render(cam, engine="pt", spp=64, tone="agx", strict=true)
```
- **4-Tool MCP (~720–780 `o200k` tokens):** `eval` (fused render + auto-rollback on `--strict` fail), `inspect` (photometric/occlusion summary + `(u,v)` pixel ray probe), `tx` (O(1) CoW checkpoint/rollback), `export` (stills, EXR+AOVs, or 1-call `turn6` / `light_matrix` contact sheets).

---

### Primary Reference URLs
- `voyager-so/vork`: https://github.com/voyager-so/vork · https://github.com/voyager-so/vork/blob/main/benchmarks/RESULTS.md · https://deepwiki.com/voyager-so/vork/3.1-pipelines-variants-and-caching
- `marko-koljancic/solarxy`: https://github.com/marko-koljancic/solarxy · https://github.com/marko-koljancic/solarxy/issues/132
- Blender EEVEE `#146340` / `#139454` / `#145347`: https://projects.blender.org/blender/blender/issues/146340
- Cycles Architecture (Sharybin GPC 2025): https://static.graphicsprogrammingconference.com/public/2025/talks/blender-cycles-architecture-of-a-unified-cpu-gpu-path-tracer/Sharybin-blender-cycles-architecture-of-a-unified-cpu-gpu-path-tracer.pdf
- `gfx-rs/wgpu#9713` & `#9052`: https://github.com/gfx-rs/wgpu/issues/9713 · https://github.com/gfx-rs/wgpu/issues/9052
- `botBehavior/rustgpu-bench` (2026): https://github.com/botBehavior/rustgpu-bench
- `fdeflate` / `png-spark`: https://www.fintelia.io/blog/beating-qoi-2/ · https://github.com/stephenberry/png-spark
- `jbikker/tinybvh`: https://github.com/jbikker/tinybvh
- `std::thread` vs `rayon`: https://hwisnu.bearblog.dev/multi-threading-in-rust-stdthread-vs-rayon/
- `blender-mcp` 72-run token benchmark: https://dev.to/jaehyun_cho_0dff271e0d2e5/how-many-tokens-does-blender-mcp-really-use-72-claude-code-runs-and-a-racing-scene-for-047-5hl3
