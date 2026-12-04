# Jolteon — Pure-Rust / WASM Headless EEVEE + Cycles Renderer Research & Architecture Index

*Date: 2026-12-04*  
*Companion engine to [`forma`](../forma) (`forma` → `hullyeah` → `caulker` → **`jolteon`**).*  
*Target Envelope: **`<2 MB` native / `<1 MB` WASM** zero-dependency CPU-first core (zero GPU/EGL/shader-compile stutter, `<32 MB` RSS at 4K), plus an **opt-in `wgpu` GPU turbo crate** sharing byte-identical Scene IR, BSDFs, and `<800`-token MCP + `--strict` math oracles.*

---

## Research Documents

| # | Document | Scope |
|---|---|---|
| **01** | [`01_eevee_fast_hybrid_gi.md`](./01_eevee_fast_hybrid_gi.md) | **Fast / EEVEE-Lite Mode** — Two-level tiled V-Buffer (`64×64` + `4×4`), `8×4` Masked Hi-Z, SSILVB (`u32` 32-sector visibility bitmask AO + 1-bounce GI), Bend Studio 1D contact shadows, PCSS Vogel-IGN, LTC area lights (`4 KB` LUT), Turquin MS-GGX + L2 SH/FIS IBL, optional `64³` EDT `Fast-SDF-AO`, and `1024²` frame budgets. |
| **02** | [`02_cycles_path_tracing_bvh.md`](./02_cycles_path_tracing_bvh.md) | **Cycles-Lite Path Tracing & BVH** — 16-bin SAH BVH2 + Karras-Aila pre-splits, uncompressed 128 B `BVH4_CPU` + WiVe octant permutations (`NEON`/`AVX2`/`wasm128`), Woop (2013) watertight `Tri4SoA`, GPU `CWBVH8` + `H-PLOC`, zero-LUT `ZSobol` + Burley Owen scrambling (`256 B`), Light Tree + Local RIS, Cycles dual-buffer adaptive sampling, and ReSTIR/Path Guiding/MNEE verdicts. |
| **03** | [`03_denoising_color_postfx.md`](./03_denoising_color_postfx.md) | **Zero-ML Denoising, Color Science & Post-FX** — Still-frame Welford-variance À-Trous + albedo demodulation + part-ID guard, Salmi 2024 FLR, OIDN `unet_small` parameter/FLOPs dissection (`320K` params / `334 ms` CPU), exact LUT-free EaryChow Blender AgX & Khronos PBR Neutral code, ACES 2.0 CPU benchmark, Dual Kawase + Karis bloom, thin-lens DoF, and ~250-LOC pure-Rust OpenEXR 2.0 writer. |
| **04** | [`04_materials_lighting_interop.md`](./04_materials_lighting_interop.md) | **OpenPBR v1.1.2 Materials, Zero-Asset Sky/Studio & Interop** — Unified OpenPBR slab/lobe mixture, EON 2025 rough diffuse, F82-Tint, coat darkening, Zeltner 2022 LTC sheen (`6 KB`), Belcour-Barla iridescence (`0 KB`), Random-Walk SSS, glTF 2.0 KHR + minimal `.usda`, Blender 5.0 Multiple Scattering Sky (`0 KB` assets), procedural studio HDRIs, Cycles X shadow catcher, physical camera shift/tilt, and Cryptomatte v1.2.0. |
| **05** | [`05_architecture_optimization_oracles.md`](./05_architecture_optimization_oracles.md) | **Engine Benchmarks, Rust/SIMD/WASM/`wgpu` Blueprint & Agent Oracles** — Verified 2024–2026 benchmarks (`vork`, `solarxy`, Blender EEVEE/Cycles, F3D, Filament, Mitsuba 3, pbrt-v4, Embree, Helio), `wgpu` 4.5 MiB isolation proof, `<32 MB` 4K tiled streaming + `fdeflate` PNG, 9-invariant `--strict` render oracle, ~95-token `inspect()`, and `<800`-token 4-tool MCP. |
| **06** | [`06_blender_workflow_architecture.md`](./06_blender_workflow_architecture.md) | **The 3-Layer Blender Workflow Architecture** — Native pure-Rust `.blend` SDNA reader (2.x–4.x 12 B & 5.0+ 17 B `LargeBHead8` + zstd) with `--strict` modifier/GeoNode preflight, `blake3`-cached `--eval-blender` depsgraph bridge, drop-in `bpy.types.RenderEngine` add-on + `jolteon bake`, top-20 Blender shader nodes via `uint4` SVM, and 1:1 color/unit/light mapping. |

---

## Executive Architecture: Two Modes, Two Tiers, One Shared IR

```text
crates/
├── jolteon-ir/    # Zero-dep #[repr(C)] Scene IR: Camera, Light, OpenPbrMaterial (128 B),
│                  # SvmOp ([u32; 4]), Mesh/SoA, BvhNode, RenderSpec
├── jolteon-bvh/   # 16-bin SAH BVH2 + Karras-Aila pre-splits -> BVH4_CPU (WiVe) & CWBVH8 (GPU)
├── jolteon-cpu/   # TIER 1 CORE (<2 MB native / <1 MB WASM, 0 external crates, 0 GPU):
│                  # - Fast / EEVEE-Lite: 64×64/4×4 V-Buffer, Masked Hi-Z, PCSS+Bend SSS,
│                  #   LTC area lights, MS-GGX/IBL, half-res SSILVB, selective Hi-Z SSR, opt 64³ SDF
│                  # - Path / Cycles-Lite: BVH4+WiVe+Woop Tri4SoA (NEON/AVX2/wasm128), ZSobol+Owen,
│                  #   Light Tree + Local RIS + MIS, Cycles dual-buffer adaptive sampling
│                  # - Zero-ML Post: Firefly + Albedo Demod + Welford À-Trous (+ opt FLR),
│                  #   Analytical AgX / PBR Neutral / ACESFitted, Dual Kawase bloom, fdeflate PNG + EXR
│                  # - Loaders: glTF 2.0 (.glb), minimal OpenUSD (.usda), native .blend SDNA (4.x/5.x)
│                  # - Agent Layer: 9-invariant --strict oracle + ~95-token photometric/spatial inspect()
├── jolteon-dsl/   # Declarative Pipe DSL + GBNF grammar + O(1) CoW tx checkpoints
├── jolteon-cli/   # Native CLI + <800-token 4-tool MCP server + --eval-blender bridge
├── jolteon-wasm/  # wasm32-unknown-unknown + simd128 npm/WASM MCP package (<1 MB .wasm)
└── jolteon-gpu/   # TIER 2 OPT-IN CRATE (excluded from default-members, 0 B in core):
                   # - wgpu compute 2-stage wavefront PT + visibility raster + CWBVH8
                   # - Single precompiled WGSL uber-shader + uint4 SVM (O(1) pipelines, zero stutter)
                   # - Primary ReSTIR DI (turntables) + opt on-demand WGSL OIDN unet_small .tza loader
```

---

## Tier 1 Footprint & Performance Budget

| Tier 1 Core Subsystem | Est. Native Size | Est. WASM Size | Static LUTs |
|---|---:|---:|---:|
| Fast / EEVEE-Lite Raster + SSILVB + Contact + LTC + IBL | ~150–240 KB | ~100–160 KB | ~4–8 KB (LTC) |
| Cycles-Lite Path Tracer (`BVH4`+WiVe+Woop+`ZSobol`+Light Tree) | ~65–85 KB | ~45–60 KB | 256 B (Sobol) |
| OpenPBR v1.1.2 + MS Sky + Studio HDRI + `.glb`/`.usda`/`.blend` + AOVs | ~190–250 KB | ~135–180 KB | ~6 KB (Zeltner sheen) |
| Zero-ML À-Trous + AgX/PBR Neutral + Bloom + `fdeflate` PNG + 250-LOC EXR | ~30–40 KB | ~20–30 KB | 0 KB |
| Pipe DSL + GBNF + 4-Tool MCP + `--strict` Oracle | ~80–120 KB | ~55–85 KB | 0 KB |
| **TOTAL TIER 1 CORE (0 external crates, 0 GPU, 0 ML weights)** | **~515–735 KB** | **~355–515 KB** | **~10–14 KB** |

### Target Performance Envelope (`1024×1024`)
- **Fast / EEVEE-Lite mode (CPU zero-GPU):** **~18–61 ms** native 8-core SIMD / **~75–150 ms** WASM `simd128` (vs. Blender EEVEE's 6–40 s shader compile + GPU/EGL requirement).
- **Path / Cycles-Lite mode (CPU zero-GPU, 16–32 spp denoised):** **~0.3–3 s** native / deterministic bit-identical across runs.
- **4K Peak RSS:** **`<32 MB`** via `16×16` Morton tile workers + `184 KB` streaming tile-row strip encoding (vs. `>570 MB` naive full-frame float buffers).

---

## Phased Roadmap
1. **Phase 1 — Blender 5.x Baseline Audit:** Measure local Blender 5.x EEVEE + Cycles cold-start, shader-compile, render ms, peak RSS, and binary MB across 6 canonical scenes (Forma CAD product, glass/transmission, interior archviz, glossy metal, multi-light, turntable).
2. **Phase 2 — Jolteon `v0.1` Tier 1 Core (CPU + WASM):** `jolteon-ir`, `BVH4`+WiVe+Woop PT, Tiled V-Buffer + SSILVB + LTC EEVEE-Lite, OpenPBR v1.1.2, Blender 5.0 MS Sky + procedural studio HDRIs, Welford À-Trous, AgX + PBR Neutral, `fdeflate` PNG + minimal EXR, `.glb`/`.usda`/native `.blend` SDNA + `--eval-blender` bridge, 9-invariant `--strict` oracle, and `<800`-token 4-tool MCP.
3. **Phase 3 — Jolteon `v0.2` Tier 2 `wgpu` Turbo & Blender Add-on:** Opt-in `jolteon-gpu` crate (`CWBVH8`, single precompiled WGSL uber-shader + `uint4` SVM, 2-stage wavefront PT, turntable ReSTIR DI, on-demand WGSL OIDN `unet_small`) + ~150-LOC `bpy.types.RenderEngine` Blender add-on and `jolteon bake`.
