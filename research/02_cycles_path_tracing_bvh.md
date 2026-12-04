# 02 — Cycles-Style Path Tracing & BVH Architecture (`<2 MB` Native / `<1 MB` WASM + Optional `wgpu` Turbo)

---

## (a) Verified Literature, Papers & SOTA Landscape (2007–2026)

### 1. BVH Construction, Wide Layouts & Ray-Triangle Intersection
- **Binned SAH BVH:** Ingo Wald (2007), *"On Fast Construction of SAH-based Bounding Volume Hierarchies"*, IEEE Symposium on Interactive Ray Tracing — [PDF](https://www.sci.utah.edu/~wald/Publications/2007/FastBuild/download/fastbuild.pdf).
- **Spatial Splits (SBVH):** Martin Stich, Heiko Friedrich, Andreas Dietrich (2009), *"Spatial Splits in Bounding Volume Hierarchies"*, HPG 2009 — [PDF](https://www.nvidia.com/docs/IO/77714/sbvh.pdf).
- **Embree CPU Ray Tracing Kernels (BVH4/BVH8, Triangle4n, Hybrid Traversal):** Ingo Wald, Sven Woop, Carsten Benthin, Gregory S. Johnson, Manfred Ernst (2014), *"Embree: A Kernel Framework for Efficient CPU Ray Tracing"*, ACM TOG (SIGGRAPH 2014) — [PDF](https://www.embree.org/papers/2014-Siggraph-Embree.pdf).
- **Watertight Ray-Triangle Intersection:** Sven Woop, Carsten Benthin, Ingo Wald (2013), *"Watertight Ray/Triangle Intersection"*, JCGT 2(1), pp. 65–82 — [JCGT](https://jcgt.org/published/0002/01/05/) / [PDF](https://jcgt.org/published/0002/01/05/paper.pdf).
- **WiVe (Octant-Ordered Wide Vector BVH4/BVH8 CPU Traversal):** V. Fuetterling, C. Lojewski, F.-J. Pfreundt, B. Hamann, A. Ebert (2017), *"Accelerated Single Ray Tracing for Wide Vector Units"*, HPG 2017 — [DOI](https://doi.org/10.1145/3105762.3105785).
- **Compressed Wide BVH (CWBVH, 80 B/node):** Henri Ylitie, Tero Karras, Samuli Laine (2017), *"Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs"*, HPG 2017 — [PDF](https://users.aalto.fi/~laines9/publications/ylitie2017hpg_paper.pdf).
- **PLOC++ (GPU Bottom-Up BVH):** Carsten Benthin, Radoslaw Drabinski, Lorenzo Tessari, Addis Dittebrandt (2022), *"PLOC++: Parallel Locally-Ordered Clustering for Bounding Volume Hierarchy Construction Revisited"*, PACMCGIT 5(3) — [DOI](https://dl.acm.org/doi/10.1145/3543867).
- **H-PLOC (Single-Kernel GPU BVH + Wide Conversion):** Carsten Benthin, Daniel Meister, Joshua Barczak, Rohan Mehalwal, John Tsakok, Andrew E. Kensler (2024), *"H-PLOC: Hierarchical Parallel Locally-Ordered Clustering for Bounding Volume Hierarchy Construction"*, PACMCGIT (HPG 2024) — [DOI](https://dl.acm.org/doi/10.1145/3675377).
- **Modern CPU/GPU BVH Benchmarks & Rust/C++ Reference Engines (2024–2026):**
  - Jacco Bikker, **TinyBVH v1.9.2** (`BVH4_CPU` WiVe, Bonsai/SBVH, `BVH8_CWBVH`, 2025–2026) — [GitHub](https://github.com/jbikker/tinybvh) & *"BVH Quality: Beyond SBVH"* (May 2025) — [Blog](https://jacco.ompf2.com/2025/05/20/bvh-quality-beyond-sbvh/).
  - Daniel Griffin, **OBVHS** (Rust PLOC + Reinsertion + Pre-Splits + CWBVH) & **Tray Racing** (`wgpu` + CPU benchmarks, updated Feb 2026) — [OBVHS](https://github.com/DGriffin91/obvhs) / [Tray Racing](https://github.com/DGriffin91/tray_racing) / [CWBVH SIMD source](https://docs.rs/obvhs/latest/src/obvhs/cwbvh/simd.rs.html).
  - Daniel Meister & Jiří Bittner (2022), *"Performance Comparison of Bounding Volume Hierarchies for GPU Ray Tracing"*, JCGT 11(4) — [PDF](https://jcgt.org/published/0011/04/01/paper.pdf).

### 2. Wavefront vs. Megakernel Architecture
- **Wavefront Path Tracing:** Samuli Laine, Tero Karras, Timo Aila (2013), *"Megakernels Considered Harmful: Wavefront Path Tracing on GPUs"*, HPG 2013 — [PDF](https://research.nvidia.com/sites/default/files/pubs/2013-07_Megakernels-Considered-Harmful/laine2013hpg_paper.pdf).
- **pbrt-v4 CPU vs GPU Wavefront Analysis:** Matt Pharr, Wenzel Jakob, Greg Humphreys (2023), *Physically Based Rendering, 4th ed.*, Ch. 15 *"Wavefront Rendering on GPUs"* — [pbr-book.org](https://pbr-book.org/4ed/Wavefront_Rendering_on_GPUs).
- **WebGPU & Recent Wavefront Benchmarks (2024–2026):**
  - Simon Stucki & Philipp Ackermann (2024), *"Physically-based Path Tracer using WebGPU and OpenPBR"* — [arXiv:2407.19977](https://arxiv.org/abs/2407.19977).
  - University of Utah (2026), *"Megakernel vs Wavefront GPU Path Tracing"* (RTX 3060 Ti Nsight profiling) — [arXiv:2605.27323](https://arxiv.org/html/2605.27323).
  - Fulun Ma & Benran Hu (CMU 15-618), *"Wavefront Path Tracing"* (2-stage vs 3-stage vs megakernel vs 16-core CPU) — [PDF](https://zymk9.github.io/cmu15618_project/file/final.pdf).

### 3. Low-Discrepancy & Blue-Noise Sampling
- **PMJ02 / PMJ02BN:** Per Christensen, Andrew Kensler, Charlie Kilpatrick (2018), *"Progressive Multi-Jittered Sample Sequences"*, CGF 37(4) (EGSR 2018), pp. 21–33 — [DOI](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.13472).
- **Screen-Space Blue-Noise Error (Precomputed):** Eric Heitz, Laurent Belcour, Victor Ostromoukhov, David Coeurjolly, Jean-Claude Iehl (2019), *"A Low-Discrepancy Sampler that Distributes Monte Carlo Errors as a Blue Noise in Screen Space"*, SIGGRAPH 2019 Talks — [DOI](https://doi.org/10.1145/3306307.3328191).
- **Hash-Based Owen Scrambling (Zero-LUT):** Brent Burley (2020), *"Practical Hash-based Owen Scrambling"*, JCGT 9(4), pp. 1–20 — [JCGT](https://jcgt.org/published/0009/04/01/) / [PDF](https://jcgt.org/published/0009/04/01/paper.pdf).
- **Z-Order Blue-Noise Sobol (`ZSobolSampler`):** Abdalla G. M. Ahmed & Peter Wonka (2020), *"Screen-Space Blue-Noise Diffusion of Monte Carlo Sampling Error via Hierarchical Ordering of Pixels"*, ACM TOG 39(6) — [DOI](https://doi.org/10.1145/3414685.3417881); implemented as the default sampler in pbrt-v4 — [pbr-book.org Ch. 8.7.6](https://www.pbr-book.org/4ed/Sampling_and_Reconstruction/Sobol_Samplers).
- **Blender Cycles 4.x/5.x Samplers:** [Blender Cycles Sampling Patterns Docs](https://developer.blender.org/docs/features/cycles/sampling_patterns/) & [Blender 5.x Sampling Manual](https://docs.blender.org/manual/en/latest/render/cycles/render_settings/sampling.html).

### 4. Many-Light Importance Sampling & ReSTIR
- **Light Tree:** Alejandro Conty Estevez & Christopher Kulla (2018), *"Importance Sampling of Many Lights with Adaptive Tree Splitting"*, PACMCGIT (HPG 2018) — [DOI](https://doi.org/10.1145/3233305); Cycles single-sample min/max variant — [Cycles `tree.h`](https://github.com/blender/cycles/blob/eadd32bb/src/kernel/light/tree.h).
- **Spherical Gaussian Light Tree (2024 SOTA):** Yusuke Tokuyoshi, Sho Ikeda, Paritosh Kulkarni, Takahiro Harada (2024), *"Hierarchical Light Sampling with Accurate Spherical Gaussian Lighting"*, SIGGRAPH Asia 2024 — [DOI](https://dl.acm.org/doi/10.1145/3680528.3687647).
- **ReSTIR DI:** Benedikt Bitterli, Chris Wyman, Matt Pharr, Peter Shirley, Aaron Lefohn, Wojciech Jarosz (2020), *"Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting"*, ACM TOG (SIGGRAPH 2020) — [DOI](https://doi.org/10.1145/3386569.3392481).
- **GRIS & ReSTIR PT (including Offline ReSTIR analysis):** Daqi Lin, Markus Kettunen, Benedikt Bitterli, Jacopo Pantaleoni, Cem Yuksel, Chris Wyman (2022), *"Generalized Resampled Importance Sampling: Foundations of ReSTIR"*, ACM TOG 41(4) — [DOI](https://dl.acm.org/doi/10.1145/3528223.3530158) / [PDF](https://www.cwyman.org/papers/sig22_foundationsOfReSTIR.pdf).

### 5. Path Guiding, Caustics (MNEE/SMS), Adaptive Sampling, RR & MIS
- **Practical Path Guiding (SD-Tree):** Thomas Müller, Markus Gross, Jan Novák (2017), *"Practical Path Guiding for Efficient Light-Transport Simulation"*, CGF 36(4) (EGSR 2017) — [PDF](https://studios.disneyresearch.com/wp-content/uploads/2019/03/Practical-Path-Guiding-for-Efficient-Light-Transport-Simulation.pdf).
- **Parallax-Aware vMF Mixtures:** Lukas Ruppert, Sebastian Herholz, Hendrik P. A. Lensch (2020), *"Robust Fitting of Parallax-Aware Mixtures for Path Guiding"*, ACM TOG (SIGGRAPH 2020) — [DOI](https://doi.org/10.1145/3386569.3392421).
- **Production Path Guiding & OpenPGL (2025–2026):**
  - Sebastian Herholz, Martin Šik, Lea Reichardt, Marco Manzi (2025), *"Path Guiding in Production and Recent Advancements"*, SIGGRAPH 2025 Course — [DOI](https://dl.acm.org/doi/full/10.1145/3721241.3733994) & [OpenPGL ASWF Proposal (Dec 2025)](https://tac.aswf.io/meetings/2025-12-10/OpenPGL-ASWF-project-proposal.pdf).
  - F. Zheng, C. Peters, S. Herholz, M. Manzi, E. Eisemann (2026), *"Illumination-Aware Spatial Subdivision for Path Guiding"*, EGSR 2026 — [PDF](https://momentsingraphics.de/Media/EGSR2026/zheng2026-guiding_subdivision-paper.pdf).
  - Bora Yalçıner & Ahmet Oğuz Akyüz (2024), *"Path Guiding for Wavefront Path Tracing: A Memory Efficient Approach for GPU Path Tracers"* (SVO-based) — [arXiv:2405.06997](https://arxiv.org/abs/2405.06997).
- **Manifold NEE & SMS:**
  - Johannes Hanika, Marc Droske, Luca Fascione (2015), *"Manifold Next Event Estimation"*, CGF 34(4) (EGSR 2015) — [DOI](https://doi.org/10.1111/cgf.12681) & [Cycles MNEE commit `1fb0247497`](https://projects.blender.org/blender/blender/commit/1fb0247497b27632f2a15b5ce803336e6e495255).
  - Tizian Zeltner, Iliyan Georgiev, Wenzel Jakob (2020), *"Specular Manifold Sampling for Rendering High-Frequency Caustics and Glints"*, ACM TOG (SIGGRAPH 2020) — [DOI](https://doi.org/10.1145/3386569.3392408).
- **Adaptive Sampling, Russian Roulette & Optimal MIS:**
  - Blender Cycles Adaptive Sampling (`film_adaptive_sampling_convergence_check`) — [Cycles `adaptive_sampling.h`](https://github.com/blender/cycles/blob/63022e5d/src/kernel/film/adaptive_sampling.h).
  - Jiří Vorba & Jaroslav Křivánek (2016), *"Adjoint-Driven Russian Roulette and Splitting in Light Transport Simulation"*, ACM TOG (SIGGRAPH 2016) — [PDF](https://cgg.mff.cuni.cz/~jaroslav/papers/2016-adrrs/2016-vorba-adrrs-paper.pdf).
  - Ivo Kondapaneni et al. (2019), *"Optimal Multiple Importance Sampling"*, ACM TOG 38(4) — [Project](https://cgg.mff.cuni.cz/~jaroslav/).

---

## (b) Speedups, Memory/Binary Footprint Costs & Rust / SIMD / WASM / `wgpu` Engineering Tricks

### 1. BVH Builders: CPU/WASM vs. GPU Tradeoffs

| Builder | Build Speed | Ray-Trace Quality (vs. Full-Sweep SAH) | RAM Overhead | Best Target |
|---|---|---|---|---|
| **Binned SAH (8–16 bins, Wald 2007)** | ~200k tris in `<10 ms` (SIMD multi-core); ~2–5 ms for 50k tris | `-6%` CPU / `-21%` GPU on Bistro vs full-sweep; close on uniform CAD meshes | 1× refs | **Phase 1 CPU & WASM Core** |
| **Binned SAH + Spatial Splits / Pre-Splits (SBVH, Stich 2009 / Karras & Aila 2013)** | ~3–5× slower than binned SAH (~69 ms for 262k tris in TinyBVH) | **+48.9% CPU / +77.7% GPU** ray throughput over full-sweep on mixed-scale scenes (Bistro); huge win on long diagonal CAD/architectural tris | +15–30% refs (cap at 1.3×–1.5×) | **Phase 1.5/2 CPU & WASM** (use Embree's cheap 1-plane center spatial split or Karras-Aila pre-split!) |
| **PLOC++ (Benthin 2022)** | 1.9–2.3× faster than PLOC; GPU multi-pass sync bottleneck | Within 4–12% SAH of offline PRBVH | ~2× working buffers | Superseded by H-PLOC |
| **H-PLOC (Benthin 2024)** | **0.8–1.0 GTri/s** on GPU (1.6–4.4× faster BVH2 than PLOC++, within 15% of LBVH; 1M instances in 2.2 ms); single kernel launch | Same SAH as PLOC++ / ATRBVH; `-0.4%` CPU / `-9.4%` GPU vs full-sweep on Bistro | Morton + wave-sized cluster scratch | **Phase 2 Optional `wgpu` GPU Builder** (for dynamic scenes; static scenes can build on CPU and upload CWBVH) |

**Key Engineering Tricks:**
- **CPU/WASM BVH Builder Trick (Embree 2014 + Bikker 2025):** Standard 8–16 bin centroid SAH is tiny (~200 LOC, ~8 KB binary). Adding **Karras & Aila (2013) triangle pre-splitting** (split only large/diagonal triangles whose AABB volume vastly exceeds triangle area *before* building, capped at +25% total refs) or **Embree's single-center-plane spatial split** captures ~80% of full SBVH's +48% speedup without the 256-bin chopped-clipping complexity or 5× build-time penalty.
- **Collapse BVH2 → BVH4 (CPU/WASM) vs. BVH2 → CWBVH8 (GPU):**
  - **On CPU & WASM: Use uncompressed 4-wide `BVH4` (NOT CWBVH8, NOT BVH8!).**
    1. **ISA Parity:** `BVH4` maps 1:1 to `f32x4` across **all three** targets: x86_64 SSE4.1/AVX2 (`__m128`), aarch64 NEON (`float32x4_t`), and WASM SIMD128 (`v128` `f32x4_*`). One ~120-LOC `SimdF32x4` abstraction covers every CPU + browser!
    2. **Empirical CPU Winner:** TinyBVH (2025) proved `BVH4_CPU` (WiVe) gives **~3.5× more rays/s** than scalar BVH2 and *beats* `BVH8_CPU` on modern AVX2/NEON due to lower register pressure and tighter L1 footprint.
    3. **CWBVH Decompression Penalty on CPU:** `obvhs`'s own `cwbvh/simd.rs` explicitly documents that unpacking quantized `u8` child bounds (`get_q`) is the single hottest bottleneck on CPU. Uncompressed `f32` `BVH4` avoids all decompression math!
  - **On GPU (`wgpu`): Collapse BVH2 → 80-byte `CWBVH` (Ylitie et al. 2017).**
    - Node layout: 12 B origin `p: [f32; 3]` + 3 B shared `u8` exponents `e: [u8; 3]` + 1 B `imask` + 4 B `child_base_idx` + 4 B `tri_base_idx` + 8 B `meta: [u8; 8]` + 48 B quantized AABBs (`6 × [u8; 8]`) = **80 bytes = 10 B/child** (**1:3.2 compression**, **35–60% total BVH RAM**).
    - **Speedup:** **1.9–2.1× faster incoherent rays** vs stackless binary BVH (**2.24–2.70×** vs baseline BVH2) on GPUs because bounce rays are VRAM-bandwidth-bound.

### 2. SoA Memory Layouts, SIMD Traversal & Watertight Intersection

```rust
// Cache-line aligned BVH4 node: 112 bytes (padded to 128 B = 2 cache lines)
#[repr(C, align(64))]
struct Bvh4Node {
    min_x: [f32; 4], max_x: [f32; 4],
    min_y: [f32; 4], max_y: [f32; 4],
    min_z: [f32; 4], max_z: [f32; 4], // 96 B
    child: [u32; 4],                 // bit 31 = leaf flag; leaf encodes (tri4_offset, count) — 16 B
    octant_perm: [u8; 8],            // WiVe 8×u8 octant permutation table — 8 B
    _pad: [u8; 8],                   // Total = 128 B aligned
}

// SoA 4-Triangle Leaf (Watertight Woop 2013): 160 B total (2.5 cache lines)
#[repr(C, align(16))]
struct Tri4SoA {
    v0x: [f32; 4], v0y: [f32; 4], v0z: [f32; 4],
    v1x: [f32; 4], v1y: [f32; 4], v1z: [f32; 4],
    v2x: [f32; 4], v2y: [f32; 4], v2z: [f32; 4],
    prim_id: [u32; 4],
}
```

- **Watertight Ray-Triangle (Woop et al. 2013) vs. Möller-Trumbore:**
  - Precompute per-ray shear/scale constants **once per ray** (`kz = argmax(|d.x|, |d.y|, |d.z|)`, `kx, ky`, `sx = -d[kx]/d[kz]`, `sy = -d[ky]/d[kz]`, `sz = 1/d[kz]`, ~15 cycles).
  - Testing 4 triangles in `Tri4SoA` via `f32x4` is **strictly branchless**; rare `det == 0` fallback to `f64` triggers ~1 in $10^6$ intersections. Eliminates shared-edge cracks on watertight CAD/polyhedral meshes to `<1 in 50M` (and `0` with conservative `1 + 3 * gamma(3)` AABB tmax padding during slab tests).
- **WiVe Octant-Ordered Traversal (Fuetterling et al. 2017):** Store the 8 precomputed child-order permutations in the 8 bytes of tail padding inside `Bvh4Node`, indexed by ray sign octant `((d.x<0)<<2)|((d.y<0)<<1)|(d.z<0)`. Replaces dynamic `t_min` sorting with O(1) shuffle ordering (**+15–25% speedup**).
- **Gotcha (`pbrt-r4` #29):** Always pass the ray's actual `t_max` (not the child AABB's `t_far`) into primitive intersection, or flat axis-aligned quads/area lights lose ~20% of hits due to zero-thickness AABB precision!

### 3. Sampling & Blue-Noise Error Distribution (8–32 spp)

| Sampler | Visual Quality at 8–32 spp | Binary LUT Size | Code Size | Adaptive / Progressive? |
|---|---|---|---|---|
| **Independent / PCG** | Poor (high-variance clumps) | 0 B | ~0.2 KB | Yes |
| **PMJ02BN (Christensen 2018)** | Excellent (blue-noise + `(0,2)` net) | **32 KB – 512 KB** | ~2 KB | Yes |
| **Heitz & Belcour 2019** | Excellent blue noise | **64 KB – 256 KB** | ~2 KB | Limited max spp |
| **`ZSobol` + Burley Hash-Owen (Ahmed & Wonka 2020 + Burley 2020)** | **Excellent** (default in `pbrt-v4`) | **~256 B** (`64 × u32`) | **~2.5 KB** (~120 LOC) | **Yes** |

```rust
#[inline(always)]
fn laine_karras_perm(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50b47c);
    x ^= x.wrapping_mul(0xb82f1e52);
    x ^= x.wrapping_mul(0xc7afe638);
    x ^= x.wrapping_mul(0x8d22f6e6);
    x
}
#[inline(always)]
fn owen_scramble(x: u32, seed: u32) -> u32 {
    laine_karras_perm(x.reverse_bits(), seed).reverse_bits()
}
```

### 4. Many-Light Sampling: Light Tree vs. RIS vs. ReSTIR
- **Light Tree (Conty & Kulla 2018, Cycles min/max variant):** Node struct (48–64 B: AABB, energy, cone axis, `theta_o`, `theta_e`, child indices). Bypass for `<= 32` lights with an O(1) Vose Alias Table.
- **Phase 2 SOTA Upgrade:** **Spherical Gaussian Light Tree (Tokuyoshi et al., SIGGRAPH Asia 2024)** — eliminates near-AABB $1/r^2$ singularity and improves glossy/anisotropic metallic lighting.
- **Single-Pass Local RIS (Talbot 2005):** Draw $M = 4\text{--}8$ cheap candidates, pick 1 winner via streaming reservoir (`w_i = p_hat / p_source`), trace **only 1 shadow ray**. 0 B framebuffer RAM, ~30 LOC.
- **ReSTIR DI / GI / PT Verdict:** **DO NOT use ReSTIR on CPU/WASM for offline still frames** (Lin et al. 2022 Sec. 6.5 proved temporal reuse *hurts* offline progressive convergence, plus 130–300+ MB G-buffer/reservoir RAM destroys CPU tile cache). **DO use primary-vertex unbiased pairwise-MIS ReSTIR DI in Phase 2 Tier-2 `wgpu`** for interactive 1–4 spp turntable previews & 100+ emitter scenes (6×–60× speedup).

### 5. Wavefront vs. Megakernel (CPU vs. `wgpu`)
- **CPU / WASM → Tile-Based Megakernel (`16×16` Morton tiles):** Keeps ~128 B path state in L1/registers; beats wavefront on CPU (`pbrt-v4` Ch. 15).
- **Tier 2 `wgpu` GPU → 2-Stage Wavefront Path Tracer:** Fixed pool (`256K`–`1M` paths in SoA storage buffers = 40–160 MB VRAM) with 3 WGSL compute kernels per bounce (`shade_and_logic`, `trace_closest`, `trace_shadow`). Verified **+16% to +179%** speedup over GPU megakernel.

### 6. Path Guiding, Caustics (MNEE/SMS), Adaptive Sampling, RR & MIS
- **Path Guiding:** Defer to Phase 2 opt-in for `spp >= 64` interior scenes (lightweight pure-Rust Spatial Hash Grid + 4-lobe online vMF mixture capped at 4–8 MB RAM + Herholz 2025 defensive RIS + Vorba 2016 ADRRS). Skip OpenPGL C++ FFI.
- **Caustics (MNEE / SMS):** Defer MNEE (Hanika 2015) to Phase 2 opt-in smooth-normal glass casters. In Phase 1, ship **Transparent Architectural Glass Shadow Approximation + Filter Glossy / Path Regularization** (~25 LOC).
- **Cycles Dual-Buffer Adaptive Sampling:** Store `I` (all samples) and `A` (even samples) + 3×3 morphological dilation → **2×–4× speedup** on studio/CAD renders.
- **Russian Roulette:** Start after `min_bounces = 3`, survival $q = \text{clamp}(\max(\beta) \cdot \eta_{\text{scale}}^2, 0.05, 0.95)$.
- **MIS & Fireflies:** Veach Power Heuristic ($\beta = 2$), indirect-only radiance clamping (`10.0`), Filter Glossy, and 2D HDRI Alias/CDF weighted by $L\sin\theta$.

---

## (c) Recommended Phase 1 vs. Phase 2 Path-Tracer Stack

### Phase 1: Minimal, Ultra-Fast Pure-Rust / WASM Core (~1,670 LOC / ~67 KB native / ~50 KB WASM, 0 deps)
- 16-bin Centroid SAH BVH2 + Karras-Aila pre-splitting (cap +25% refs) → **BVH4 + WiVe octant perm** (`f32x4` SSE/NEON/WASM128) + **Woop (2013) Watertight `Tri4SoA`**.
- **`ZSobol` + Burley Hash-Owen** (256 B LUT).
- **Binary Light Tree** (O(1) Alias Table for `<=32` lights) + **HDRI 2D CDF** + **Local RIS (`M=4`)** + **MIS ($\beta=2$)**.
- **Tile-based CPU Megakernel** (`16×16` tiles) + **Cycles Dual-Buffer Adaptive Sampling** + **Indirect Clamping (`10.0`)** + **Filter Glossy** + **Transparent Glass Shadow approx**.

### Phase 2: SOTA Extensions & Optional `jolteon-gpu` (`wgpu`) Crate
- `CWBVH8` (80 B/node) + optional `H-PLOC` GPU builder + **2-stage wavefront PT** + **turntable/many-light primary ReSTIR DI**.
- **Spherical Gaussian Light Tree (2024)** + opt-in **4 MB Spatial-Hash vMF Path Guiding (`spp >= 64`)** + opt-in **MNEE** for smooth-normal glass.

### Explicit Cuts from Core
- PMJ02BN / Heitz precomputed blue-noise tables (32–512 KB waste vs. 256 B `ZSobol`+Burley).
- CPU Wavefront PT & dynamic ray packets; CPU `CWBVH8`; offline CPU ReSTIR; OpenPGL C++ FFI; BDPT / VCM / Optimal MIS.
