# 01 — Fast / EEVEE-Style Mode for a Headless Pure-Rust / WASM Renderer

**Target Envelope:** `1024×1024` frame in **20–150 ms on CPU (zero GPU)**, **<2 MB native / <1 MB WASM core**, optional GPU turbo crate, deterministic/falsifiable output.

---

## (a) Top Papers, Techniques & Verified Engineering Sources

### 1. Ultra-Fast CPU/WASM Software Rasterization & Visibility Buffers
| Paper / Source | Authors & Year | Key Algorithmic Contribution | URL |
|---|---|---|---|
| **The Visibility Buffer: A Cache-Friendly Approach to Deferred Shading** | Burns & Hunt (JCGT 2013) | Stores only a 4–8 byte `(instance_id, tri_id)` + depth per pixel instead of a 20–48 B G-Buffer. Eliminates over-shading and cuts framebuffer memory traffic by 4–6×. Reconstructs perspective-correct barycentrics and analytic screen-space derivatives in a deferred shading pass. | https://jcgt.org/published/0002/02/04/paper.pdf |
| **Comparative Study of High Performance Software Rasterization Techniques** | Frolov, Galaktionov & Barladyan (2020) | Benchmarks pitch-linear vs. tiled framebuffers on CPU: **two-level tiling (`64×64` bins + `4×4` micro-tiles)** improves performance by **up to 60%** over pitch-linear due to L1/L2 locality and aligned SIMD loads/stores, beating Morton-code layouts (whose address math breaks SIMD row loads) and matching/beating OpenSWR. | https://doi.org/10.20948/mathmontis-2020-47-13 |
| **Masked Software Occlusion Culling** | Hasselgren, Andersson & Akenine-Möller (HPG 2016) | Replaces full-res Hi-Z mip generation with an **8×4 tile hierarchical depth representation** storing `(Z0_max, Z1_max, u32 bitmask)` in SoA layout. **3–4× faster** than standard Hi-Z, uses **~10% memory** of a full depth buffer, culls **98%** of triangles culled by full-res Z, and requires zero separate Hi-Z downsample pass. | https://www.intel.com/content/dam/develop/external/us/en/documents/masked-software-occlusion-culling-779241.pdf |
| **Optimizing the Basic Rasterizer / Software Occlusion Culling Series** | Fabien Giesen (2013) | Definitive CPU SIMD half-space edge-function blueprint: 4-bit fixed-point subpixel snapping, 4-triangle SIMD setup, `2×2` quad edge stepping, binned tile L2 residency. Achieved **3.03× total speedup** (**13.06 ms → 4.31 ms**). | https://fgiesen.wordpress.com/2013/02/10/optimizing-the-basic-rasterizer/ |
| **Vertex Attribute Interpolation and Analytical Derivatives** | Chao Jia (2021) | Closed-form perspective-correct screen-space partial derivatives ($\partial A/\partial x, \partial A/\partial y$) directly from 3 vertex NDC positions & $1/w_i$ for Visibility Buffers—zero `2×2` helper-lane waste and zero silhouette derivative artifacts. | https://chaojia.github.io/posts/21-11-29-vertex-attrib-interp/ |
| **Deferred Attribute Interpolation / UE5 Nanite V-Buffer** | Schied & Dachsbacher (HPG 2015); Karis et al. (2021) | Packs `u64 = (depth_u32 << 32) | vis_id` (Reverse-Z) for single-word depth+ID update; splits rasterization into tile-binned SW pass + material-sorted deferred resolve. | https://doi.org/10.1145/2790060.2790066 |

### 2. Fast Global Illumination, AO & Soft Shadows (No Heavy Raytracing)
| Paper / Source | Authors & Year | Key Algorithmic Contribution | URL |
|---|---|---|---|
| **Screen Space Indirect Lighting with Visibility Bitmask (SSILVB)** | Therrien, Levesque & Gilet (2023) | **The single highest-ROI GI/AO paper for CPU/WASM.** Extends GTAO by replacing 2 horizon angles with a single **`u32` 32-sector visibility bitmask** per hemisphere slice. Adds ~15 ALU ops/sample (+0.01–0.02 ms on RTX 2080 vs. GTAO), handles **thin-surface thickness** (light passing behind objects), computes **AO + 1-bounce colored indirect diffuse + multi-cone directional ambient** simultaneously in `O(1)` bit ops (`popcnt`, bit shifts). **Adopted by Blender EEVEE Next.** | https://arxiv.org/html/2301.11376v2 |
| **Practical Real-Time Strategies for Accurate Indirect Occlusion (GTAO / GTSO)** | Jimenez, Wu, Pesce & Jarabo (EGSR/Activision 2016–2017) | Radiometrically accurate cosine-weighted horizon integration, **multi-bounce AO approximation** (cubic albedo polynomial recovering lost interreflection energy without extra traces), bent normals, and specular occlusion (GTSO). | https://www.activision.com/cdn/research/Practical_Real_Time_Strategies_for_Accurate_Indirect_Occlusion_NEW%20VERSION_COLOR.pdf |
| **Screen Space Shadows (Contact Shadows)** | Graham Aldridge / Bend Studio (SIGGRAPH 2023) | Dispatches 1D wavefronts **along screen-space lines radiating from the projected light**, perspective-correcting depth `(z - lightZ)/dist` so light rays become parallel 1D slices. Massive L1 cache coherence (every depth sample reused across 64 pixels along the ray), ~12–16 steps eliminate shadow-map acne/peter-panning on small CAD/architectural crevices. | https://www.bendstudio.com/blog/inside-bend-screen-space-shadows/ |
| **Radiance Cascades & 3D Scaling Analysis** | Sannikov (2023–2024); Osborne & Sannikov (2024, Bilinear Fix); Dell'Ova (2025, 3D RC Thesis) | Penumbra-condition probe hierarchy ($\Delta_p \sim 2^i, \Delta_\omega \sim 2^{-i}, t_i \sim 2^i$) giving noiseless single-shot GI with total cascade cost $< 2\times \text{cost}(C_0)$. **Crucial caveat from Sannikov & 2025 benchmarks:** Cascade 0 constant factor is huge—3D RC requires voxelizing/storing $C_0$ ($O(N^3)$ memory); even 2D/screen-space RC takes **160 MiB at 1024²** (TypeGPU benchmark), and Bilinear Fix costs **4× rays**. | https://github.com/Raikiri/RadianceCascadesPaper/blob/main/RadianceCascades.tex ; https://bth.diva-portal.org/smash/get/diva2:2007296/FULLTEXT01 |
| **Holographic Radiance Cascades (HRC)** | Freeman, Sannikov & Margel (2025) | Eliminates RC ringing & penumbra blur via directional probe grids + ray-extension acceleration; **7.67 ms at 1024² on RTX 3080 Laptop** (10× lower RMSE than 52 spp PT). **Fatal for 3D CPU/WASM:** 3D HRC scales as **$O(N^4)$ memory** and 2D ray-extension structures need ~0.5 GB at 1080p. Great for optional GPU 2D/screen-space GI, **NOT** for <2 MB CPU/WASM core. | https://arxiv.org/pdf/2505.02041 |
| **Dynamic Occlusion with Signed Distance Fields** | Daniel Wright (SIGGRAPH 2015, UE4/UE5) | Single-ray sphere tracing through object/global SDFs yields **area-light penumbras for free** via `min(k * d / t)` (Quilez/Wright cone ratio); 9-cone hemisphere SDF AO yields medium-range world-space sky occlusion + bent normals without screen-space misses. | https://advances.realtimerendering.com/s2015/DynamicOcclusionWithSignedDistanceFields.pdf |
| **Distance Transforms of Sampled Functions (Separable Linear-Time EDT)** | Felzenszwalb & Huttenlocher (2012) | Exact $O(d \cdot N)$ Euclidean Distance Transform via 1D lower envelope of parabolas along X, Y, Z axes. Builds a $64^3$ (262k voxel) SDF on CPU in **~1–3 ms**—ideal for Forma's watertight polyhedra (exact interior sign via winding/voxel parity). | https://www.theoryofcomputing.org/articles/v008a019/v008a019.pdf |
| **Percentage-Closer Soft Shadows (PCSS) + Vogel Disk + IGN** | Fernando (SIGGRAPH 2005); Jimenez (2014) | 3-step contact-hardening soft shadows (blocker search → $w_{\text{pen}} = w_{\text{light}}(d_R - d_B)/d_B$ → variable-radius PCF). Pairing a **16-tap Vogel spiral disk** with per-pixel **Interleaved Gradient Noise (IGN)** rotation eliminates banding with 16 taps instead of 121. | https://download.nvidia.com/developer/presentations/2005/SIGGRAPH/PCSS.pdf ; https://gamedev.net/tutorials/programming/graphics/contact-hardening-soft-shadows-made-fast-r4906 |
| **Hi-Z Screen-Space Reflections & Stochastic SSR** | Uludag (GPU Pro 5, 2014); Stachowiak & Uludag (SIGGRAPH 2015) | Min-Z quadtree (Hi-Z) skips empty space during SSR; pre-convolved color mip pyramid approximates rough reflection cones; ratio estimator normalizes BRDF weights for sparse/half-res tracing. | https://www.slideshare.net/slideshow/stochastic-screenspace-reflections/51840375 |

### 3. Blender EEVEE-Next Architecture Lessons (4.2 – 4.5 / 5.x)
| Source | Key Technical Insights | URL |
|---|---|---|
| **Blender 4.2 & 4.5 LTS EEVEE Docs + Shadow Module** | Replaced legacy shadow maps with **Virtual Shadow Maps (VSM)** (single physical atlas, GPU page tagging, clipmaps for sun / cubemaps for local lights) + **Shadow Map Ray Tracing** (1–4 jittered rays, up to 6–16 steps, storing Euclidean distance instead of Z). Blender 4.5 added **Reverse-Z** and **Shadow Terminator Bias** (critical for low-poly CAD/faceted meshes!). | https://developer.blender.org/docs/features/eevee/modules/shadow/ ; https://developer.blender.org/docs/release_notes/4.5/eevee/ |
| **EEVEE-Next Horizon Scan (PR #114259 & PR #118924)** | Clément Foucault implemented **Therrien & Levesque (2023) Visibility Bitmask** directly as EEVEE's *Horizon Scan* for rough surfaces (`roughness` blend mask), falling back to Hi-Z screen-trace only for smooth surfaces. PR #118924 upgraded Horizon Scan to output **Spherical Harmonics** so all BSDF closures reuse one scan (2–3× faster), filtered at trace-res and upsampled with **4 bilateral bilinear taps**. | https://projects.blender.org/blender/blender/pulls/118924 ; https://projects.staging.blender.org/ZedDB/blender/commit/3097d5d8216ddddc596565feb153f73751464c14 |
| **EEVEE-Next Irradiance Cache (PR #108639)** | Uses **L1 Spherical Harmonics** in `4×4×4` brick 3D atlases baked from scene surfels, with visibility rejection/flood-fill to prevent light leaks. | https://projects.blender.org/blender/blender/commit/ddd88c00b45 |

### 4. Fast Analytic Lighting & Image-Based Lighting (IBL)
| Paper / Source | Authors & Year | Key Algorithmic Contribution | URL |
|---|---|---|---|
| **Real-Time Polygonal-Light Shading with Linearly Transformed Cosines (LTC)** | Heitz, Dupuy, Hill & Neubelt (SIGGRAPH 2016) | Maps isotropic GGX to a clamped cosine via a 4-parameter $3\times 3$ matrix $M^{-1}(\theta_v, \alpha)$, enabling exact closed-form polygonal (rect/disk/tube) studio softbox area lights. | https://dlnext.acm.org/doi/pdf/10.1145/2897824.2925895 |
| **Real-Time Area Lighting: Journey from Research to Production** | Hill & Heitz (SIGGRAPH 2016) | **Eliminates horizon-clipping branch hell** via the vector form factor $F = \sum \frac{\theta}{\sin\theta}(v_1 \times v_2)$ (rational polynomial fit—zero `acos`!) and the algebraic **proxy-sphere horizon clip**: `max((l*l + f.z)/(l + 1.0), 0.0)`—saving the entire 2nd LUT and all polygon clipping branches. | https://advances.realtimerendering.com/s2016/s2016_ltc_rnd.pdf |
| **Practical Multiple-Scattering Compensation for Microfacet Models** | Kulla & Conty (SIGGRAPH 2017); Turquin (2019); Filament (Lagarde/Guy) | Prevents dark rough metals/plastics! Turquin's bare-bones formula scales the single-scatter GGX lobe by `1.0 + F0 * (1.0 / E_ss(NoV, α) - 1.0)`, where `E_ss = dfg.x + dfg.y` is **already free** in the IBL DFG term! Zero extra LUT, ~3 ALU ops. | https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf ; https://google.github.io/filament/main/filament.html |
| **Multiple-Scattering Microfacet Model for Real-Time IBL** | Fdez-Agüera (JCGT 2019) | Extends split-sum IBL to perfect furnace-test energy conservation using existing DFG `F_ss + F_ms` + L2 SH irradiance at virtually zero runtime cost. | https://jcgt.org/published/0008/01/03/paper.pdf |
| **Efficient Representation for Irradiance Environment Maps (L2 SH)** | Ramamoorthi & Hanrahan (SIGGRAPH 2001) | 9 SH coefficients ($l \le 2$) reproduce diffuse irradiance to **~1% average error** in $O(9S)$ prefilter time (**<0.2 ms on CPU** for a 128×64 env map). | https://graphics.stanford.edu/papers/envmap/envmap.pdf |
| **Real Shading in UE4 + Filtered Importance Sampling + Analytic DFG** | Karis (2013); Colbert & Krivanek (2007); Narkowicz (2014) | Split-sum GGX IBL (`LD * DFG`). Using **mip-filtered importance sampling** ($l = \max(\frac{1}{2}\log_2(\frac{W\cdot H}{N \cdot p}), 0)$) cuts prefilter samples from 1024 to **16–32 samples/texel** (**<3 ms on CPU**!). Narkowicz's 19-cycle polynomial replaces the DFG LUT with **0 KB** binary size. | https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf ; https://cgg.mff.cuni.cz/~jaroslav/papers/2007-sketch-fis/Final_sap_0073.pdf ; https://knarkowicz.wordpress.com/2014/12/27/analytical-dfg-term-for-ibl/ |

---

## (b) Concrete Optimization Tricks & CPU/WASM Millisecond & Memory Budgets

### Top High-Leverage Engineering Tricks (Visual Quality per Millisecond)

1. **Two-Level Tiled V-Buffer (`64×64` Bins + `4×4` Micro-Tiles) with Packed 64-Bit Vis+Depth:**
   - Store `u64 = (depth_f32.to_bits() as u64) << 32 | vis_id_u32` (Reverse-Z: `1.0` near, `0.0` far, IEEE-754 positive float bit-order preserves monotonic `>` comparison!).
   - A `64×64` bin's V+Z tile is exactly **$4096 \times 8\text{ B} = 32\text{ KB}$**—stays **100% resident in L1d cache** during rasterization (vs. 128–192 KB for a G-Buffer, which thrashes L1/L2).
   - **Combined half-space path (Frolov 2020):** Use SIMD `4×4` blocked half-space tests for triangles >16 px², and direct tight-bbox edge stepping for sub-16 px² triangles; use **4-bit subpixel fixed-point** (`28.4`) with top-left fill rule for watertight crack-free CAD seams.
   - **GLimpSW trick:** Split triangle setup into *Early* (40 B/tri: clipped NDC coords, bbox, area) during binning and *Late* (edge equations) inside the tile worker so bin queues stay tiny.
   - **Analytic V-Buffer derivatives (Chao Jia 2021):** Compute $\bm{T}_x, \bm{T}_y$ once per triangle/pixel from vertex $1/w_i$ and edge slopes $\partial\lambda_i/\partial x, \partial\lambda_i/\partial y$. Gives exact texture mip LOD and screen-space normal derivatives **without `2×2` quad helper-pixel waste**.

2. **8×4 Masked Hi-Z Inside the Tile Worker (Hasselgren et al. 2016):**
   - Maintain a tiny `8×8` grid of `8×4` masked-depth cells per `64×64` bin (`64 × 12 B = 768 bytes` in L1!). Cull occluded triangles/bboxes before inner pixel loops, and emit the tile's min/max Z directly to seed the screen-space Hi-Z pyramid for free.

3. **EEVEE's 20% That Delivers 80% of Studio / Product / Architectural Quality:**
   - **KEEP (The 20%):**
     1. **LTC Studio Softbox Area Lights** (Rect + Disk) — instant studio product-shot specular highlights.
     2. **Turquin/Filament Multi-Scattering GGX + Fdez-Agüera MS-IBL + L2 SH** — eliminates dark rough metals/plastics and passes the white-furnace `--strict` energy conservation invariant!
     3. **PCSS (16-tap Vogel Disk + IGN) + Bend Studio 1D Contact Shadows** — gives contact-hardening soft shadows AND razor-sharp millimeter crevice shadows without EEVEE Next's complex GPU Virtual Shadow Map page-table machinery.
     4. **Shadow Terminator Bias (Blender 4.5)** + **Reverse-Z** — prevents faceted CAD/revolved meshes from showing self-shadowing bands on curved silhouettes.
     5. **Half-Res SSILVB (`u32` 32-sector Visibility Bitmask)** — delivers GTAO + colored 1-bounce GI + bent-normal directional sky occlusion in one pass (2 slices × 6 steps = 12 taps/half-res px), bilaterally upsampled with 4 taps (exact EEVEE Next PR #118924 pattern).
     6. **Selective Half-Res Hi-Z SSR** (only pixels with `roughness < 0.35`, falling back cleanly to prefiltered IBL cubemap).
     7. **AgX / Khronos PBR Neutral Filmic Tonemapping** — huge perceived realism boost for ~1 ms.
   - **CUT / DEFER from CPU Core:**
     - **Virtual Shadow Maps & Shadow Map Raytracing** (EEVEE Next PR #111809 explicitly notes shadow map raytracing is prohibitively expensive and leaks with single-layer depth).
     - **3D Radiance Cascades / Holographic RC** (160–672 MB RAM at 1024², $O(N^3)$–$O(N^4)$ memory; way outside WASM memory & CPU ms budgets).
     - **Surfel-Baked Irradiance Volumes & Participating Media/Volumetrics**.

4. **Ultra-Tiny Static LUT & Zero-Dep Tricks (<2 MB Native / <1 MB WASM):**
   - **DFG LUT:** **0 KB** static (Narkowicz 2014 analytic fit) OR generate a `32×32` `f16` DFG+`E_ss` table in **<0.2 ms** at startup (**4 KB RAM**).
   - **LTC Matrix LUT:** Bilinearly resampled **`16×16×4` `f16`** table (**2 KB** compressed / **4 KB** raw) or `32×32×4` `u8`/`f16` (**4–8 KB**), paired with Hill & Heitz's algebraic `LTCClippedSphereFormFactor` (**0 KB** 2nd LUT).
   - **IBL Prefiltering (<5 ms on CPU):** Store environment in **octahedral or 6×64² cubemap** (`f16`/RGBE). Compute **L2 SH** in one pass over a `64×32` downsampled env (**~0.15 ms**). Build 5-mip GGX specular pyramid (`64², 32², 16², 8², 4²` per face = ~32k total texels) using **Colbert & Krivanek Filtered Importance Sampling** with 24 Hammersley samples/texel (`32k × 24 = 768k` mip-taps → **~1.8–3.5 ms** native multi-core, **~8 ms** WASM; cached across camera moves!).
   - **WASM `simd128` Caveat:** LLVM auto-vectorization with `+simd128` alone often gives only `1.0–1.1×`. Write explicit 4-wide SoA kernels (`f32x4` / `i32x4` via tiny zero-dep internal wrapper over `core::arch::{wasm32, aarch64, x86_64}`) for edge-stepping, depth-test, and SSILVB bitmasking to capture the full **3–3.8× SIMD speedup**.

5. **Optional Fast CPU SDF Mode (Special Superpower for Forma / Jolteon!):**
   - A **$64^3$ voxel grid (`262k` voxels = 512 KB `f16`)** rasterized + transformed with **Felzenszwalb & Huttenlocher's separable $O(N)$ EDT** builds a full world-space scene SDF in **~3–6 ms on CPU**!
   - When enabled (`gi="sdf"` or `shadows="sdf"`), Quilez/Wright single-ray SDF cone tracing gives **artifact-free world-space soft shadows & medium-range bent-normal sky occlusion** (immune to screen-space disocclusion!).

---

### Concrete Frame-Time & Memory Budget (`1024×1024` = 1.05M Pixels)

| Pipeline Stage | Resolution / Work | Working RAM | Native CPU (8-core SIMD) | WASM (`simd128`, 1-core) |
|---|---|---:|---:|---:|
| **1. IBL Prefilter (cached; on env change only)** | L2 SH + 5-mip 6×64² FIS (24 spp) | 0.5 MB | *(2.5 ms once)* / **0.0 ms** | *(9 ms once)* / **0.0 ms** |
| **2. Vertex Transform + Frustum Clip + 64×64 Binning** | 100k–300k tris, Early setup (40 B/tri) | ~4–12 MB | 1.5 – 3.5 ms | 6 – 14 ms |
| **3. Shadow Map Depth Pass (1–2 key lights)** | `1024²` Reverse-Z depth-only, Masked Hi-Z | 4 MB/light | 2.0 – 5.0 ms | 8 – 18 ms |
| **4. Main V-Buffer Rasterization** | `1024²` packed `u64` (32 KB L1 tile) | 8 MB | 3.0 – 8.0 ms | 15 – 32 ms |
| **5. Hi-Z Min/Max Pyramid Build** | `1024² → 1×1` (min+max `f32`) | 5.3 MB | 0.8 – 1.5 ms | 3 – 5 ms |
| **6. V-Buffer Resolve + Direct PBR + LTC + PCSS** | `1024²` analytic derivs, MS-GGX, 16-tap Vogel-IGN | 8 MB (HDR `f16` RGBA) | 7.0 – 18.0 ms | 28 – 60 ms |
| **7. Bend Studio 1D Contact Shadows (key light)** | `1024²` 1D light-line scan, 12 steps | 1 MB (`u8`) | 1.5 – 3.0 ms | 5 – 10 ms |
| **8. SSILVB (`u32` Bitmask AO + 1-Bounce GI + Bent N)** | **Half-res `512²`**, 2 slices × 6 steps + 4-tap bilateral up | 3 MB | 4.5 – 11.0 ms | 18 – 35 ms |
| **9. Selective Hi-Z SSR (`roughness < 0.35`)** | **Half-res `512²`**, 16 Hi-Z steps + color mip + IBL fallback | 2.5 MB | 2.5 – 7.0 ms | 10 – 22 ms |
| **10. Tonemap (AgX) + FXAA + PNG Encode** | `1024²` RGBA8 | 4 MB | 2.0 – 4.0 ms | 8 – 14 ms |
| **TOTAL (Full EEVEE-Lite Mode)** | **All features active** | **~38 MB peak** | **~25 – 61 ms** | **~101 – 210 ms** |
| **TOTAL (Studio Fast Preset: skip SSR, 1 light)** | **LTC + PCSS + Contact + SSILVB** | **~31 MB peak** | **~18 – 42 ms** | **~75 – 145 ms** |

**Binary Size Footprint:** ~150–260 KB native / ~100–170 KB WASM (zero external rendering crates).

---

## (c) Recommended "Fast / EEVEE-Lite" Pipeline Architecture (`<2 MB` Pure-Rust Core)

```text
[Scene Meshes + Materials + Studio Lights + Env]
       │
       ├──► (Cached on env change) CPU IBL Baker: L2 SH (9 RGB) + 6×64² 5-mip GGX FIS + 32² DFG/E_ss
       │
       ├──► Pass 1: Depth-Only Tight-Frustum Shadow Maps (1–2 key lights, 1024², Reverse-Z)
       │
       ├──► Pass 2: Two-Level Tiled V-Buffer Rasterizer (64×64 bins / 4×4 micro-tiles, 4-wide SIMD)
       │            • 28.4 fixed-point edge functions + 8×4 Masked Hi-Z per bin
       │            • Writes packed u64 = (rev_z_u32 << 32) | (inst_id<<22 | tri_id) in 32 KB L1 tile
       │
       ├──► Pass 3: Hi-Z Min/Max Pyramid (1024² → 1×1) + Optional 64³ Separable-EDT Scene SDF
       │
       ├──► Pass 4: Deferred Visibility Resolve & Direct Lighting (per-tile, material-coherent)
       │            • Analytic barycentrics + Chao Jia exact ddx/ddy (no 2×2 helper waste)
       │            • Shadow Terminator Bias + 16-tap Vogel-IGN PCSS + Bend 1D Contact Shadows
       │            • LTC Rect/Disk Area Lights (4 KB 16×16 f16 LUT + algebraic proxy-sphere clip)
       │            • Turquin/Filament Multi-Scattering GGX + Direct HDR Color & Normal Buffer out
       │
       ├──► Pass 5: Half-Res (512²) SSILVB Horizon Scan (Therrien & Levesque 2023 + EEVEE PR#118924)
       │            • u32 32-sector visibility bitmask, 2 slices × 6 steps
       │            • Outputs: AO (multi-bounce GTAO poly) + 1-Bounce Colored GI + Bent Normal
       │            • 4-tap bilateral upsample; modulates Fdez-Agüera MS-IBL & L2 SH sky irradiance
       │
       ├──► Pass 6: Selective Half-Res Hi-Z SSR (only pixels with roughness < 0.35)
       │            • Traces pre-blurred Direct+GI color mip pyramid, falls back to prefiltered IBL
       │
       └──► Pass 7: Composite + AgX Filmic Tonemap + Lightweight Edge AA + Invariant Audit
```

### Core vs. Optional GPU Crate vs. Cut Boundary

| Tier | Features Included | Rationale |
|---|---|---|
| **Core `<2 MB` Pure-Rust / `<1 MB` WASM (`jolteon-cpu`)** | Two-level tiled V-Buffer + 4-wide SIMD (`core::arch` x86/ARM/wasm128), Masked Hi-Z, Reverse-Z Shadow Maps + Vogel-IGN PCSS + Bend 1D Contact Shadows, LTC Area Lights (4 KB LUT), Turquin MS-GGX + Fdez-Agüera MS-IBL + L2 SH + FIS prefilter, Half-res SSILVB (`u32` bitmask AO+GI+bent normal), Selective Hi-Z SSR, Optional $64^3$ Felzenszwalb-EDT SDF soft shadows/AO, AgX tonemap. | Zero external deps, deterministic, runs identically in CLI/MCP/browser WASM in 20–150 ms with ~150–260 KB code + LUT footprint. |
| **Optional GPU Turbo Crate (`jolteon-gpu`, `wgpu`)** | Compute-shader V-Buffer (`atomicMax` u64), full-res SSILVB + SH upsample, 2D/Screen-space Radiance Cascades or HRC, higher-res 2048²/4096² VSMs, real-time interactive viewport mode (<4 ms/frame). | Keeps `wgpu`/driver bloat strictly out of the headless core while sharing the exact same scene IR and material/LTC/IBL math. |
| **Cut / Delegate to Cycles/Path-Tracer Mode** | 3D World-Space Radiance Cascades ($O(N^3)$–$O(N^4)$ RAM), Blender-style Virtual Shadow Map page tables + shadow-map raytracing, Surfel-baked Irradiance Probe Volumes, Volumetric Fog/Subsurface BSSRDFs. | High complexity/RAM with diminishing returns for CPU fast-mode; delegate to companion Cycles-class path-tracer mode. |
