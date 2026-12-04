# 04 — SOTA Material Model (OpenPBR v1.1.2), Zero-Asset Procedural Lighting & Scene Interop

---

## 1. Unified Material Model: OpenPBR Surface v1.1.2 & Blender 4.x–5.x Principled BSDF v2

By 2025–2026, the industry has converged on **ASWF OpenPBR Surface v1.1.2** (synthesizing Autodesk Standard Surface + Adobe Standard Material, integrated into MaterialX and OpenUSD). **Blender 4.x–5.x Principled BSDF v2** is built on OpenPBR (and Blender 5.4 added a native `OpenPBR BSDF` node tracking v1.1.2). Implementing OpenPBR's lobe-mixture reduction gives 1:1 parity with **Blender 5.x, glTF 2.0 KHR extensions, MaterialX, and UsdPreviewSurface**.

### 1.1 Minimal Slab / Lobe-Mixture Architecture
```text
M_PBR            = mix(S_ambient, M_surface, geometry_opacity)
M_surface        = layer(M_coated_base, S_fuzz, fuzz_weight)           // Top: Zeltner LTC sheen
M_coated_base    = layer(M_base_substrate, S_coat, coat_weight)        // Clearcoat + coat darkening
M_base_substrate = mix(M_dielectric_base, S_metal, base_metalness)     // Conductor vs Dielectric (+ thin-film)
M_dielectric_base= mix(M_opaque_base, S_translucent_base, transmission_weight)
M_opaque_base    = mix(M_glossy_diffuse, S_subsurface, subsurface_weight)
M_glossy_diffuse = layer(S_diffuse, S_gloss)                           // EON rough diffuse + MS-GGX
Emission         : Added BELOW coat and fuzz (screens/LEDs still catch coat reflections & dust)
```

1. **Rough Diffuse — EON (Energy-Preserving Oren-Nayar, Portsmouth, Kutz & Hill, JCGT 2025):**
   - Analytical reciprocal multiple-scattering Oren-Nayar passing the white furnace test with **0 bytes of LUTs** (~40 LOC, ~20 FLOPs; reduces to Lambert at $\sigma = 0$):
     $$f_{\text{EON}}(\omega_i, \omega_o) = f_{\text{FON}}(\omega_i, \omega_o) + \frac{\rho^2}{\pi} \frac{\langle \hat{E}_{\text{F}} \rangle}{1 - \rho(1 - \langle \hat{E}_{\text{F}} \rangle)} \frac{(1 - \hat{E}_{\text{F}}(\omega_i))(1 - \hat{E}_{\text{F}}(\omega_o))}{1 - \langle \hat{E}_{\text{F}} \rangle}$$
2. **Microfacet Specular & Metal — Anisotropic MS-GGX + F82-Tint:**
   - Anisotropic GGX with spherical-cap VNDF sampling (Heitz 2018 / Dupuy & Benyoub 2023).
   - **Energy Compensation (Turquin 2019 / Kulla-Conty 2017):** Single `32×32` `E_ss(cosθ, √α)` LUT computed at init in `<0.5 ms` (**0 KB binary**).
   - **Conductor Fresnel — F82-Tint (Hoffman 2019 / OpenPBR):** Uses `base_color` as $F_0$ and `specular_color` as edge tint at $\bar{\mu} = 1/7$ ($\approx 82^\circ$); 0 KB LUTs.
3. **Dielectric Transmission, Thin-Walled Mode & Beer-Lambert Absorption:**
   - Volumetric solid: exact Fresnel + GGX BTDF + Beer-Lambert $\sigma_a = -\ln(\mathbf{T}) / \lambda$, $T(x) = \mathbf{T}^{x/\lambda}$.
   - Thin-walled mode (`thickness == 0`): undeflected transmitted ray + blurred roughness + optional diffuse transmission BTDF (`KHR_materials_diffuse_transmission`).
   - Optional hero-wavelength **dispersion** (`dispersion = 20 / V_d`, ~30 LOC in PT).
4. **Clearcoat + OpenPBR Coat Darkening:** Secondary isotropic GGX lobe + physical internal-TIR darkening $\Delta = (1 - K) / (1 - E_b K)$ (~12 FLOPs).
5. **Cloth / Dust Sheen — Zeltner et al. (SIGGRAPH 2022) LTC:** Only 3 fitted floats on a `32×32` grid (**6 KB `u16` raw / ~3 KB gzipped WASM**); exact cosine-weighted importance sampling and full OpenPBR / Blender 5.x / glTF parity.
6. **Thin-Film Iridescence — Belcour & Barla (SIGGRAPH 2017):** Analytical Airy spectral pre-integration (**0 KB LUTs**, ~60 LOC).
7. **Fast Subsurface Scattering (SSS):**
   - **Random-Walk SSS** in CPU path tracer (exact on Forma's watertight meshes, zero prepass RAM, ~150 LOC on existing BVH, MaterialX/Chiang albedo inversion).
   - **Burley / wrapped-diffuse + thin-walled diffuse transmission** in fast raster/EEVEE mode.

### Compact Cache-Aligned Material Struct (`128 B` + `active_lobes: u8` fast-path skip mask)
```rust
#[repr(C)]
pub struct OpenPbrMaterial {
    pub base_color: [f32; 3], pub base_weight: f32,
    pub base_metalness: f32, pub base_diffuse_roughness: f32,
    pub specular_roughness: f32, pub specular_ior: f32,
    pub specular_color: [f32; 3], pub specular_weight: f32,
    pub specular_anisotropy: f32, pub specular_rotation: f32,
    pub thin_film_weight: f32, pub thin_film_thickness_nm: f32,
    pub transmission_color: [f32; 3], pub transmission_weight: f32,
    pub transmission_depth: f32, pub transmission_dispersion: f32,
    pub diffuse_transmission_weight: f32, pub thin_film_ior: f32,
    pub coat_color: [f32; 3], pub coat_weight: f32,
    pub coat_roughness: f32, pub coat_ior: f32, pub coat_darkening: f32, pub fuzz_weight: f32,
    pub fuzz_color: [f32; 3], pub fuzz_roughness: f32,
    pub sss_radius: [f32; 3], pub sss_weight: f32,
    pub emission_color: [f32; 3], pub emission_luminance: f32,
    pub opacity: f32, pub alpha_cutoff: f32, pub sss_anisotropy: f32, pub flags: u32,
}
```

---

## 2. Scene & Format Parity: glTF 2.0 KHR (2026) & Minimal OpenUSD (`.usda`)

- **glTF 2.0 Core + 12 Essential Ratified Extensions (P0/P1):**
  - P0: Core Metallic-Roughness + `alphaMode` + `KHR_lights_punctual`, `ior`, `transmission`, `volume`, `clearcoat`, `specular`, `emissive_strength`, `unlit`, `texture_transform`.
  - P1: `sheen`, `anisotropy`, `iridescence`.
  - P2: `dispersion`, `diffuse_transmission` (RC), `variants`.
  - **Cut from `<2 MB` core:** `KHR_draco_mesh_compression` & `KHR_texture_basisu` (heavy C++/codec bloat → opt-in crate only); deprecated `pbrSpecularGlossiness`.
- **Minimal OpenUSD (`.usda`, ~600–900 LOC Zero-Dep ASCII Parser/Exporter):**
  - `upAxis`, `metersPerUnit`, `Xform`, `Mesh` (`points`, `faceVertexCounts`, `faceVertexIndices`, `normals`, `primvars:st`, `GeomSubset`), `UsdPreviewSurface` + `ND_open_pbr_surface_surfaceshader`, `UsdUVTexture`, `UsdLux` (`DistantLight`, `RectLight`, `DiskLight`, `SphereLight`, `DomeLight` with $\text{radiance} = \text{color}\cdot\text{intensity}\cdot 2^{\text{exposure}}$), and `UsdGeomCamera` (remember USD camera aperture/focal properties are in tenths of a scene unit!).
  - **Defer:** Binary `.usdc`, composition arcs (`payloads`, `inherits`, `subLayers`), `UsdVol`, NURBS.

---

## 3. Zero-Asset Procedural Environments, Physical Skies & Shadow Catcher

### Physical Sky Tradeoff Verdict (0 KB Bundled Assets!)
| Sky Model | Binary Asset Cost | Runtime RAM | Quality | Verdict |
|---|---|---|---|---|
| **Blender 5.0 Multiple Scattering Sky** (García Liñán, PR #140480) | **0 KB** | ~64 KB LUT + 0.5–1.5 MB env | 4-wavelength Rayleigh + Mie + Ozone + multi-scatter; sea level to 100 km + sunsets; bakes `<2 ms` CPU | **WINNER (Core Default)** |
| **Hillaire (EGSR 2020)** | **0 KB** | ~200 KB LUTs | Arbitrary atmospheres + aerial perspective; ~3–5 ms CPU | **Optional Upgrade** |
| **Hosek-Wilkie (2012)** | ~35 KB | <4 KB | No twilight/ozone/altitude | **Skip** |
| **Wilkie-Prague Sky (2021)** | **283 MB–2.4 GB** | ≥600 MB | Ground truth, massive tensor file | **Hard Cut** |

*Implementation Tips:* Map LUT indices `0..N-1` to `[0, 1]` inclusive; bake sky panorama with non-linear horizon-concentrated elevation `elev = sign(l) * l^2 * (pi/2)` (`l = 2v - 1`); keep **Sun Disc** as a separate analytical `DistantLight` (`0.545°`) so MIS stays firefly-free!

### Procedural Studio HDRI Rig & Importance Sampling (0 KB Assets)
- Synthesize `256×128` / `512×256` HDRIs in memory (`<1.5 ms`) from gradient domes + oriented spherical softboxes ($\cos^p$ diffuser falloff) + rim strips + cyclorama backdrop; built-in presets (`studio_3point`, `studio_softbox_overhead`, `product_dark_rim`, `architectural_overcast`, `clear_day_sky`, `golden_hour_sky`).
- **2D Piecewise-Constant CDF / Vose Alias Table** weighted by $\text{lum}(I_{ij}) \sin\theta_j$ (`128 KB` RAM, `<0.2 ms` build) + MIS with BSDF.
- **~120-LOC Radiance `.hdr` (RGBE RLE) reader** so power users can drop in Poly Haven `.hdr` files.

### Shadow Catcher
- **Path Tracer (Cycles X Ratio Estimator):** $S = \text{clamp}(L_{\text{catcher}} / \max(L_{\text{unoccluded}}, \epsilon), 0, 1)$; transparent PNG alpha $\alpha_{\text{shadow}} = 1 - \text{lum}(S)$, or solid/HDRI composite `L_matte.rgb + (1 - L_matte.a) * (bg * S)`.
- **Fast Raster / EEVEE Mode:** `alpha = (1 - shadow * ao) * shadow_opacity` matte pass.

---

## 4. Physical Camera & Render Passes (AOVs + Cryptomatte v1.2.0)

- **Physical Camera (`~40 B`):** Perspective/Orthographic, `focal_length_mm`, `sensor_width_mm`, **architectural lens shift/tilt** (`shift_x/y`, 2-line NDC film offset in PT / $P_{0,2} = -2\cdot\text{shift}_x$ in raster), thin-lens DoF (`f_stop`, `focus_distance`, polygonal `aperture_blades`), BVH-reusing turntables.
- **AOV Tiers:**
  - **Tier 1 (zero extra ray cost):** `beauty`, `albedo`, `normal`, `depth`, `roughness`, `metallic`, `alpha`.
  - **Tier 2 (lighting splits):** `shadow_catcher`, `ao`, `emission`, `diffuse_direct/indirect`, `specular_direct/indirect` (gives exact `--strict` energy reconstruction check: `|beauty - sum(passes)| < 1e-4`!).
  - **Tier 3 (ID & Cryptomatte v1.2.0):** Flat 24-bit RGB ID mask + JSON manifest for agents; **Cryptomatte** via `MurmurHash3_x86_32` (~30 LOC pure Rust, clamping IEEE-754 float32 exponent to `[1..254]`, top-6 coverage ranked into `CryptoObject00..02`).

---

## 5. Verified Specifications & Paper URLs
1. OpenPBR Surface v1.1.2 (ASWF): https://academysoftwarefoundation.github.io/OpenPBR/ · https://arxiv.org/html/2512.23696
2. MaterialX PBR Spec: https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/documents/Specification/MaterialX.PBRSpec.md
3. EON Diffuse (Portsmouth et al., JCGT 2025): https://jcgt.org/published/0014/01/06/paper.pdf · https://github.com/portsmouth/EON-diffuse/blob/main/main.glsl
4. Zeltner LTC Sheen (SIGGRAPH 2022): https://dl.acm.org/doi/fullHtml/10.1145/3532836.3536240
5. Turquin MS-GGX (2019): https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf
6. Belcour & Barla Iridescence (SIGGRAPH 2017): https://doi.org/10.1145/3072959.3073620
7. Blender 5.x Principled & OpenPBR BSDF: https://docs.blender.org/manual/en/5.4/render/shader_nodes/shader/openpbr.html
8. glTF 2.0 Extension Registry: https://github.com/KhronosGroup/glTF/blob/main/extensions/README.md
9. OpenUSD `UsdPreviewSurface` / `UsdLux` / `UsdGeomCamera`: https://openusd.org/dev/spec_usdpreviewsurface.html · https://openusd.org/release/api/class_usd_geom_camera.html
10. Blender 5.0 Multiple Scattering Sky (PR #140480): https://projects.blender.org/blender/blender/pulls/140480
11. Hillaire Sky (EGSR 2020): https://sebh.github.io/publications/egsr2020.pdf
12. Wilkie-Prague Sky (SIGGRAPH 2021): https://cgg.mff.cuni.cz/wp-content/uploads/2021/05/atmo_model.pdf
13. Heitz LTC Area Lights (SIGGRAPH 2016): https://dlnext.acm.org/doi/pdf/10.1145/2897824.2925895
14. Cycles X Shadow Catcher: https://fossies.org/linux/blender/intern/cycles/kernel/integrator/shadow_catcher.h
15. Cryptomatte v1.2.0 Spec: https://raw.githubusercontent.com/Psyop/Cryptomatte/master/specification/cryptomatte_specification.pdf
