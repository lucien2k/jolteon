# 06 — The 3-Layer Blender Workflow Architecture (`.blend` Support & Drop-In Parity)

*How Jolteon works seamlessly for artists, studios, CI pipelines, and AI agents that already have a Blender workflow — including headlessly rendering `.blend` files.*

---

## 1. The Honest Engineering Reality of `.blend` Files

A `.blend` file is **not** a scene interchange format like `.glb` or `.usd` — it is a **compressed dump of Blender’s internal C/C++ memory structs** paired with an embedded self-describing **`DNA1` (SDNA)** schema catalog:

- **Container compression:** Uncompressed, `gzip` (Blender < 3.0), or multi-frame **`zstd`** (Blender 3.0+, detected from leading magic bytes `0x28 0xB5 0x2F 0xFD`).
- **Header & Block Layouts (Critical Blender 5.0 Change!):**
  - **Blender 2.x – 4.x:** Classic **12-byte** header (`BLENDER` + pointer width `_`/`-` + endianness `v`/`V` + 3-digit version) and classic `BHead` blocks (`ID.name` = 66 B).
  - **Blender 5.0+:** Extended **17-byte** large header (`format_version >= 1`) and **32-byte `LargeBHead8`** blocks (`code: 4 B`, `SDNAnr: 4 B`, `old: 8 B`, `len: 8 B`, `nr: 8 B`; `ID.name` expanded to 258 B).
- **Pointer resolution:** Every struct references other blocks via the raw memory address (`old`) they held when Blender saved; following a pointer means looking up the block whose `old` field matches.

### What IS vs. IS NOT Stored in a `.blend` File

| Stored Directly in `.blend` (Readable in Pure Rust, Zero Blender!) | NOT Stored Evaluated in `.blend` (Silent Trap for Naive Readers!) |
|---|---|
| Base `Mesh` data (`position`, `.corner_vert`, `.face_offsets`, `UVMap`, `material_index`, smooth/sharp flags) | Unapplied **Modifiers** (Subdivision Surface, Mirror, Array, Bevel, Boolean, Solidify, Cloth, Shrinkwrap) |
| `Object` world/local transforms, parent hierarchy, visibility flags | **Geometry Nodes** procedural meshes & instancing |
| `Camera` (`lens` mm, `sensor_width`, `shift_x/y`, `dof` focus/f-stop, ortho scale) | **Armatures**, skinning deformations & **Shape Keys** |
| `Light` (`POINT`, `SUN`, `SPOT`, `AREA`, power/energy, color, size, spot angle, sun angle) | **Animation F-Curves**, Drivers, Constraints & Physics at frame `f` |
| `World` settings (background color, Nishita/MS sky params, packed HDRI) | **External linked libraries** (`//lib/assets.blend` unless resolved on disk) |
| `Material` + `ShaderNodeTree` (Principled BSDF / OpenPBR / Image Texture / Emission / Mix sockets) | Exotic / custom OSL or deeply procedural node groups outside SVM subset |
| Packed `Image` buffers & `Scene` render settings (resolution, `AgX`/view transform, exposure) | Compositor post-processing graphs |

**Core design lesson:** A pure-Rust `.blend` reader alone *cannot* evaluate Geometry Nodes or Subsurf modifiers without reimplementing all of Blender. Trying to pretend otherwise silently renders broken geometry. Instead, **combine 3 clean layers** that handle 100% of Blender workflows honestly and fast.

---

## 2. Layer 1 — Native Pure-Rust `.blend` SDNA Reader (`jolteon render scene.blend` — Zero Blender Needed)

Built directly into Tier 1 core (~500 LOC pure Rust + tiny pure-Rust zstd/gzip decoder):

1. **Version-Agnostic SDNA Decoding:**
   - Supports both **12-byte (2.x–4.x)** and **17-byte `LargeBHead8` (5.0+)** headers.
   - Reads the `DNA1` (`NAME` / `TYPE` / `TLEN` / `STRC`) catalog dynamically at load time so struct field offsets never break across Blender 3.6, 4.2, 4.5, 5.0, 5.2, or 5.4.
2. **Direct Scene Extraction:**
   - Resolves active `Scene` → `Camera`, `World`, `Collection`/`Object` list (`OB` → `ME` / `LA` / `CA`), `Mesh` CustomData/Attribute layers (`position`, `.corner_vert`, `.face_offsets`, `UVMap`, `material_index`), packed `Image` (`PackedFile` bytes), and `Material` `bNodeTree` graphs.
   - Compiles supported shader nodes straight into `jolteon-ir`'s `OpenPbrMaterial` + `uint4` SVM bytecode.
3. **Mandatory `--strict` Honesty Preflight:**
   - Before rendering a single pixel, inspect every object's `modifiers` list, `GeometryNodes` references, `Armature` parent/modifier, active `Action`/drivers, external `Library` blocks, and any unrecognized shader node types.
   - **If Static-Clean:** Renders directly in **20–150 ms** with **zero Blender installed** (works in Docker, CI, Cloudflare Workers, WASM!).
   - **If Evaluation Required:** Under `--strict` (default), fails fast or emits an explicit structured diagnostic:
     ```text
     ERR [blend-preflight] 2 objects require Blender depsgraph evaluation:
       - hero_chassis: modifiers=[SUBSURF(levels=2), BEVEL]
       - scatter_grass: modifiers=[NODES("GrassScatter")]
     hint: re-run with `--eval-blender` (auto-cached) or bake via `jolteon bake scene.blend`
     ```
   - Under `--no-strict` (or `--raw-blend`), allows explicit opt-in to render base meshes anyway. **Never silently produce wrong geometry.**

---

## 3. Layer 2 — Content-Hashed Evaluated-Depsgraph Bridge (`--eval-blender`)

For `.blend` files with **Modifiers, Geometry Nodes, Rigs, Drivers, Linked Libraries, or Multi-Frame Animations**:

- The user or AI agent runs the exact same CLI / MCP command:
  ```bash
  jolteon render shot.blend --eval-blender --frame 1..120 --mode fast --out frames/
  ```
- **How the cache works:**
  1. Hash `(blake3(shot.blend), mtimes of linked libs, frame_range)` → look up `.jolteon_cache/<hash>.jscene`.
  2. **Cache miss (first run only):** Invoke `blender --background --factory-startup shot.blend --python-expr <60-line exporter>` **once** to walk `depsgraph.object_instances` (resolving all modifiers, GeoNodes, armatures, shape keys, constraints, and linked libs) and stream evaluated meshes, transforms, instanced transforms, lights, cameras, world, packed images, and shader node graphs directly into a compact binary `.jscene` snapshot.
  3. **Cache hit (every subsequent run):** Zero Blender process invoked — loads `.jscene` in **<5 ms**.
- **Why this is STILL 10×–50× faster than rendering in Blender:**
  - Blender **never** creates an EGL/Vulkan/OpenGL context (works on headless Linux/Windows/containers without Mesa crashes).
  - Blender **never** compiles EEVEE shaders (skipping the 6–40 s compile stall) and **never** loads Cycles/OIDN or renders a pixel — it only evaluates geometry once (~0.7–1.5 s cold).
  - Every subsequent **relighting pass, camera orbit, material tweak, AOV export, contact sheet, or MCP `eval`/`tx` iteration** runs in **20–100 ms** purely in Rust!

---

## 4. Layer 3 — Drop-In Blender Add-on (`bpy.types.RenderEngine`) & One-Click `jolteon bake`

For artists already working interactively inside Blender who want faster F12 renders or want to hand scenes off to headless CI / render farms / AI agents:

### A. Tiny ~150-Line `bpy.types.RenderEngine` Add-on
- Registers `bl_idname = "JOLTEON_RENDER"` with **`bl_use_shading_nodes_custom = False`** so **existing Cycles / EEVEE Principled BSDF & OpenPBR node trees work unmodified** without rebuilding materials.
- In `render(self, depsgraph)`:
  1. Syncs the live evaluated `depsgraph` (meshes, instances, transforms, materials, lights, world, camera, view transform) directly to the native `jolteon` binary/dylib via C FFI or binary stdin/stdout pipe.
  2. Streams linear RGBA tiles + AOVs (`Depth`, `Normal`, `Albedo`, `CryptoObject`) straight back into Blender’s `RenderResult` (so Blender’s Compositor, Color Management, and Image Editor work seamlessly).
- **Why direct `bpy.types.RenderEngine` beats `bpy.types.HydraRenderEngine` for v1:**
  - Verified against Blender PR `#104712` & `#111765`: `HydraRenderEngine` requires compiling C++ OpenUSD `HdRenderDelegate` plugins per OS/Blender ABI, splits multi-material meshes into submeshes, and still has rough edges on world environments, UV/texture mappings, and custom passes.
  - A ~150-line Python `RenderEngine` calling our static binary/FFI has **zero C++ USD ABI coupling**, works identically on macOS/Linux/Windows, and takes 10× less maintenance. *(A Hydra delegate can always be added later as an optional plugin.)*

### B. One-Click "Bake for Headless" (`jolteon bake`)
- Available both as a Blender UI button (*"Export Headless `.jscene` / `.glb` Bundle"*) and CLI command (`jolteon bake scene.blend -o scene.jscene`).
- Snapshots the evaluated depsgraph + packed textures + lights + cameras + compiled `uint4` SVM shaders + view settings into **one portable, self-contained file** that renders byte-identically on **Docker, GPU-less CI, Linux/Windows servers, or browser WASM** with **zero Blender installed**.

---

## 5. 1:1 Blender Fidelity Mapping (So Renders Match Artist Expectations)

### A. Coordinate System, Units & Camera
- **Coordinate System:** Native **Z-up meters** (exact match to Blender and Forma — zero Y↔Z axis-flip bugs!).
- **Camera:** Read `lens` (mm), `sensor_width` (mm), `sensor_fit` (`AUTO`/`HORIZONTAL`/`VERTICAL`), `shift_x`/`shift_y` (exact 2-point architectural verticals), `dof.focus_distance` / `aperture_fstop` / `aperture_blades`, and `ortho_scale`.

### B. Color Management (`scene.view_settings`)
- Map Blender `view_transform` 1:1:
  - `AgX` (+ `look`: `None`, `AgX - Punchy`, `AgX - High Contrast`) → our zero-LUT **EaryChow Blender-Exact Analytical AgX** (`03_denoising_color_postfx.md`).
  - `Khronos PBR Neutral` → our exact analytical **Khronos PBR Neutral** function.
  - `Standard` → direct linear-to-sRGB OETF.
- Apply `scene.view_settings.exposure` ($2^{\text{exposure}}$) and `gamma` identically.

### C. Physical Light Units & World
- Match Cycles exact photometric normalization:
  - **Point / Spot (`W`):** Radiance $= \frac{\text{color} \cdot \text{energy}}{4\pi}$ (or divided by sphere/disk surface area for finite `shadow_soft_size` radius).
  - **Area (`W`):** Radiance $= \frac{\text{color} \cdot \text{energy}}{\text{area}}$ (supports `RECTANGLE`, `SQUARE`, `DISK`, `ELLIPSE` + `spread` beam angle!).
  - **Sun (`W/m²`):** Direct irradiance $= \text{color} \cdot \text{energy}$ with angular diameter `angle` (default `0.526°`).
  - **Shadow Catcher:** Respect `object.is_shadow_catcher` directly in both PT (Cycles X ratio estimator) and Fast raster modes.
  - **World:** Support `Background` color/strength, `Environment Texture` (`.hdr`/`.exr`/packed), and `Sky Texture` (mapped directly to our **Blender 5.0 Multiple Scattering Sky**, `04_materials_lighting_interop.md`).

### D. Top-20 Blender Shader Nodes via `uint4` SVM Bytecode (~90% Real-World `.blend` Parity)
Instead of compiling per-material shaders (which causes EEVEE's 6–40 s stalls), translate Blender's `bNodeTree` at load time into a compact **`[u32; 4]` Cycles-style SVM bytecode stream** executed by both Tier 1 CPU and Tier 2 WGSL GPU:

| Tier | Supported Blender Shader Nodes |
|---|---|
| **Surface Closures** | `Principled BSDF` (v2 → OpenPBR), `OpenPBR BSDF`, `Emission`, `Glass BSDF`, `Transparent BSDF`, `Diffuse BSDF`, `Glossy BSDF`, `Mix Shader`, `Add Shader`, `Holdout` |
| **Textures & Coords** | `Image Texture` (sRGB/Non-Color, Repeat/Extend/Clip), `Texture Coordinate` (UV/Generated/Object/Normal), `UV Map`, `Mapping` (Point/Texture/Vector), `Noise Texture` (fBm), `Checker Texture`, `Ambient Occlusion` |
| **Color / Math / Normal** | `Mix` (Color/Float/Vector + blend modes), `ColorRamp` (Linear/Constant/Ease), `Math`, `Vector Math`, `Map Range`, `Hue/Saturation/Value`, `Invert Color`, `Separate/Combine XYZ & Color`, `Fresnel`, `Layer Weight`, `Normal Map`, `Bump`, `Displacement` (bump-fallback in fast mode) |

Unsupported nodes emit a clean `--strict` warning naming the exact material + node type (or fall back gracefully under `--no-strict`), keeping artist expectations transparent.

---

## 6. Reference Links
- Pure-Rust `.blend` 4.x/5.x SDNA & `LargeBHead8` inspector (`euv-core`): https://docs.rs/euv-core/latest/src/euv_core/game/engine3d/blend/struct.rs.html
- Blender 2.x–5.2 `.blend` binary format specification (`blendfile`): https://mansi1.github.io/blendfile/
- Blender `RenderEngine` Python API: https://docs.blender.org/api/current/bpy.types.RenderEngine.html
- Blender `HydraRenderEngine` API & PRs `#104712` / `#111765`: https://docs.blender.org/api/current/bpy.types.HydraRenderEngine.html · https://projects.blender.org/blender/blender/pulls/104712 · https://projects.blender.org/blender/blender/pulls/111765
