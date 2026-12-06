# Texture transfer

`asset bake LOW LOW_MESH HIGH HIGH_MESH CHANNEL RESOLUTION PADDING DISTANCE MODE [--samples N] OUT.png` projects the detailed surface onto a low mesh's UV channel. Cage distance is in metres, padding is in pixels, and `--samples` selects a 1×1 through 4×4 grid per texel. Rays choose the nearest co-oriented detail surface inside the cage. The report counts hit and missed samples.

`color` and `emissive` filter in linear light, apply material factors and encode sRGB. `metallic_roughness` stores linear data (roughness in green, metalness in blue). `normal` transfers shading into the low mesh's tangent frame, including a bound detail normal map. `ao` gives ambient visibility; `bent_normal` encodes the model-space mean unoccluded direction. `height` stores signed displacement centred on 0.5 over the cage. `position` normalizes model-space coordinates to the detail bounds. `thickness` measures inward to the next surface, saturating at cage distance. `curvature` uses the change in corner normal along triangle edges and is centred on 0.5. `id` gives a deterministic RGB mask per material index.

`asset texture OPERATION SPEC.json [OUT.png]` accepts these specs:

| Operation | JSON parameters |
| --- | --- |
| `pack` | `channels` in output RGBA order, with three or four entries. Each entry is a byte constant or an object such as `{"path":"roughness.png","channel":0}`. Source dimensions must match. |
| `resize` | `source`, `width`, `height`, and `space` of `color`, `linear` or `normal`. Colour filtering uses linear premultiplied RGB. Normal filtering renormalizes the result. |
| `dilate` | `source`, `pixels`, optional `uv_mask` containing `asset`, `mesh`, `channel`. Without a mesh mask, nonzero alpha identifies original texels. |
| `normal_from_height` | `source`, `channel`, `strength`. Uses centred differences with wrapping image boundaries. |
| `tile_check` | `source` only. Returns per-channel mean and maximum differences across each pair of opposite edges. |

`asset atlas SOURCE MESH SPEC.json OUTPUT` creates one material for the named mesh. The spec supplies `channel`, `resolution`, `padding` and an optional new material `name`. Source colour, emission, roughness, metallic, normal and occlusion use their individual material UV bindings. Normal maps are reoriented into the repacked tangent frame. Source slots must share alpha and culling modes. An editable filename embeds the maps. A new package directory places the editable source beside its PNG files. The directory is published after all files are ready.
