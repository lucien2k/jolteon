mod binary_fbx;
mod fbx_motion;
mod obj_materials;
use crate::model::*;
use glam::{Vec2, Vec3};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn material(name: String) -> Material {
    Material {
        name,
        color: [1.; 4],
        metallic: 0.,
        roughness: 1.,
        emissive: [0.; 3],
        masked: false,
        two_sided: false,
        textures: BTreeMap::new(),
    }
}
fn asset(name: &str) -> Asset {
    Asset {
        version: 2,
        name: name.into(),
        pivot: Vec3::ZERO,
        materials: Vec::new(),
        meshes: Vec::new(),
        images: Default::default(),
        bones: Vec::new(),
        clips: Default::default(),
        morph_tracks: Default::default(),
        clip_extras: Default::default(),
        looping: Default::default(),
        sockets: Default::default(),
    }
}
pub fn import(
    bytes: &[u8],
    dir: &ResourceDir,
    name: &str,
    extension: &str,
    warnings: &mut Vec<Value>,
) -> Result<Asset> {
    match extension.to_ascii_lowercase().as_str() {
        "fbx" => binary_fbx::import(bytes, dir, name, warnings),
        "obj" | "stl" => {
            let mut scene = jolteon_ir::Scene::default();
            if extension.eq_ignore_ascii_case("obj") {
                jolteon_cpu::loaders::load_obj(&mut scene, bytes, name)?;
            } else {
                jolteon_cpu::loaders::load_stl(&mut scene, bytes, name)?;
            }
            let mut out = asset(name);
            let mut slots = BTreeMap::new();
            for &index in scene.meshes.iter().flat_map(|m| &m.tri_materials) {
                if slots.contains_key(&index) {
                    continue;
                }
                slots.insert(index, out.materials.len());
                let name = if index == 0 {
                    "Default"
                } else {
                    &scene.materials[index as usize].name
                };
                out.materials.push(material(name.into()));
            }
            if extension.eq_ignore_ascii_case("obj") {
                obj_materials::read(&mut out, bytes, dir, warnings)?;
            }
            for src in scene.meshes {
                let mut m = Mesh {
                    name: src.name.clone(),
                    ..Default::default()
                };
                let mut indices = BTreeMap::new();
                for (i, t) in src.indices.iter().enumerate() {
                    let mut f = Face {
                        material: slots[&src.tri_materials[i]],
                        ..Default::default()
                    };
                    let mut uv = Vec::new();
                    for &ix in t {
                        let raw = ix as usize;
                        let p = src.positions[raw];
                        // The renderer uses Z up. The editable model and glTF use Y up.
                        let point = Vec3::new(p.x, p.z, -p.y);
                        let v = *indices
                            .entry(point.to_array().map(f32::to_bits))
                            .or_insert_with(|| {
                                m.positions.push(point);
                                m.positions.len() - 1
                            });
                        f.vertices.push(v);
                        if let Some(n) = src.normals.get(raw) {
                            f.normals
                                .push(Vec3::new(n.x, n.z, -n.y).normalize_or_zero());
                        }
                        if let Some(u) = src.uvs.get(raw) {
                            uv.push(Vec2::new(u.x, u.y));
                        }
                    }
                    if f.normal(&m.positions) == Vec3::ZERO {
                        warnings.push(json!({"code":"degenerate_faces_removed","face":i}));
                        continue;
                    }
                    if !uv.is_empty() {
                        f.uv.push(uv);
                    }
                    if f.normals.iter().any(|n| !n.is_normalized()) {
                        f.normals.clear();
                    }
                    m.faces.insert(format!("f{i}"), f);
                }
                out.meshes.push(m);
            }
            out.validate()?;
            Ok(out)
        }
        _ => crate::import::import(bytes, dir, name, warnings),
    }
}

/// Convert the renderer's evaluated static scene for material audits, including packed image pixels.
pub fn preview(
    input: &jolteon_io::Dir,
    path: &std::path::Path,
    warnings: &mut Vec<Value>,
) -> Result<Vec<u8>> {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("invalid preview filename")?;
    let mut scene = jolteon_ir::Scene::default();
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("blend"))
    {
        use std::io::Read;
        let bytes = input.read(path).map_err(|e| e.to_string())?;
        let contents = if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            let mut data = Vec::new();
            let limit = 1024 * 1024 * 1024;
            zstd::stream::read::Decoder::new(bytes.as_slice())
                .map_err(|e| e.to_string())?
                .take(limit + 1)
                .read_to_end(&mut data)
                .map_err(|e| e.to_string())?;
            if data.len() as u64 > limit {
                return Err("decompressed Blender file exceeds 1 GiB".into());
            }
            data
        } else {
            bytes
        };
        let dir = ResourceDir::for_asset(input, path).map_err(|e| e.to_string())?;
        jolteon_cpu::blend::load_blend_with_images(&mut scene, &contents, name, |name| {
            dir.read(name).map_err(|e| e.to_string())
        })?;
    } else {
        jolteon_cpu::loaders::load_in_dir(&mut scene, input, path, name)?;
    }
    warnings.extend(
        scene
            .warnings
            .iter()
            .chain(&scene.preflight_errors)
            .map(|s| json!({"code":"scene_conversion","message":s})),
    );
    preview_glb(&scene)
}

fn preview_glb(scene: &jolteon_ir::Scene) -> Result<Vec<u8>> {
    use crate::glb::{encode, Buffer};
    let mut buf = Buffer::default();
    let mut materials = Vec::new();
    let mut images = Vec::new();
    for t in &scene.textures {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, t.width, t.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            encoder
                .write_header()
                .map_err(|e| e.to_string())?
                .write_image_data(&t.rgba8)
                .map_err(|e| e.to_string())?;
        }
        images.push(json!({"name":t.name,"bufferView":buf.view(&bytes),"mimeType":"image/png"}));
    }
    for m in &scene.materials {
        let p = &m.pbr;
        let t = &m.textures;
        let mut material = json!({"name":m.name,"doubleSided":true,"pbrMetallicRoughness":{
            "baseColorFactor":[p.base_color[0],p.base_color[1],p.base_color[2],p.opacity],
            "roughnessFactor":p.specular_roughness,"metallicFactor":p.base_metalness}});
        let em = p.emission_color.map(|v| v * p.emission_luminance);
        if em != [0.; 3] {
            let strength = em.iter().copied().fold(1., f32::max);
            material["emissiveFactor"] = json!(em.map(|v| v / strength));
            if strength > 1. {
                material["extensions"]["KHR_materials_emissive_strength"] =
                    json!({"emissiveStrength":strength});
            }
        }
        if p.opacity < 1. {
            material["alphaMode"] = json!("BLEND");
        }
        for (i, texture) in [
            t.base_color,
            t.metallic_roughness,
            t.occlusion,
            t.emissive,
            t.normal,
        ]
        .iter()
        .enumerate()
        {
            let Some(index) = texture else { continue };
            let info = json!({"index":index,"texCoord":t.channels[i]});
            match i {
                0 => material["pbrMetallicRoughness"]["baseColorTexture"] = info,
                1 => material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = info,
                2 => material["occlusionTexture"] = info,
                3 => material["emissiveTexture"] = info,
                _ => material["normalTexture"] = info,
            }
        }
        materials.push(material);
    }
    if materials.is_empty() {
        materials.push(json!({"name":"Default"}));
    }
    let mut meshes = vec![];
    let mut nodes = vec![];
    let yup = |p: jolteon_ir::Vec3| [p.x, p.z, -p.y];
    for obj in scene.objects.iter().filter(|o| o.visible) {
        let src = &scene.meshes[obj.mesh_idx];
        if src.indices.is_empty() {
            continue;
        }
        let pos: Vec<_> = src
            .positions
            .iter()
            .flat_map(|&p| yup(obj.transform.transform_point(p)))
            .collect();
        let mut attrs = json!({"POSITION":buf.floats(&pos,"VEC3",3,true)});
        if src.positions.len() == src.normals.len() {
            let normals: Vec<_> = src
                .normals
                .iter()
                .flat_map(|&n| {
                    yup(jolteon_ir::Mat4::transform_normal_with_inv(
                        obj.inv_transform,
                        n,
                    ))
                })
                .collect();
            attrs["NORMAL"] = json!(buf.floats(&normals, "VEC3", 3, false));
        }
        for (channel, coords) in
            std::iter::once((0, &src.uvs)).chain(src.extra_uvs.iter().map(|(&i, v)| (i, v)))
        {
            if coords.len() == src.positions.len() {
                let uv: Vec<_> = coords.iter().flat_map(|p| [p.x, p.y]).collect();
                attrs[format!("TEXCOORD_{channel}")] = json!(buf.floats(&uv, "VEC2", 2, false));
            }
        }
        let mut slots = BTreeMap::<_, Vec<u8>>::new();
        for (i, t) in src.indices.iter().enumerate() {
            if t.iter().any(|&v| v as usize >= src.positions.len()) {
                return Err("invalid scene triangle index".into());
            }
            let slot = obj
                .material_override
                .unwrap_or_else(|| src.tri_materials.get(i).copied().unwrap_or(0));
            let bytes = slots.entry(slot).or_default();
            for v in t {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut primitives = Vec::new();
        for (slot, bytes) in slots {
            let view = buf.view(&bytes);
            let accessor = buf.accessors.len();
            buf.accessors.push(json!({"bufferView":view,"componentType":5125,"type":"SCALAR","count":bytes.len()/4}));
            primitives.push(json!({"attributes":attrs,"indices":accessor,"material":slot}));
        }
        nodes.push(json!({"mesh":meshes.len(),"name":obj.name}));
        meshes.push(json!({"name":obj.name,"primitives":primitives}));
    }
    if meshes.is_empty() {
        return Err("no visible geometry in scene".into());
    }
    let mut doc = json!({"asset":{"version":"2.0","generator":"Jolteon"},"scene":0,"scenes":[{"nodes":(0..nodes.len()).collect::<Vec<_>>()}],
        "nodes":nodes,"meshes":meshes,"materials":materials,"buffers":[{"byteLength":buf.bytes.len()}],"bufferViews":buf.views,"accessors":buf.accessors});
    if !images.is_empty() {
        doc["textures"] = json!((0..images.len())
            .map(|i| json!({"source":i}))
            .collect::<Vec<_>>());
        doc["images"] = json!(images);
    }
    if materials.iter().any(|m| m.get("extensions").is_some()) {
        doc["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }
    encode(&doc, buf.bytes)
}

pub(crate) struct Media {
    file: std::path::PathBuf,
    binding: String,
    data: Vec<u8>,
}

pub(crate) fn embedded_media(
    asset: &Asset,
    output: &jolteon_io::Dir,
    destination: &std::path::Path,
) -> Result<Vec<Media>> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let mut result = Vec::new();
    for (key, b64) in asset
        .images
        .iter()
        .filter(|(key, _)| key.starts_with("fbx_media_"))
    {
        let data = STANDARD.decode(b64).map_err(|e| e.to_string())?;
        let digest = data.iter().fold(14695981039346656037u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(1099511628211)
        });
        let suffix = std::path::Path::new(key)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin");
        let file = destination.with_file_name(format!("media_{digest:016x}.{suffix}"));
        if file == destination {
            return Err("embedded sidecar conflicts with the source destination".into());
        }
        match output.symlink_metadata(&file) {
            Ok(meta) if meta.is_file() && output.read(&file).is_ok_and(|bytes| bytes == data) => {}
            Ok(_) => {
                return Err(format!(
                    "conflicting embedded media output: {}",
                    file.display()
                ))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", file.display())),
        }
        result.push(Media {
            file,
            binding: key.clone(),
            data,
        });
    }
    Ok(result)
}

pub(crate) fn publish_media(
    media: Vec<Media>,
    output: &jolteon_io::Dir,
    warnings: &mut Vec<Value>,
) {
    for m in media {
        // The editable file already contains every byte. A failed optional extraction
        // must not turn a successfully published document into a failed import.
        match jolteon_io::publish(output, &m.file, &m.data, false) {
            Ok(()) => {}
            Err(e)
                if e.kind() == std::io::ErrorKind::AlreadyExists
                    && output.read(&m.file).is_ok_and(|v| v == m.data) => {}
            Err(e) => {
                warnings.push(json!({"code":"embedded_media_extraction_failed","binding":m.binding,"output":m.file,"error":e.to_string()}));
                continue;
            }
        }
        warnings
            .push(json!({"code":"extracted_embedded_media","binding":m.binding,"output":m.file}));
    }
}
