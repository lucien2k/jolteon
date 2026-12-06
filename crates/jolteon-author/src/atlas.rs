use crate::{
    bake::raster_rect,
    material_sample::{encode, Textures},
    model::*,
    tangent::Surface,
    texture::Image,
    uv,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{Vec3, Vec4};
use jolteon_io::ResourceDir;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    channel: usize,
    resolution: u32,
    padding: u32,
    name: Option<String>,
}
fn frame(t: Vec4, n: Vec3) -> [Vec3; 3] {
    let x = (t.truncate() - n * t.truncate().dot(n)).normalize_or_zero();
    [x, n.cross(x) * t.w.signum(), n]
}
pub fn apply(a: &mut Asset, name: &str, dir: &ResourceDir, s: Options) -> Result<Vec<String>> {
    let index = a
        .meshes
        .iter()
        .position(|m| m.name == name)
        .ok_or("unknown atlas mesh")?;
    let original = &a.meshes[index];
    if s.channel >= original.channels()
        || !(1..=4096).contains(&s.resolution)
        || s.padding >= s.resolution
    {
        return Err("invalid atlas channel, resolution or padding".into());
    }
    let material = s.name.unwrap_or_else(|| format!("{name}_Atlas"));
    if material.is_empty() || a.materials.iter().any(|m| m.name == material) {
        return Err("choose a new atlas material name".into());
    }
    let slots: BTreeSet<_> = original.faces.values().map(|f| f.material).collect();
    let base = &a.materials[*slots.first().ok_or("empty atlas mesh")?];
    if slots.iter().any(|&i| {
        a.materials[i].two_sided != base.two_sided || a.materials[i].masked != base.masked
    }) {
        return Err("one material requires matching cull and alpha modes".into());
    }
    let roles = [
        "color",
        "metallic_roughness",
        "normal",
        "emissive",
        "occlusion",
    ];
    let textures = Textures::load(a, original, dir, &roles)?;
    let mut mesh = original.clone();
    let ids = mesh.faces.keys().cloned().collect();
    uv::unwrap(&mut mesh, &ids, s.channel)?;
    uv::pack(&mut mesh, s.channel, s.resolution, s.padding)?;
    let size = s.resolution as usize;
    let mut new = base.clone();
    new.name = material.clone();
    new.textures.clear();
    new.color = [1.; 4];
    new.roughness = 1.;
    new.metallic = 1.;
    new.emissive = [0.; 3];
    let mut images = BTreeMap::new();
    for role in roles {
        if role == "normal" || role == "occlusion" {
            if !slots
                .iter()
                .any(|&i| a.materials[i].textures.contains_key(role))
            {
                continue;
            }
        }
        if role == "emissive" {
            if slots.iter().all(|&i| a.materials[i].emissive == [0.; 3]) {
                continue;
            }
            new.emissive = [1.; 3];
        }
        let mut image = Image::empty(size, size)?;
        let mut mask = vec![false; size * size];
        for &slot in &slots {
            let mat = &a.materials[slot];
            let old_ch = mat
                .textures
                .get("normal")
                .map(|v| v.channel)
                .unwrap_or(s.channel);
            let normals = role == "normal";
            let surface = Surface::new(original, slot, normals.then_some(old_ch))?;
            let atlas = Surface::new(&mesh, slot, normals.then_some(s.channel))?;
            for (ti, &(f, t)) in surface.triangles.iter().enumerate() {
                let (af, at) = atlas.triangles[ti];
                let uv = at.map(|c| af.uv[s.channel][c]);
                let flat = f.normal(&mesh.positions);
                raster_rect(uv, size, size, |i, w| {
                    let mut v = textures.sample(mat, role, f, t, w);
                    if normals {
                        let blend = |ts: [Vec4; 3]| ts[0] * w.x + ts[1] * w.y + ts[2] * w.z;
                        let ns = t.map(|c| f.normals.get(c).copied().unwrap_or(flat));
                        let n = (ns[0] * w.x + ns[1] * w.y + ns[2] * w.z).normalize_or_zero();
                        let old = frame(blend(surface.tangents[ti]), n);
                        let next = frame(blend(atlas.tangents[ti]), n);
                        let normal = v.truncate() * 2. - 1.;
                        let world = old[0] * normal.x + old[1] * normal.y + old[2] * normal.z;
                        v = (Vec3::from_array(next.map(|axis| axis.dot(world)))
                            .normalize_or_zero()
                            * 0.5
                            + 0.5)
                            .extend(1.);
                    }
                    image.set(i, encode(v, role));
                    mask[i] = true;
                });
            }
        }
        image.dilate(mask, s.padding as usize)?;
        let path = format!("{material}_{role}.png");
        if a.images.contains_key(&path)
            || a.materials
                .iter()
                .any(|m| m.textures.values().any(|b| b.path == path))
        {
            return Err(format!("atlas image already exists: {path}"));
        }
        images.insert(path.clone(), STANDARD.encode(image.png()));
        new.textures.insert(
            role.into(),
            Binding {
                path,
                channel: s.channel,
            },
        );
    }
    let old_images: BTreeSet<_> = slots
        .iter()
        .flat_map(|&i| a.materials[i].textures.values().map(|b| b.path.clone()))
        .collect();
    let files = images.keys().cloned().collect();
    let slot = a.materials.len();
    for f in mesh.faces.values_mut() {
        f.material = slot;
    }
    a.materials.push(new);
    a.meshes[index] = mesh;
    a.images.extend(images);
    let used: BTreeSet<_> = a
        .meshes
        .iter()
        .flat_map(|m| m.faces.values().map(|f| f.material))
        .collect();
    let map: BTreeMap<_, _> = used
        .iter()
        .copied()
        .enumerate()
        .map(|(new, old)| (old, new))
        .collect();
    a.materials = used.iter().map(|&i| a.materials[i].clone()).collect();
    for m in &mut a.meshes {
        for f in m.faces.values_mut() {
            f.material = map[&f.material];
        }
    }
    let referenced: BTreeSet<_> = a
        .materials
        .iter()
        .flat_map(|m| m.textures.values().map(|b| &b.path))
        .collect();
    a.images
        .retain(|path, _| !old_images.contains(path) || referenced.contains(path));
    a.validate()?;
    Ok(files)
}

pub(super) fn package(
    asset: &mut Asset,
    images: &[String],
    resources: &ResourceDir,
    output: &jolteon_io::Dir,
    out: &std::path::Path,
) -> Result<()> {
    use std::path::Path;
    for binding in asset.materials.iter().flat_map(|m| m.textures.values()) {
        if !asset.images.contains_key(&binding.path) {
            asset.images.insert(
                binding.path.clone(),
                STANDARD.encode(resources.read(&binding.path).map_err(|e| e.to_string())?),
            );
        }
    }
    let mut files = Vec::new();
    for path in images {
        if Path::new(path).file_name().and_then(|n| n.to_str()) != Some(path.as_str()) {
            return Err("atlas material name must fit a single filename".into());
        }
        let encoded = asset.images.remove(path).ok_or("missing atlas image")?;
        files.push((path, STANDARD.decode(encoded).map_err(|e| e.to_string())?));
    }
    if asset.uses_v3_features() {
        asset.version = 3;
    }
    let source = serde_json::to_vec(&asset).map_err(|e| e.to_string())?;
    jolteon_io::publish_directory(output, out, |stage| {
        for (name, data) in files {
            stage.write(name, data)?;
        }
        stage.write("asset.jasset", &source)
    })
    .map_err(|e| e.to_string())
}
