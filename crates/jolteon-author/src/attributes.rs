use crate::{geometry::Selector, model::*};
use glam::{Mat4, Quat, Vec3, Vec4};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub type Weights = BTreeMap<String, f32>;

/// Normalise once after summing all weighted deltas, in bind space.
pub fn deform(mesh: &mut Mesh, weights: &Weights) {
    let mut normals: BTreeMap<&str, Vec<Vec3>> = BTreeMap::new();
    for (name, morph) in &mesh.morphs {
        let w = weights
            .get(name)
            .or_else(|| mesh.morph_defaults.get(name))
            .copied()
            .unwrap_or_default();
        if w == 0. {
            continue;
        }
        for (&v, &d) in &morph.positions {
            mesh.positions[v] += w * d;
        }
        for (id, deltas) in &morph.normals {
            let face = &mesh.faces[id];
            if face.normals.is_empty() {
                continue;
            }
            let dest = normals
                .entry(id.as_str())
                .or_insert_with(|| face.normals.clone());
            for (n, d) in dest.iter_mut().zip(deltas) {
                *n += w * *d;
            }
        }
    }
    for (id, values) in normals {
        let f = mesh.faces.get_mut(id).unwrap();
        for (n, v) in f.normals.iter_mut().zip(values) {
            *n = v.try_normalize().unwrap_or(*n);
        }
    }
}

fn validate_overrides(asset: &Asset, weights: &Weights) -> Result<()> {
    for (name, weight) in weights {
        if !weight.is_finite() || !asset.meshes.iter().any(|m| m.morphs.contains_key(name)) {
            return Err(format!("unknown morph or nonfinite weight '{name}'"));
        }
    }
    Ok(())
}

pub fn evaluated(mut asset: Asset, weights: &Weights) -> Result<Asset> {
    validate_overrides(&asset, weights)?;
    // A static preview has baked geometry. Drop only animations with no joint channels.
    for name in std::mem::take(&mut asset.morph_tracks).into_keys() {
        if asset.clips.get(&name).is_some_and(Vec::is_empty) {
            asset.clips.remove(&name);
            asset.looping.remove(&name);
            asset.clip_extras.remove(&name);
        }
    }
    for mesh in &mut asset.meshes {
        deform(mesh, weights);
        mesh.morphs.clear();
        mesh.morph_defaults.clear();
    }
    Ok(asset)
}

fn animated(mut owner: Asset, weights: &Weights) -> Result<Asset> {
    validate_overrides(&owner, weights)?;
    for mesh in &mut owner.meshes {
        for (name, &w) in weights {
            if mesh.morphs.contains_key(name) {
                mesh.morph_defaults.insert(name.clone(), w);
            }
        }
    }
    // Explicit overrides win over keyed channels, including during a cubic segment.
    // Keep the original key times so overriding a face never shortens the clip.
    for tracks in owner.morph_tracks.values_mut() {
        for track in tracks.values_mut() {
            for (column, name) in track.targets.iter().enumerate() {
                if let Some(&w) = weights.get(name) {
                    for key in &mut track.keys {
                        key.value[column] = w;
                        if let Some(t) = key.incoming.get_mut(column) {
                            *t = 0.;
                        }
                        if let Some(t) = key.outgoing.get_mut(column) {
                            *t = 0.;
                        }
                    }
                }
            }
        }
    }
    Ok(owner)
}

pub fn animated_piece(asset: Asset, weights: &Weights) -> Result<Asset> {
    let shared = weights
        .iter()
        .filter(|(n, _)| asset.meshes.iter().any(|m| m.morphs.contains_key(*n)))
        .map(|(n, w)| (n.clone(), *w))
        .collect();
    animated(asset, &shared)
}

pub fn evaluated_piece(asset: Asset, weights: &Weights) -> Result<Asset> {
    let shared = weights
        .iter()
        .filter(|(n, _)| asset.meshes.iter().any(|m| m.morphs.contains_key(*n)))
        .map(|(n, w)| (n.clone(), *w))
        .collect();
    evaluated(asset, &shared)
}

pub fn socket_matrices(
    a: &Asset,
    joints: &[Mat4],
    basis: Mat4,
) -> Result<BTreeMap<String, [f32; 16]>> {
    a.sockets
        .iter()
        .map(|(n, s)| {
            let parent = match &s.parent {
                Some(n) => joints[crate::animation::joint_index(a, n)?],
                None => Mat4::IDENTITY,
            };
            let local = Mat4::from_scale_rotation_translation(s.scale, s.rotation, s.translation);
            Ok((n.clone(), (basis * parent * local).to_cols_array()))
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    SetMorph {
        name: String,
        #[serde(default)]
        positions: BTreeMap<String, Vec3>,
        #[serde(default)]
        normals: BTreeMap<String, Vec<Vec3>>,
        default: Option<f32>,
    },
    DeleteMorph {
        name: String,
    },
    RenameMorph {
        name: String,
        to: String,
    },
    MorphFromMesh {
        name: String,
        mesh: String,
        source: Option<String>,
    },
    TransferMorph {
        name: String,
        mesh: String,
        source: Option<String>,
        #[serde(default)]
        joints: Vec<String>,
        #[serde(default)]
        clearance: f32,
    },
    ApplyMorph {
        morphs: Weights,
    },
    Socket {
        name: String,
        parent: Option<String>,
        translation: Option<Vec3>,
        rotation: Option<Quat>,
        scale: Option<Vec3>,
        select: Option<Selector>,
    },
    DeleteSocket {
        name: String,
    },
    AddColorChannel {
        copy: Option<usize>,
        value: Option<Vec4>,
    },
    RemoveColorChannel {
        channel: usize,
    },
    SetColor {
        channel: usize,
        value: Vec4,
        #[serde(default)]
        select: Selector,
    },
    ColorFrom {
        channel: usize,
        source: Field,
        #[serde(default)]
        select: Selector,
        component: Option<usize>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Field {
    Height { axis: Vec3 },
    Distance { point: Vec3 },
    Joint { name: String },
    Curvature,
    Ao { distance: f32, rays: u32 },
}

impl Operation {
    pub fn apply(
        self,
        asset: &mut Asset,
        i: usize,
        named: &BTreeMap<String, Selector>,
        input: Option<&jolteon_io::Dir>,
    ) -> Result<Value> {
        let m = &mut asset.meshes[i];
        match self {
            Self::SetMorph {
                name,
                positions,
                normals,
                default,
            } => {
                let positions = positions
                    .into_iter()
                    .map(|(key, delta)| {
                        let v = key
                            .parse::<usize>()
                            .map_err(|_| format!("invalid morph vertex {key}"))?;
                        if key != v.to_string() {
                            return Err(format!("invalid morph vertex {key}"));
                        }
                        Ok((v, delta))
                    })
                    .collect::<Result<_>>()?;
                m.morphs.insert(name.clone(), Morph { positions, normals });
                if let Some(w) = default {
                    m.morph_defaults.insert(name, w);
                }
            }
            Self::DeleteMorph { name } => {
                if asset.morph_tracks.values().filter_map(|tracks| tracks.get(&m.name))
                    .any(|track| track.targets.contains(&name)) {
                    return Err(format!("morph '{name}' is animated; update or delete its weight curve first"));
                }
                m.morphs.remove(&name).ok_or("unknown morph")?;
                m.morph_defaults.remove(&name);
            }
            Self::RenameMorph { name, to } => {
                if m.morphs.contains_key(&to) {
                    return Err("morph name already exists".into());
                }
                let target = m.morphs.remove(&name).ok_or("unknown morph")?;
                for track in asset.morph_tracks.values_mut().filter_map(|tracks| tracks.get_mut(&m.name)) {
                    if let Some(target) = track.targets.iter_mut().find(|target| **target == name) {
                        target.clone_from(&to);
                    }
                }
                m.morphs.insert(to.clone(), target);
                if let Some(w) = m.morph_defaults.remove(&name) {
                    m.morph_defaults.insert(to, w);
                }
            }
            Self::MorphFromMesh { name, mesh, source } => {
                let external = source
                    .map(|p| crate::source(input.ok_or("missing source directory")?, &p))
                    .transpose()?;
                let src = crate::mesh(external.as_ref().unwrap_or(asset), &mesh)?;
                let dest = &asset.meshes[i];
                if src.positions.len() != dest.positions.len() {
                    return Err("morph source needs the same vertex order and count".into());
                }
                let positions = src
                    .positions
                    .iter()
                    .zip(&dest.positions)
                    .enumerate()
                    .map(|(i, (a, b))| (i, *a - *b))
                    .filter(|(_, d)| *d != Vec3::ZERO)
                    .collect();
                let normals = src
                    .faces
                    .iter()
                    .filter_map(|(id, f)| {
                        let matching = dest.faces.get(id)?;
                        if matching.vertices != f.vertices {
                            return None;
                        }
                        let old = &matching.normals;
                        if old.is_empty() || old.len() != f.normals.len() {
                            return None;
                        }
                        let ds: Vec<_> = f.normals.iter().zip(old).map(|(a, b)| *a - *b).collect();
                        ds.iter()
                            .any(|d| *d != Vec3::ZERO)
                            .then(|| (id.clone(), ds))
                    })
                    .collect();
                asset.meshes[i]
                    .morphs
                    .insert(name, Morph { positions, normals });
            }
            Self::TransferMorph {
                name,
                mesh,
                joints,
                source,
                clearance,
            } => {
                let external = source
                    .map(|p| crate::source(input.ok_or("missing source directory")?, &p))
                    .transpose()?;
                let rig = external.as_ref().unwrap_or(asset);
                let src = crate::mesh(rig, &mesh)?;
                let allowed = joints
                    .iter()
                    .map(|n| crate::animation::joint_index(rig, n))
                    .collect::<Result<Vec<_>>>()?;
                let target = src.morphs.get(&name).ok_or("source morph not found")?;
                let positions = super::projection::transfer(
                    src,
                    &asset.meshes[i],
                    &target.positions,
                    &allowed,
                    clearance,
                )?;
                asset.meshes[i].morphs.insert(
                    name,
                    Morph {
                        positions,
                        ..Default::default()
                    },
                );
            }
            Self::ApplyMorph { morphs } => {
                if morphs
                    .iter()
                    .any(|(n, w)| !m.morphs.contains_key(n) || !w.is_finite())
                {
                    return Err("unknown morph or invalid weight".into());
                }
                // Bake only this mix; the remaining targets stay relative to the new rest surface.
                let defaults = std::mem::take(&mut m.morph_defaults);
                deform(m, &morphs);
                m.morph_defaults = defaults;
                for n in morphs.keys() {
                    m.morph_defaults.remove(n);
                }
            }
            Self::Socket {
                name,
                parent,
                translation,
                rotation,
                scale,
                select,
            } => {
                let (mut t, mut r) = (
                    translation.unwrap_or_default(),
                    rotation.unwrap_or(Quat::IDENTITY),
                );
                if let Some(selection) = select {
                    if translation.is_some() || rotation.is_some() {
                        return Err("selection supplies socket position and rotation".into());
                    }
                    let mesh = &asset.meshes[i];
                    let s = selection.resolve(mesh, named)?;
                    if s.vertices.is_empty() {
                        return Err("empty socket selection".into());
                    }
                    let centre = s.vertices.iter().map(|v| mesh.positions[*v]).sum::<Vec3>()
                        / s.vertices.len() as f32;
                    let normal = s
                        .faces
                        .iter()
                        .map(|id| mesh.faces[id].normal(&mesh.positions))
                        .sum::<Vec3>()
                        .try_normalize()
                        .ok_or("selection has no average normal")?;
                    let inverse = match &parent {
                        Some(p) => asset.bind_matrices()[crate::animation::joint_index(asset, p)?]
                            .inverse(),
                        None => Mat4::IDENTITY,
                    };
                    t = inverse.transform_point3(centre);
                    r = Quat::from_rotation_arc(
                        Vec3::Z,
                        inverse.transform_vector3(normal).normalize(),
                    );
                }
                asset.sockets.insert(
                    name,
                    Socket {
                        parent,
                        translation: t,
                        rotation: r,
                        scale: scale.unwrap_or(Vec3::ONE),
                    },
                );
            }
            Self::DeleteSocket { name } => {
                asset.sockets.remove(&name).ok_or("unknown socket")?;
            }
            Self::AddColorChannel { copy, value } => {
                if copy.is_some() && value.is_some() {
                    return Err("choose value or copy for a color channel".into());
                }
                for f in m.faces.values_mut() {
                    let ch = match copy {
                        Some(i) => f.colors.get(i).ok_or("unknown color channel")?.clone(),
                        None => vec![value.unwrap_or(Vec4::ONE); f.vertices.len()],
                    };
                    f.colors.push(ch);
                }
            }
            Self::RemoveColorChannel { channel } => {
                for f in m.faces.values_mut() {
                    if channel >= f.colors.len() {
                        return Err("unknown color channel".into());
                    }
                    f.colors.remove(channel);
                }
            }
            Self::SetColor {
                channel,
                value,
                select,
            } => {
                let s = select.resolve(m, named)?;
                for id in s.faces {
                    let f = m.faces.get_mut(&id).unwrap();
                    let colors = f.colors.get_mut(channel).ok_or("unknown color channel")?;
                    for (v, c) in f.vertices.iter().zip(colors) {
                        if s.vertices.contains(v) {
                            *c = value;
                        }
                    }
                }
            }
            Self::ColorFrom {
                channel,
                source,
                select,
                component,
            } => {
                let values = super::projection::field(asset, i, source)?;
                let m = &mut asset.meshes[i];
                let s = select.resolve(m, named)?;
                if component.is_some_and(|c| c >= 4) {
                    return Err("component must be 0 through 3".into());
                }
                for id in s.faces {
                    let f = m.faces.get_mut(&id).unwrap();
                    let colors = f.colors.get_mut(channel).ok_or("unknown color channel")?;
                    for (&v, color) in f.vertices.iter().zip(colors) {
                        if s.vertices.contains(&v) {
                            if let Some(c) = component {
                                color[c] = values[v];
                            } else {
                                *color = Vec3::splat(values[v]).extend(1.);
                            }
                        }
                    }
                }
            }
        }
        if asset.uses_v3_features() {
            asset.version = 3;
        }
        Ok(json!({"mesh":asset.meshes[i].name}))
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    #[serde(default)]
    pub morphs: Weights,
    #[serde(default)]
    pub attach: Vec<Attachment>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub asset: String,
    pub socket: String,
    pub mesh: Option<String>,
}

impl Evaluation {
    pub fn from_options<T: serde::de::DeserializeOwned>(
        bytes: &[u8],
        attachments: bool,
    ) -> Result<(Self, T)> {
        let mut options: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let obj = options
            .as_object_mut()
            .ok_or("expected an options object")?;
        let mut eval = Self::default();
        if let Some(v) = obj.remove("morphs") {
            eval.morphs = serde_json::from_value(v).map_err(|e| e.to_string())?;
        }
        if attachments {
            if let Some(v) = obj.remove("attach") {
                eval.attach = serde_json::from_value(v).map_err(|e| e.to_string())?;
            }
        }
        Ok((
            eval,
            serde_json::from_value(options).map_err(|e| e.to_string())?,
        ))
    }
    pub fn flags<'a>(args: &[&'a str], attachments: bool) -> Result<(Self, Vec<&'a str>)> {
        let mut e = Self::default();
        let mut rest = Vec::new();
        let mut args = args.iter().copied();
        while let Some(arg) = args.next() {
            match arg {
                "--morphs" => {
                    e.morphs = serde_json::from_str(args.next().ok_or("missing morph weights")?)
                        .map_err(|e| e.to_string())?
                }
                "--attach" if attachments => {
                    e.attach = serde_json::from_str(args.next().ok_or("missing attachments")?)
                        .map_err(|e| e.to_string())?
                }
                _ => rest.push(arg),
            }
        }
        Ok((e, rest))
    }

    pub fn asset(&self, input: &jolteon_io::Dir, path: &str, target: &str) -> Result<Asset> {
        let owner = evaluated(crate::source(input, path)?, &self.morphs)?;
        self.attach_to(input, target, owner)
    }

    pub fn animated_asset(
        &self,
        input: &jolteon_io::Dir,
        path: &str,
        target: &str,
    ) -> Result<Asset> {
        let owner = animated(crate::source(input, path)?, &self.morphs)?;
        self.attach_to(input, target, owner)
    }

    fn attach_to(&self, input: &jolteon_io::Dir, target: &str, mut owner: Asset) -> Result<Asset> {
        if self.attach.is_empty() {
            return Ok(owner);
        }
        let idx = owner
            .meshes
            .iter()
            .position(|m| m.name == target)
            .ok_or("unknown attachment destination mesh")?;
        for (ordinal, attachment) in self.attach.iter().enumerate() {
            let socket = owner
                .sockets
                .get(&attachment.socket)
                .ok_or_else(|| format!("unknown socket {}", attachment.socket))?
                .clone();
            let mut prop = evaluated(crate::source(input, &attachment.asset)?, &Weights::new())?;
            let folder = crate::folder(input, &attachment.asset)?;
            let prefix = format!("attachment_{ordinal}_");
            let mut materials = vec![];
            for mut mat in prop.materials.drain(..) {
                mat.name = format!("{prefix}{}", mat.name);
                for binding in mat.textures.values_mut() {
                    use base64::{engine::general_purpose::STANDARD, Engine};
                    let data = match prop.images.get(&binding.path) {
                        Some(v) => v.clone(),
                        None => {
                            STANDARD.encode(folder.read(&binding.path).map_err(|e| e.to_string())?)
                        }
                    };
                    binding.path = format!("{prefix}{}", binding.path);
                    owner.images.insert(binding.path.clone(), data);
                }
                materials.push(mat);
            }
            let first = owner.materials.len();
            owner.materials.extend(materials);
            let joint = if let Some(parent) = &socket.parent {
                Some(crate::animation::joint_index(&owner, parent)?)
            } else if !owner.meshes[idx].weights.is_empty() {
                let joint = owner.bones.len();
                owner.bones.push(Bone {
                    name: format!("{prefix}model_space"),
                    parent: None,
                    translation: Vec3::ZERO,
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                });
                for m in &mut owner.meshes {
                    if !m.inverse_binds.is_empty() {
                        m.inverse_binds.push(Mat4::IDENTITY);
                    }
                }
                Some(joint)
            } else {
                None
            };
            let bind = joint
                .map(|i| {
                    owner.meshes[idx]
                        .inverse_binds
                        .get(i)
                        .map_or_else(|| owner.bind_matrices()[i], |v| v.inverse())
                })
                .unwrap_or(Mat4::IDENTITY);
            let matrix =
                bind * Mat4::from_scale_rotation_translation(
                    socket.scale,
                    socket.rotation,
                    socket.translation,
                ) * Mat4::from_translation(-prop.pivot);
            let dest = &mut owner.meshes[idx];
            if joint.is_some() && dest.weights.is_empty() {
                return Err("a joint-mounted prop requires a skinned destination mesh".into());
            }
            if attachment
                .mesh
                .as_ref()
                .is_some_and(|n| !prop.meshes.iter().any(|m| &m.name == n))
            {
                return Err("unknown prop mesh".into());
            }
            for src in prop
                .meshes
                .iter()
                .filter(|m| attachment.mesh.as_ref().is_none_or(|n| &m.name == n))
            {
                if !src.weights.is_empty() {
                    return Err("socket attachments require rigid prop meshes".into());
                }
                let offset = dest.positions.len();
                dest.positions
                    .extend(src.positions.iter().map(|p| matrix.transform_point3(*p)));
                if let Some(i) = joint {
                    dest.weights
                        .extend((0..src.positions.len()).map(|_| BTreeMap::from([(i, 1.)])));
                }
                let uv = dest.channels().max(src.channels());
                let colors = dest
                    .faces
                    .values()
                    .next()
                    .map_or(0, |f| f.colors.len())
                    .max(src.faces.values().next().map_or(0, |f| f.colors.len()));
                let pad = |f: &mut Face| {
                    f.colors
                        .resize_with(colors, || vec![Vec4::ONE; f.vertices.len()]);
                    f.uv.resize_with(uv, || vec![glam::Vec2::ZERO; f.vertices.len()]);
                };
                for f in dest.faces.values_mut() {
                    pad(f);
                }
                for (id, face) in &src.faces {
                    let mut f = face.clone();
                    pad(&mut f);
                    f.material += first;
                    for v in &mut f.vertices {
                        *v += offset;
                    }
                    for n in &mut f.normals {
                        *n = matrix
                            .inverse()
                            .transpose()
                            .transform_vector3(*n)
                            .normalize();
                    }
                    if matrix.determinant() < 0. {
                        f.vertices.reverse();
                        f.normals.reverse();
                        for ch in &mut f.uv {
                            ch.reverse();
                        }
                        for ch in &mut f.colors {
                            ch.reverse();
                        }
                    }
                    let id = format!("{prefix}{}_{id}", src.name);
                    if dest.faces.insert(id, f).is_some() {
                        return Err("attachment face name collision".into());
                    }
                }
            }
        }
        owner.validate()?;
        Ok(owner)
    }
}
