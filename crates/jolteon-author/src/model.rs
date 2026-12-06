use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use crate::animation::Track;
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub pivot: Vec3,
    pub materials: Vec<Material>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub images: BTreeMap<String, String>,
    pub meshes: Vec<Mesh>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sockets: BTreeMap<String, Socket>,
    #[serde(default)]
    pub bones: Vec<Bone>,
    #[serde(default)]
    pub clips: BTreeMap<String, Vec<Track>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub morph_tracks: BTreeMap<String, BTreeMap<String, MorphWeightTrack>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clip_extras: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub looping: BTreeSet<String>,
}

/// A glTF weight channel on one mesh node. Key components follow the named target order.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphWeightTrack {
    pub targets: Vec<String>,
    #[serde(default)]
    pub interpolation: crate::animation::Interpolation,
    pub keys: Vec<crate::animation::Point>,
}

impl MorphWeightTrack {
    fn validate(&self, mesh: &Mesh) -> Result<()> {
        use crate::animation::Interpolation;
        let width = self.targets.len();
        if width == 0
            || self.targets.iter().collect::<BTreeSet<_>>().len() != width
            || self
                .targets
                .iter()
                .any(|name| !mesh.morphs.contains_key(name))
        {
            return Err("expected distinct morph target names present on the mesh".into());
        }
        let cubic = self.interpolation == Interpolation::Cubic;
        if self.keys.is_empty()
            || (cubic && self.keys.len() < 2)
            || self
                .keys
                .windows(2)
                .any(|pair| pair[0].time >= pair[1].time)
        {
            return Err("invalid morph key count or order".into());
        }
        let valid = |v: &[f32]| v.len() == width && v.iter().all(|n| n.is_finite());
        for key in &self.keys {
            if !key.time.is_finite()
                || key.time < 0.
                || !valid(&key.value)
                || [&key.incoming, &key.outgoing].iter().any(|v| {
                    if cubic {
                        !valid(v)
                    } else {
                        !v.is_empty()
                    }
                })
            {
                return Err(format!(
                    "invalid morph weight key or tangent at {}",
                    key.time
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: String,
    #[serde(default)]
    pub masked: bool,
    #[serde(default = "white")]
    pub color: [f32; 4],
    #[serde(default = "roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default)]
    pub two_sided: bool,
    #[serde(default)]
    pub textures: BTreeMap<String, Binding>,
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub path: String,
    pub channel: usize,
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub faces: BTreeMap<String, Face>,
    #[serde(default)]
    pub seams: BTreeSet<[usize; 2]>,
    #[serde(default)]
    pub weights: Vec<BTreeMap<usize, f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inverse_binds: Vec<Mat4>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub morphs: BTreeMap<String, Morph>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub morph_defaults: BTreeMap<String, f32>,
}

#[derive(Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub vertices: Vec<usize>,
    pub material: usize,
    pub uv: Vec<Vec<Vec2>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normals: Vec<Vec3>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<Vec<Vec4>>,
}

#[derive(Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Morph {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub positions: BTreeMap<usize, Vec3>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub normals: BTreeMap<String, Vec<Vec3>>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Socket {
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub translation: Vec3,
    #[serde(default = "identity")]
    pub rotation: Quat,
    #[serde(default = "unit_scale")]
    pub scale: Vec3,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: Vec3,
    #[serde(default = "identity")]
    pub rotation: Quat,
    #[serde(default = "unit_scale")]
    pub scale: Vec3,
}
fn unit_scale() -> Vec3 {
    Vec3::ONE
}
fn identity() -> Quat {
    Quat::IDENTITY
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    #[serde(default)]
    pub scale: Option<Vec3>,
    pub time: f32,
    pub translation: Vec3,
    pub rotation: Quat,
}

pub fn edge(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

fn white() -> [f32; 4] {
    [1.; 4]
}
fn roughness() -> f32 {
    1.
}

impl Face {
    pub fn normal(&self, positions: &[Vec3]) -> Vec3 {
        crate::blender::face_normal(&self.vertices, positions)
    }
    pub fn triangles(&self, positions: &[Vec3]) -> Result<Vec<[usize; 3]>> {
        if self.vertices.len() == 3 {
            return Ok(vec![[0, 1, 2]]);
        }
        let normal = self.normal(positions);
        let axis = normal.abs().max_position();
        let xy: Vec<_> = self
            .vertices
            .iter()
            .flat_map(|&v| {
                let p = positions[v];
                [p[(axis + 1) % 3] as f64, p[(axis + 2) % 3] as f64]
            })
            .collect();
        let indices = earcutr::earcut(&xy, &[], 2).map_err(|e| e.to_string())?;
        if indices.len() != 3 * (self.vertices.len() - 2) {
            return Err("polygon is degenerate or non-simple".into());
        }
        Ok(indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let mut tri = *t;
                let [a, b, c] = tri.map(|i| positions[self.vertices[i]]);
                if (b - a).cross(c - a).dot(normal) < 0. {
                    tri.swap(1, 2);
                }
                tri
            })
            .collect())
    }
}

impl Mesh {
    pub(crate) fn validate_face(
        &self,
        id: &str,
        f: &Face,
        material_count: usize,
        channels: usize,
        color_count: usize,
    ) -> Result<()> {
        let n = f.vertices.len();
        if n < 3
            || f.vertices.iter().collect::<BTreeSet<_>>().len() != n
            || f.vertices.iter().any(|&v| v >= self.positions.len())
            || f.material >= material_count
            || f.colors.len() != color_count
            || f.colors.iter().any(|ch| ch.len() != n || ch.iter().any(|c| !c.is_finite() || c.min_element() < 0. || c.max_element() > 1.))
            || f.uv.len() != channels
            || f.uv
                .iter()
                .any(|u| u.len() != n || u.iter().any(|p| !p.is_finite()))
            || (!f.normals.is_empty()
                && (f.normals.len() != n || f.normals.iter().any(|n| !n.is_normalized())))
            || (f.normal(&self.positions) == Vec3::ZERO && !(n==3 && self.morphs.values().any(|t|{
                let [a,b,c]=[0,1,2].map(|j| {let v=f.vertices[j];self.positions[v]+t.positions.get(&v).copied().unwrap_or_default()});
                (b-a).cross(c-a).length_squared()>1e-24
            })))
        {
            return Err(format!("invalid face {} / {id}", self.name));
        }
        f.triangles(&self.positions)?;
        Ok(())
    }
    pub fn channels(&self) -> usize {
        self.faces.values().next().map_or(0, |f| f.uv.len())
    }
    pub fn tri_count(&self) -> usize {
        self.faces.values().map(|f| f.vertices.len() - 2).sum()
    }
    pub fn edges(&self) -> BTreeMap<[usize; 2], Vec<(String, usize)>> {
        let mut edges = BTreeMap::new();
        for (id, f) in &self.faces {
            for (i, &a) in f.vertices.iter().enumerate() {
                let b = f.vertices[(i + 1) % f.vertices.len()];
                edges
                    .entry(edge(a, b))
                    .or_insert_with(Vec::new)
                    .push((id.clone(), i));
            }
        }
        edges
    }
}

impl Asset {
    pub fn uses_v3_features(&self) -> bool {
        !self.sockets.is_empty() || self.meshes.iter().any(|m| !m.morphs.is_empty() || m.faces.values().any(|f| !f.colors.is_empty()))
    }

    pub(super) fn validate_metadata(&self) -> Result<()> {
        if !matches!(self.version, 1..=3) {
            return Err(format!("unsupported editable source version {}", self.version));
        }
        if self.name.is_empty()
            || !self.pivot.is_finite()
            || self.meshes.is_empty()
            || self.materials.is_empty()
        {
            return Err("asset needs a name, finite pivot, mesh and material".into());
        }
        for names in [
            self.meshes
                .iter()
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>(),
            self.materials.iter().map(|m| m.name.as_str()).collect(),
            self.bones.iter().map(|b| b.name.as_str()).collect(),
        ] {
            if names.iter().any(|n| n.is_empty())
                || names.iter().collect::<BTreeSet<_>>().len() != names.len()
            {
                return Err("duplicate or empty name".into());
            }
        }
        for (name, socket) in &self.sockets {
            if name.is_empty() || !socket.translation.is_finite() || !socket.rotation.is_normalized() || !socket.scale.is_finite() || socket.scale.abs().min_element() == 0.
                || socket.parent.as_ref().is_some_and(|p| !self.bones.iter().any(|b| &b.name == p)) {
                return Err(format!("invalid socket {name}"));
            }
        }
        for m in &self.materials {
            if m.color
                .iter()
                .chain([&m.roughness, &m.metallic])
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return Err(format!("invalid material factors on {}", m.name));
            }
        }
        if self.materials.iter().any(|m|m.emissive.iter().any(|e|!e.is_finite()||*e<0.)){ return Err("invalid emissive factor".into()); }
        for (i, b) in self.bones.iter().enumerate() {
            if b.parent.is_some_and(|p| p >= i)
                || !b.translation.is_finite()
                || !b.rotation.is_normalized()
                || !b.scale.is_finite()
                || b.scale.abs().min_element() == 0.
                || i > u16::MAX as usize
            {
                return Err(format!("invalid parent or bind pose for {}", b.name));
            }
        }
        for (clip, extras) in &self.clip_extras {
            if !self.clips.contains_key(clip) {
                return Err(format!("extras on unknown clip '{clip}'"));
            }
            if self.looping.contains(clip) && !extras.is_object() {
                return Err(format!("looping clip '{clip}' requires object extras"));
            }
        }
        if self.looping.iter().any(|n| !self.clips.contains_key(n)) {
            return Err("unknown looping clip".into());
        }
        for (clip, meshes) in &self.morph_tracks {
            if !self.clips.contains_key(clip) || meshes.is_empty() {
                return Err(format!("missing clip or empty morph tracks for '{clip}'"));
            }
            for (name, track) in meshes {
                let mesh = crate::mesh(self, name)?;
                track.validate(mesh).map_err(|e| format!("{clip} / {name}: {e}"))?;
            }
        }
        for (name, tracks) in &self.clips {
            let mut targets = BTreeSet::new();
            if name.is_empty() || (tracks.is_empty() && !self.morph_tracks.contains_key(name)) {
                return Err("empty animation clip".into());
            }
            for t in tracks {
                if t.bone >= self.bones.len() || !targets.insert(t.bone) || t.curves.is_empty() {
                    return Err(format!("invalid keys or target in {name}"));
                }
                for (&path, c) in &t.curves {
                    c.validate(path)
                        .map_err(|e| format!("{name} / {}: {e}", t.bone))?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn validate_mesh(&self, m: &Mesh) -> Result<()> {
        if m.positions.iter().any(|p| !p.is_finite()) || m.faces.is_empty() {
            return Err(format!("invalid geometry in {}", m.name));
        }
        for (name, morph) in &m.morphs {
            if name.is_empty() || morph.positions.iter().any(|(i, p)| *i >= m.positions.len() || !p.is_finite())
                || morph.normals.iter().any(|(id, ns)| m.faces.get(id).is_none_or(|f| f.vertices.len() != ns.len()) || ns.iter().any(|n| !n.is_finite())) {
                return Err(format!("invalid morph {name} on {}", m.name));
            }
        }
        if m.morph_defaults.iter().any(|(name,w)| !m.morphs.contains_key(name) || !w.is_finite()) {
            return Err(format!("invalid morph defaults on {}", m.name));
        }
        let color_count = m.faces.values().next().map_or(0, |f| f.colors.len());
        for (id, f) in &m.faces {
            m.validate_face(id, f, self.materials.len(), m.channels(), color_count)?;
        }
        if !m.seams.is_empty() {
            let edges = m.edges();
            if m.seams.iter().any(|e| !edges.contains_key(e)) {
                return Err(format!("invalid seam on {}", m.name));
            }
        }
        if !m.inverse_binds.is_empty()
            && (m.inverse_binds.len() != self.bones.len()
                || m.inverse_binds.iter().any(|m| !m.is_finite()))
        {
            return Err("invalid inverse bind matrices".into());
        }
        if !m.weights.is_empty()
            && (m.weights.len() != m.positions.len()
                || m.weights.iter().any(|w| {
                    w.len() > 4
                        || w.is_empty()
                        || w.iter()
                            .any(|(b, v)| *b >= self.bones.len() || !v.is_finite() || *v <= 0.)
                        || (w.values().sum::<f32>() - 1.).abs() > 1e-5
                }))
        {
            return Err(format!("invalid skin weights on {}", m.name));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_metadata()?;
        for m in &self.meshes {
            self.validate_mesh(m)?;
        }
        Ok(())
    }
    /// Use a compatible skeleton's joint order. Every numeric joint reference moves together.
    pub fn reuse_rig(&mut self, template: &Asset) -> Result<()> {
        if self.bones.is_empty() || self.bones.len() != template.bones.len() {
            return Err("rigs need the same nonempty joint set".into());
        }
        let indices: BTreeMap<_, _> = template
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let mut mapping = Vec::with_capacity(self.bones.len());
        for bone in &self.bones {
            let &i = indices
                .get(bone.name.as_str())
                .ok_or_else(|| format!("template missing joint '{}'", bone.name))?;
            let other = &template.bones[i];
            if bone.parent.map(|p| &self.bones[p].name)
                != other.parent.map(|p| &template.bones[p].name)
                || !bone.scale.abs_diff_eq(other.scale, 1e-5)
                || !bone.translation.abs_diff_eq(other.translation, 1e-5)
                || !Mat4::from_quat(bone.rotation)
                    .abs_diff_eq(Mat4::from_quat(other.rotation), 1e-5)
            {
                return Err(format!(
                    "incompatible parent or rest transform for '{}'",
                    bone.name
                ));
            }
            mapping.push(i);
        }
        for m in &mut self.meshes {
            for weights in &mut m.weights {
                *weights = weights.iter().map(|(&i, &v)| (mapping[i], v)).collect();
            }
            if !m.inverse_binds.is_empty() {
                let original = m.inverse_binds.clone();
                for (i, &new) in mapping.iter().enumerate() {
                    m.inverse_binds[new] = original[i];
                }
            }
        }
        for track in self.clips.values_mut().flatten() {
            track.bone = mapping[track.bone];
        }
        self.bones = template.bones.clone();
        self.validate()
    }
    pub fn bind_matrices(&self) -> Vec<Mat4> {
        world_matrices(&self.bones)
    }
}
pub fn world_matrices(bones: &[Bone]) -> Vec<Mat4> {
    let mut world = Vec::with_capacity(bones.len());
    for b in bones {
        let local = Mat4::from_scale_rotation_translation(b.scale, b.rotation, b.translation);
        world.push(b.parent.map_or(local, |p| world[p] * local));
    }
    world
}
