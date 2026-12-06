use crate::{
    animation::{self, Axis, ComponentKey, Joint, Property},
    model::*,
    uv,
};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Edit {
    Move {
        vertices: Vec<usize>,
        offset: Vec3,
    },
    Pivot {
        position: Vec3,
    },
    Face {
        id: String,
        face: Face,
    },
    DeleteFace {
        id: String,
    },
    Vertex {
        position: Vec3,
    },
    SplitEdge {
        edge: [usize; 2],
        factor: f32,
    },
    Extrude {
        face: String,
        offset: Vec3,
    },
    AverageIslandScale {
        channel: usize,
    },
    Seam {
        edge: [usize; 2],
        marked: bool,
    },
    SetUv {
        face: String,
        channel: usize,
        coords: Vec<Vec2>,
    },
    AddChannel {
        copy: Option<usize>,
    },
    RemoveChannel {
        channel: usize,
    },
    Unwrap {
        faces: Vec<String>,
        channel: usize,
    },
    Island {
        face: String,
        channel: usize,
        #[serde(default)]
        offset: Vec2,
        #[serde(default)]
        degrees: f32,
        #[serde(default = "one")]
        scale: Vec2,
    },
    Density {
        face: String,
        channel: usize,
        resolution: u32,
        pixels_per_meter: f32,
    },
    Pack {
        channel: usize,
        resolution: u32,
        margin: u32,
    },
    Assign {
        faces: Vec<String>,
        slot: usize,
    },
    Material {
        slot: usize,
        material: Material,
    },
    Normals {
        faces: Vec<String>,
        normal: Option<Vec3>,
    },
    Simplify {
        triangles: usize,
    },
    Lod {
        name: String,
        triangles: usize,
    },
    CollisionBox {
        name: String,
    },
    Bone {
        bone: Bone,
    },
    SetRest {
        joint: Joint,
        translation: Option<Vec3>,
        rotation: Option<Quat>,
        scale: Option<Vec3>,
    },
    SetInverseBind {
        bone: Joint,
        matrix: Mat4,
    },
    Bind {
        bone: usize,
    },
    Weight {
        vertex: usize,
        influences: BTreeMap<String, f32>,
    },
    DeleteClip {
        clip: String,
    },
    DuplicateClip {
        source: String,
        clip: String,
    },
    PatchComponent {
        clip: String,
        joint: String,
        path: Property,
        axis: Axis,
        keys: Vec<ComponentKey>,
    },
    SetClipExtras {
        clip: String,
        extras: Value,
    },
    SetCurve {
        clip: String,
        bone: Joint,
        path: crate::animation::Property,
        curve: crate::animation::Curve,
    },
    MoveKey {
        clip: String,
        bone: Joint,
        path: Option<crate::animation::Property>,
        time: f32,
        to: f32,
    },
    DeleteKey {
        clip: String,
        bone: Joint,
        path: Option<crate::animation::Property>,
        time: f32,
    },
    TrimClip {
        clip: String,
        start: f32,
        end: f32,
    },
    LoopClip {
        clip: String,
        enabled: bool,
    },
    Key {
        clip: String,
        bone: Joint,
        key: Key,
    },
}
fn one() -> Vec2 {
    Vec2::ONE
}

pub fn apply(asset: &mut Asset, mesh_name: &str, ops: Vec<Edit>) -> Result<Vec<Value>> {
    let index = asset
        .meshes
        .iter()
        .position(|m| m.name == mesh_name)
        .ok_or("unknown mesh")?;
    let mut changes = Vec::new();
    let count = ops.len();
    for (i, op) in ops.into_iter().enumerate() {
        // These edits validate only one vertex or curve and leave unrelated data intact.
        let local_validation = matches!(op, Edit::Weight { .. } | Edit::SetCurve { .. });
        let m = &mut asset.meshes[index];
        match op {
            Edit::Move { vertices, offset } => {
                let changed: BTreeSet<_> = vertices.into_iter().collect();
                for &i in &changed {
                    *m.positions.get_mut(i).ok_or("unknown vertex")? += offset
                }
                for f in m
                    .faces
                    .values_mut()
                    .filter(|f| f.vertices.iter().any(|i| changed.contains(i)))
                {
                    f.normals.clear()
                }
            }
            Edit::Pivot { position } => asset.pivot = position,
            Edit::Face { id, face } => {
                // A replaced face can drop edges that carried seams.
                if m.faces.insert(id, face).is_some() {
                    prune_seams(m);
                }
            }
            Edit::DeleteFace { id } => {
                m.faces.remove(&id).ok_or("unknown face")?;
                prune_seams(m);
            }
            Edit::Vertex { position } => {
                m.positions.push(position);
                if !m.weights.is_empty() {
                    m.weights.push([(0, 1.)].into())
                }
            }
            Edit::SplitEdge { edge, factor } => crate::blender::split_edge(m, edge, factor)?,
            Edit::Extrude { face, offset } => crate::blender::extrude(m, &face, offset)?,
            Edit::AverageIslandScale { channel } => {
                check_ch(m, channel)?;
                uv::average_scale(m, channel)?
            }
            Edit::Seam {
                edge: [a, b],
                marked,
            } => {
                let e = edge(a, b);
                if !m.edges().contains_key(&e) {
                    return Err("unknown edge".into());
                }
                if marked {
                    m.seams.insert(e);
                } else {
                    m.seams.remove(&e);
                }
            }
            Edit::AddChannel { copy } => {
                if copy.is_some_and(|ch| ch >= m.channels()) {
                    return Err("unknown UV channel".into());
                }
                for f in m.faces.values_mut() {
                    f.uv.push(
                        copy.map_or_else(
                            || vec![Vec2::ZERO; f.vertices.len()],
                            |ch| f.uv[ch].clone(),
                        ),
                    )
                }
            }
            Edit::RemoveChannel { channel } => {
                check_ch(m, channel)?;
                if channel + 1 != m.channels() {
                    return Err(
                        "remove the last UV channel first to preserve binding indices".into(),
                    );
                }
                for f in m.faces.values_mut() {
                    f.uv.remove(channel);
                }
            }
            Edit::SetUv {
                face,
                channel,
                coords,
            } => {
                check_ch(m, channel)?;
                m.faces.get_mut(&face).ok_or("unknown face")?.uv[channel] = coords;
            }
            Edit::Assign { faces, slot } => {
                for id in faces {
                    m.faces.get_mut(&id).ok_or("unknown face")?.material = slot
                }
            }
            Edit::Material { slot, material } => {
                if slot == asset.materials.len() {
                    asset.materials.push(material)
                } else {
                    *asset.materials.get_mut(slot).ok_or("unknown slot")? = material
                }
            }
            Edit::Normals { faces, normal } => {
                for id in faces {
                    let f = m.faces.get_mut(&id).ok_or("unknown face")?;
                    f.normals = normal
                        .map_or_else(Vec::new, |n| vec![n.normalize_or_zero(); f.vertices.len()]);
                }
            }
            Edit::Unwrap { faces, channel } => {
                check_ch(m, channel)?;
                if faces.iter().any(|id| !m.faces.contains_key(id)) {
                    return Err("unknown face".into());
                }
                uv::unwrap(m, &faces.into_iter().collect(), channel)?
            }
            Edit::Island {
                face,
                channel,
                offset,
                degrees,
                scale,
            } => {
                check_ch(m, channel)?;
                uv::transform(m, &face, channel, offset, degrees, scale, None)?
            }
            Edit::Pack {
                channel,
                resolution,
                margin,
            } => {
                check_ch(m, channel)?;
                uv::pack(m, channel, resolution, margin)?
            }
            Edit::Density {
                face,
                channel,
                resolution,
                pixels_per_meter,
            } => {
                check_ch(m, channel)?;
                uv::transform(
                    m,
                    &face,
                    channel,
                    Vec2::ZERO,
                    0.,
                    Vec2::ONE,
                    Some((resolution, pixels_per_meter)),
                )?
            }
            Edit::Simplify { triangles } => *m = simplify(m, triangles)?,
            Edit::Lod { name, triangles } => {
                let mut lod = simplify(m, triangles)?;
                lod.name = name;
                asset.meshes.push(lod)
            }
            Edit::CollisionBox { name } => {
                let hull = collision_box(m, name)?;
                asset.meshes.push(hull)
            }
            Edit::Bone { bone } => crate::rig::append(asset, bone)?,
            Edit::SetRest {
                joint,
                translation,
                rotation,
                scale,
            } => {
                let index = joint.resolve(asset)?;
                crate::rig::set_rest(asset, index, translation, rotation, scale)?;
            }
            Edit::SetInverseBind { bone, matrix } => {
                let joint = bone.resolve(asset)?;
                crate::rig::set_inverse_bind(asset, index, joint, matrix)?;
            }
            Edit::Bind { bone } => {
                if bone >= asset.bones.len() {
                    return Err("unknown bone".into());
                }
                m.weights = vec![[(bone, 1.)].into(); m.positions.len()];
                m.inverse_binds.clear();
            }
            Edit::Weight { vertex, influences } => {
                let mut influences: BTreeMap<usize, f32> = influences
                    .into_iter()
                    .map(|(k, v)| {
                        Ok((
                            k.parse::<usize>().map_err(|_| "invalid influence index")?,
                            v,
                        ))
                    })
                    .collect::<Result<_>>()?;
                crate::blender::normalize(&mut influences)?;
                if influences.len() > 4
                    || influences
                        .iter()
                        .any(|(&j, &w)| j >= asset.bones.len() || w <= 0.)
                {
                    return Err(format!("invalid skin weights on {}", m.name));
                }
                *m.weights
                    .get_mut(vertex)
                    .ok_or("unbound mesh or unknown vertex")? = influences;
            }
            Edit::DeleteClip { clip } => {
                asset
                    .clips
                    .remove(&clip)
                    .ok_or_else(|| format!("unknown clip '{clip}'"))?;
                asset.clip_extras.remove(&clip);
                asset.looping.remove(&clip);
            }
            Edit::DuplicateClip { source, clip } => {
                if clip.is_empty() || asset.clips.contains_key(&clip) {
                    return Err(format!("expected a new nonempty clip name, got '{clip}'"));
                }
                let tracks = asset
                    .clips
                    .get(&source)
                    .ok_or_else(|| format!("unknown clip '{source}'"))?
                    .clone();
                if let Some(extras) = asset.clip_extras.get(&source).cloned() {
                    asset.clip_extras.insert(clip.clone(), extras);
                }
                asset.clips.insert(clip.clone(), tracks);
                let looping = asset.looping.contains(&source);
                if looping {
                    asset.looping.insert(clip.clone());
                }
                changes.push(
                    json!({"op":"duplicate_clip","source":source,"clip":clip,"looping":looping}),
                );
            }
            Edit::PatchComponent {
                clip,
                joint,
                path,
                axis,
                keys,
            } => {
                let bone = animation::joint_index(asset, &joint)?;
                let curve = asset
                    .clips
                    .get_mut(&clip)
                    .and_then(|tracks| tracks.iter_mut().find(|t| t.bone == bone))
                    .and_then(|t| t.curves.get_mut(&path))
                    .ok_or_else(|| format!("missing curve '{clip}' / '{joint}' / {path:?}"))?;
                let updates = curve.patch_component(path, axis, keys)?;
                changes.push(json!({"op":"patch_component","clip":clip,"joint":joint,"path":path,"axis":axis,"changed_keys":updates}));
            }
            Edit::Key { clip, bone, key } => {
                let bone = bone.resolve(asset)?;
                crate::animation::track_mut(asset, clip, bone)?.set_key(key)?
            }
            Edit::SetClipExtras { clip, extras } => {
                if !asset.clips.contains_key(&clip) {
                    return Err(format!("unknown clip '{clip}'"));
                }
                if extras.get("jolteonLoop").is_some() {
                    return Err("use loop_clip to edit jolteonLoop".into());
                }
                asset.clip_extras.insert(clip, extras);
            }
            Edit::SetCurve {
                clip,
                bone,
                path,
                curve,
            } => {
                let bone = bone.resolve(asset)?;
                curve.validate(path)?;
                crate::animation::track_mut(asset, clip, bone)?
                    .curves
                    .insert(path, curve);
            }
            Edit::MoveKey {
                clip,
                bone,
                path,
                time,
                to,
            } => {
                let bone = bone.resolve(asset)?;
                animation::edit_time(asset, &clip, bone, path, time, Some(to))?
            }
            Edit::DeleteKey {
                clip,
                bone,
                path,
                time,
            } => {
                let bone = bone.resolve(asset)?;
                animation::edit_time(asset, &clip, bone, path, time, None)?
            }
            Edit::TrimClip { clip, start, end } => {
                crate::animation::trim(asset, &clip, start, end)?
            }
            Edit::LoopClip { clip, enabled } => {
                if !asset.clips.contains_key(&clip) {
                    return Err("unknown clip".into());
                }
                if enabled {
                    asset.looping.insert(clip);
                } else {
                    asset.looping.remove(&clip);
                }
            }
        }
        if !local_validation || i + 1 == count {
            asset.validate()?;
        }
    }
    Ok(changes)
}
fn prune_seams(m: &mut Mesh) {
    let edges = m.edges();
    m.seams.retain(|e| edges.contains_key(e));
}
fn check_ch(m: &Mesh, ch: usize) -> Result<()> {
    if ch >= m.channels() {
        Err(format!("{} has no UV channel {ch}", m.name))
    } else {
        Ok(())
    }
}

fn collision_box(m: &Mesh, name: String) -> Result<Mesh> {
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for f in m.faces.values() {
        for &v in &f.vertices {
            lo = lo.min(m.positions[v]);
            hi = hi.max(m.positions[v]);
        }
    }
    if (hi - lo).min_element() <= 0. {
        return Err("box collision needs nonzero extents on all axes".into());
    }
    let positions = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        })
        .collect();
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, v)| {
        (
            format!("side{i}"),
            Face {
                vertices: v.to_vec(),
                material: 0,
                uv: vec![],
                normals: vec![],
            },
        )
    })
    .collect();
    Ok(Mesh {
        name,
        positions,
        faces,
        seams: BTreeSet::new(),
        weights: vec![],
        inverse_binds: vec![],
    })
}

fn simplify(mesh: &Mesh, budget: usize) -> Result<Mesh> {
    let total = mesh.tri_count();
    if budget == 0 {
        return Err("triangle budget must be positive".into());
    }
    if total <= budget {
        return Ok(mesh.clone());
    }
    let mut out = mesh.clone();
    out.faces.clear();
    out.seams.clear();
    let slots: BTreeSet<_> = mesh.faces.values().map(|f| f.material).collect();
    if budget < slots.len() {
        return Err("triangle budget below material count".into());
    }
    let groups = uv::islands(mesh, &mesh.faces.keys().cloned().collect(), None);
    let charts: BTreeMap<_, _> = groups
        .into_iter()
        .enumerate()
        .flat_map(|(i, group)| group.into_iter().map(move |id| (id, i)))
        .collect();
    let mut remaining = budget;
    let mut left_total = total;
    let nslots = slots.len();
    for (ordinal, slot) in slots.into_iter().enumerate() {
        let mut map = BTreeMap::new();
        let (mut corners, mut positions, mut indices) = (vec![], vec![], vec![]);
        for (id, f) in mesh.faces.iter().filter(|(_, f)| f.material == slot) {
            for t in f.triangles(&mesh.positions)? {
                for c in t {
                    let v = f.vertices[c];
                    let coords: Vec<_> =
                        f.uv.iter()
                            .flat_map(|ch| ch[c].to_array().map(f32::to_bits))
                            .collect();
                    let n = f
                        .normals
                        .get(c)
                        .copied()
                        .map(|n| n.to_array().map(f32::to_bits));
                    let i = *map.entry((v, charts[id], coords, n)).or_insert_with(|| {
                        let i = corners.len() as u32;
                        corners.push((f, c));
                        positions.push(mesh.positions[v].to_array());
                        i
                    });
                    indices.push(i);
                }
            }
        }
        let count = indices.len() / 3;
        let target = (remaining * count / left_total)
            .max(1)
            .min(remaining - (nslots - ordinal - 1))
            .min(count);
        remaining -= target;
        left_total -= count;
        let mut dst = vec![0; indices.len()];
        let len = meshopt_rs::simplify::simplify(&mut dst, &indices, &positions, target * 3, 1.);
        if len == 0 || len / 3 > target {
            return Err(format!("{} slot {slot} reached {} triangles, requested {target}; choose a larger budget or edit topology",mesh.name,len/3));
        }
        for (i, t) in dst[..len].as_chunks::<3>().0.iter().enumerate() {
            let c = [
                corners[t[0] as usize],
                corners[t[1] as usize],
                corners[t[2] as usize],
            ];
            let f = Face {
                vertices: c.map(|(f, j)| f.vertices[j]).to_vec(),
                uv: (0..mesh.channels())
                    .map(|ch| c.map(|(f, j)| f.uv[ch][j]).to_vec())
                    .collect(),
                material: slot,
                normals: if c.iter().all(|(f, _)| !f.normals.is_empty()) {
                    c.map(|(f, j)| f.normals[j]).to_vec()
                } else {
                    vec![]
                },
            };
            out.faces.insert(format!("s{slot}_f{i}"), f);
        }
    }
    let edges = out.edges();
    out.seams = mesh
        .seams
        .iter()
        .filter(|e| edges.contains_key(*e))
        .copied()
        .collect();
    Ok(out)
}
