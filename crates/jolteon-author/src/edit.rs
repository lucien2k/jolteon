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
    Select { name: String, select: crate::geometry::Selector },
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
    SetMorphCurve {
        clip: String,
        curve: MorphWeightTrack,
    },
    DeleteMorphCurve { clip: String },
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
    #[serde(untagged)]
    Attributes(crate::attributes::Operation),
    #[serde(untagged)]
    Geometry(crate::geometry::Operation),
    #[serde(untagged)]
    Solve(crate::solve::Operation),
}
fn one() -> Vec2 {
    Vec2::ONE
}

#[cfg(test)]
pub fn apply(asset: &mut Asset, mesh_name: &str, ops: Vec<Edit>) -> Result<Vec<Value>> {
    apply_scoped(asset,mesh_name,ops,None)
}
enum Check { Local, Mesh, Metadata, Asset }

pub fn apply_scoped(asset: &mut Asset, mesh_name: &str, ops: Vec<Edit>, input:Option<&jolteon_io::Dir>) -> Result<Vec<Value>> {
    asset
        .meshes
        .iter()
        .position(|m| m.name == mesh_name)
        .ok_or("unknown mesh")?;
    let mut changes = Vec::new();
    let mut selections = BTreeMap::new();
    let count = ops.len();
    for (i, op) in ops.into_iter().enumerate() {
        let result = (|| -> Result<()> {
        let index = asset.meshes.iter().position(|m| m.name == mesh_name).ok_or("unknown mesh")?;
        // Mesh edits cannot affect other meshes. Rig, topology and geometry
        // jobs spanning multiple objects still validate their cross-references.
        let check = match &op {
            Edit::Select { .. } | Edit::Weight { .. } | Edit::SetCurve { .. }
            | Edit::Vertex { .. } => Check::Local,
            Edit::Face { .. } if asset.meshes[index].morphs.is_empty() => Check::Local,
            Edit::Face { .. } | Edit::DeleteFace { .. } | Edit::Move { .. }
            | Edit::SplitEdge { .. } | Edit::Extrude { .. } | Edit::AverageIslandScale { .. }
            | Edit::Seam { .. } | Edit::AddChannel { .. } | Edit::RemoveChannel { .. }
            | Edit::SetUv { .. } | Edit::Assign { .. } | Edit::Normals { .. }
            | Edit::Unwrap { .. } | Edit::Island { .. } | Edit::Pack { .. }
            | Edit::Density { .. } | Edit::Simplify { .. } | Edit::Bind { .. }
            | Edit::SetInverseBind { .. } => Check::Mesh,
            Edit::Pivot { .. } | Edit::Material { .. } | Edit::DeleteClip { .. }
            | Edit::DuplicateClip { .. } | Edit::PatchComponent { .. } | Edit::Key { .. }
            | Edit::MoveKey { .. } | Edit::DeleteKey { .. } | Edit::TrimClip { .. }
            | Edit::LoopClip { .. } | Edit::SetClipExtras { .. } => Check::Metadata,
            _ => Check::Asset,
        };
        let m = &mut asset.meshes[index];
        match op {
            Edit::Select { name, select } => {
                if name.is_empty() || selections.contains_key(&name){return Err("selection name is empty or already exists".into());}
                select.resolve(m,&selections)?;
                selections.insert(name,select);
            }
            Edit::Attributes(op) => changes.push(op.apply(asset,index,&selections,input)?),
            Edit::Solve(op) => changes.push(op.apply(asset)?),
            Edit::Geometry(op) => changes.push(op.apply(asset,index,&selections)?),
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
                let template = m.faces.values().next().unwrap();
                let single = m.faces.len() == 1 && m.faces.contains_key(&id);
                m.validate_face(&id, &face, asset.materials.len(), if single { face.uv.len() } else { template.uv.len() }, if single { face.colors.len() } else { template.colors.len() })?;
                // A replaced face can drop edges that carried seams.
                for target in m.morphs.values_mut(){target.normals.remove(&id);}
                if m.faces.insert(id, face).is_some() {
                    prune_seams(m);
                }
            }
            Edit::DeleteFace { id } => {
                m.faces.remove(&id).ok_or("unknown face")?;
                for target in m.morphs.values_mut(){target.normals.remove(&id);}
                prune_seams(m);
            }
            Edit::Vertex { position } => {
                if !position.is_finite() { return Err("invalid vertex position".into()); }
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
                for tracks in asset.morph_tracks.values_mut() {
                    if let Some(track) = tracks.get(mesh_name).cloned() {
                        tracks.insert(name.clone(), track);
                    }
                }
                lod.name = name;
                asset.meshes.push(lod)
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
                asset.morph_tracks.remove(&clip);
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
                if let Some(curves) = asset.morph_tracks.get(&source).cloned() {
                    asset.morph_tracks.insert(clip.clone(), curves);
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
            Edit::SetMorphCurve { clip, curve } => {
                asset.clips.entry(clip.clone()).or_default();
                asset.morph_tracks.entry(clip.clone()).or_default().insert(mesh_name.into(), curve);
                changes.push(json!({"op":"set_morph_curve","clip":clip,"mesh":mesh_name}));
            }
            Edit::DeleteMorphCurve { clip } => {
                let tracks = asset.morph_tracks.get_mut(&clip).ok_or("unknown morph curve")?;
                tracks.remove(mesh_name).ok_or("unknown morph curve on mesh")?;
                if tracks.is_empty() {
                    asset.morph_tracks.remove(&clip);
                    if asset.clips[&clip].is_empty() {
                        asset.clips.remove(&clip);
                        asset.clip_extras.remove(&clip);
                        asset.looping.remove(&clip);
                    }
                }
                changes.push(json!({"op":"delete_morph_curve","clip":clip,"mesh":mesh_name}));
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
        match if i + 1 == count { Check::Asset } else { check } {
            Check::Local => (),
            Check::Mesh => asset.validate_mesh(&asset.meshes[index])?,
            Check::Metadata => asset.validate_metadata()?,
            Check::Asset => asset.validate()?,
        }
        Ok(())
        })();
        result.map_err(|e| format!("operation {} (index {i}): {e}", i + 1))?;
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

pub(crate) fn collision_box(m: &Mesh, name: String) -> Result<Mesh> {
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
                colors: vec![],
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
        ..Mesh::default()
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
    for morph in out.morphs.values_mut(){morph.normals.clear();}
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
    let mut prepared = Vec::new();
    let mut minimum_total = 0;
    for slot in slots {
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
                    let colors:Vec<_>=f.colors.iter().map(|ch|ch[c].to_array().map(f32::to_bits)).collect();
                    let deltas:Vec<_>=mesh.morphs.values().map(|target|target.normals.get(id).map_or(Vec3::ZERO,|a|a[c]).to_array().map(f32::to_bits)).collect();
                    let i = *map.entry((v, charts[id], coords, n, colors, deltas)).or_insert_with(|| {
                        let i = corners.len() as u32;
                        corners.push((f,c,id));
                        positions.push(mesh.positions[v].to_array());
                        i
                    });
                    indices.push(i);
                }
            }
        }
        // Material boundaries and disconnected cards can prevent collapses. Reserve each
        // slot's attainable floor before distributing the remaining global triangle budget.
        let mut dst = vec![0; indices.len()];
        let minimum = (meshopt_rs::simplify::simplify(&mut dst, &indices, &positions, 3, 1.) / 3).max(1);
        minimum_total += minimum;
        prepared.push((slot, corners, positions, indices, dst, minimum));
    }
    if minimum_total > budget {
        return Err(format!("{} reached {minimum_total} triangles, requested {budget}; choose a larger budget or edit topology",mesh.name));
    }
    let mut additional = budget - minimum_total;
    let mut available = total - minimum_total;
    for (slot, corners, positions, indices, mut dst, minimum) in prepared {
        let capacity = indices.len() / 3 - minimum;
        let extra = if available == 0 { 0 } else { additional * capacity / available };
        let target = minimum + extra;
        let len = meshopt_rs::simplify::simplify(&mut dst, &indices, &positions, target * 3, 1.);
        if len == 0 || len / 3 > target {
            return Err(format!("{} slot {slot} reached {} triangles, requested {target}; choose a larger budget or edit topology",mesh.name,len/3));
        }
        additional -= extra;
        available -= capacity;
        for (i, t) in dst[..len].as_chunks::<3>().0.iter().enumerate() {
            let c = [
                corners[t[0] as usize],
                corners[t[1] as usize],
                corners[t[2] as usize],
            ];
            let f = Face {
                vertices: c.map(|(f, j, _)| f.vertices[j]).to_vec(),
                uv: (0..mesh.channels())
                    .map(|ch| c.map(|(f, j, _)| f.uv[ch][j]).to_vec())
                    .collect(),
                material: slot,
                colors: (0..c[0].0.colors.len()).map(|ch| c.map(|(f,j,_)| f.colors[ch][j]).to_vec()).collect(),
                normals: if c.iter().all(|(f, _, _)| !f.normals.is_empty()) {
                    c.map(|(f, j, _)| f.normals[j]).to_vec()
                } else {
                    vec![]
                },
            };
            let id=format!("s{slot}_f{i}");
            for (name,morph) in &mesh.morphs{
                let ds=c.map(|(_,j,id)|morph.normals.get(id).map_or(Vec3::ZERO,|ns|ns[j]));
                if ds.iter().any(|v|*v!=Vec3::ZERO){out.morphs.get_mut(name).unwrap().normals.insert(id.clone(), ds.to_vec());}
            }
            out.faces.insert(id, f);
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
