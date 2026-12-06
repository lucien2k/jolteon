use crate::{audit_geometry, glb, lint, model::*};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn content<T: serde::Serialize>(value: &T) -> Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    Ok(hash(&bytes))
}
fn hash(bytes: &[u8]) -> String {
    format!("{:016x}", jolteon_ir::fnv1a_64(bytes))
}
fn changes(left: &BTreeMap<String, String>, right: &BTreeMap<String, String>) -> Value {
    let mut entries = BTreeMap::new();
    for key in left.keys().chain(right.keys()).collect::<BTreeSet<_>>() {
        if left.get(key) != right.get(key) {
            entries.insert(key, json!({"before":left.get(key),"after":right.get(key)}));
        }
    }
    json!(entries)
}
pub fn diff(left: &Asset, ld: &ResourceDir, right: &Asset, rd: &ResourceDir) -> Result<Value> {
    let mut meshes = BTreeMap::new();
    let mut weights = BTreeMap::new();
    let names: BTreeSet<_> = left
        .meshes
        .iter()
        .chain(&right.meshes)
        .map(|m| &m.name)
        .collect();
    for name in names {
        let l = left.meshes.iter().find(|m| &m.name == name);
        let r = right.meshes.iter().find(|m| &m.name == name);
        let stats = |m: &Mesh| json!({"vertices":m.positions.len(),"triangles":m.tri_count(),"bounds":lint::bounds(m.positions.iter().copied())});
        if let (Some(l), Some(r)) = (l, r) {
            let changed = (0..l.weights.len().max(r.weights.len()))
                .filter(|&i| l.weights.get(i) != r.weights.get(i))
                .count();
            if changed > 0 {
                weights.insert(name, changed);
            }
            if l.positions == r.positions
                && l.faces == r.faces
                && l.morphs == r.morphs
                && l.morph_defaults == r.morph_defaults
                && l.seams == r.seams
            {
                continue;
            }
            let topology = l.positions.len() == r.positions.len()
                && l.faces.len() == r.faces.len()
                && l.faces
                    .iter()
                    .all(|(id, f)| r.faces.get(id).is_some_and(|g| g.vertices == f.vertices));
            let distance = if topology {
                l.positions
                    .iter()
                    .zip(&r.positions)
                    .map(|(a, b)| a.distance(*b))
                    .fold(0., f32::max)
            } else {
                audit_geometry::surface_distance(l, r)?
            };
            meshes.insert(name,json!({"before":stats(l),"after":stats(r),"topology_matches":topology,"distance_method":if topology{"vertex"}else{"sampled_surface"},"max_distance_m":distance}));
        } else {
            meshes.insert(name, json!({"before":l.map(stats),"after":r.map(stats)}));
        }
    }
    let mats = |a: &Asset| {
        a.materials
            .iter()
            .map(|m| Ok((m.name.clone(), content(m)?)))
            .collect::<Result<BTreeMap<_, _>>>()
    };
    let images = |a: &Asset, d: &ResourceDir| -> Result<BTreeMap<_, _>> {
        a.images
            .keys()
            .chain(
                a.materials
                    .iter()
                    .flat_map(|m| m.textures.values().map(|b| &b.path)),
            )
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|p| {
                Ok((
                    p.clone(),
                    hash(&glb::texture(a, d, p).map_err(|e| format!("{p}: {e}"))?),
                ))
            })
            .collect()
    };
    let bones = |a: &Asset| {
        a.bones
            .iter()
            .map(|b| {
                Ok((
                    b.name.clone(),
                    content(&(
                        b.parent.map(|i| &a.bones[i].name),
                        b.translation,
                        b.rotation,
                        b.scale,
                    ))?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()
    };
    let clips = |a: &Asset| {
        a.clips
            .iter()
            .map(|(n, t)| {
                Ok((
                    n.clone(),
                    content(&(t, a.morph_tracks.get(n), a.clip_extras.get(n), a.looping.contains(n)))?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()
    };
    Ok(
        json!({"meshes":meshes,"changed_weight_vertices":weights,"materials":changes(&mats(left)?,&mats(right)?),
        "images":changes(&images(left,ld)?,&images(right,rd)?),"joints":changes(&bones(left)?,&bones(right)?),"clips":changes(&clips(left)?,&clips(right)?)}),
    )
}
