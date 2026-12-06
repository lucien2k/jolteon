//! Replace rig data on the original draw vertices, preserving the reference's surface buffers.
use crate::{glb, import, model::*};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct Mapping {
    pub bone_nodes: Vec<usize>,
    pub meshes: Vec<MeshMapping>,
}

pub(crate) struct MeshMapping {
    pub node: usize,
    pub mesh: usize,
    /// One entry per draw vertex for each original primitive, including unused vertices.
    pub vertices: Vec<Vec<usize>>,
}

fn check_surface(asset: &Asset, original: &Asset) -> Result<()> {
    if asset.pivot != original.pivot
        || asset.materials != original.materials
        || asset.images != original.images
        || asset.meshes.len() != original.meshes.len()
    {
        return Err(
            "rig export requires the original pivot, materials, images and mesh set".into(),
        );
    }
    for (m, old) in asset.meshes.iter().zip(&original.meshes) {
        if m.name != old.name
            || m.positions != old.positions
            || m.faces != old.faces
            || m.seams != old.seams
            || m.weights.is_empty() != old.weights.is_empty()
        {
            return Err(format!(
                "rig export requires unchanged surface and skin association on {}",
                old.name
            ));
        }
    }
    Ok(())
}

fn joint_nodes(
    asset: &Asset,
    original: &Asset,
    mapping: &Mapping,
    doc: &mut Value,
) -> Result<Vec<usize>> {
    let original_nodes: BTreeMap<_, _> = original
        .bones
        .iter()
        .zip(&mapping.bone_nodes)
        .map(|(b, &i)| (b.name.as_str(), i))
        .collect();
    let old_ids: BTreeSet<_> = mapping.bone_nodes.iter().copied().collect();
    let kept = asset
        .bones
        .iter()
        .filter(|b| original_nodes.contains_key(b.name.as_str()))
        .count();
    if kept != old_ids.len() {
        return Err("rig export requires all reference joints to retain their names".into());
    }
    let detach = |list: &mut Vec<Value>| {
        list.retain(|idx| {
            !idx.as_u64()
                .is_some_and(|v| old_ids.contains(&(v as usize)))
        });
    };
    let nodes = doc["nodes"]
        .as_array_mut()
        .ok_or("missing reference nodes")?;
    for n in nodes.iter_mut() {
        if let Some(children) = n.get_mut("children").and_then(Value::as_array_mut) {
            detach(children);
            if children.is_empty() {
                n.as_object_mut().unwrap().remove("children");
            }
        }
    }
    let mut ids = Vec::with_capacity(asset.bones.len());
    for b in &asset.bones {
        let id = if let Some(&id) = original_nodes.get(b.name.as_str()) {
            id
        } else {
            nodes.push(json!({"name": b.name}));
            nodes.len() - 1
        };
        let node = &mut nodes[id];
        node.as_object_mut().unwrap().remove("matrix");
        node["translation"] = json!(b.translation);
        node["rotation"] = json!(b.rotation);
        node["scale"] = json!(b.scale);
        ids.push(id);
    }
    for (b, &id) in asset.bones.iter().zip(&ids) {
        if let Some(parent) = b.parent {
            nodes[ids[parent]]
                .as_object_mut()
                .unwrap()
                .entry("children")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .unwrap()
                .push(json!(id));
        }
    }
    let roots = doc["scenes"][0]["nodes"]
        .as_array_mut()
        .ok_or("missing scene roots")?;
    detach(roots);
    roots.extend(
        asset
            .bones
            .iter()
            .zip(&ids)
            .filter(|(b, _)| b.parent.is_none())
            .map(|(_, id)| json!(id)),
    );
    Ok(ids)
}

fn weights(
    buf: &mut glb::Buffer,
    mesh: &Mesh,
    raw: &[usize],
    slots: &BTreeMap<usize, u16>,
    prim: &mut Value,
) {
    let mut js = Vec::with_capacity(raw.len() * 4);
    let mut ws = Vec::with_capacity(raw.len() * 4);
    for &i in raw {
        let mut joints = [0; 4];
        let mut weights = [0.; 4];
        for (slot, (&joint, &weight)) in mesh.weights[i].iter().enumerate() {
            joints[slot] = slots[&joint];
            weights[slot] = weight;
        }
        js.extend(joints);
        ws.extend(weights);
    }
    prim["attributes"]["JOINTS_0"] = json!(buf.joints(&js));
    prim["attributes"]["WEIGHTS_0"] = json!(buf.floats(&ws, "VEC4", 4, false));
}

pub fn export(asset: &Asset, reference: &[u8], dir: &ResourceDir, name: &str) -> Result<Vec<u8>> {
    let raw = gltf::binary::Glb::from_slice(reference).map_err(|e| e.to_string())?;
    let mut doc: Value = serde_json::from_slice(&raw.json).map_err(|e| e.to_string())?;
    let bin = raw
        .bin
        .ok_or("rig export requires a GLB with an embedded buffer")?;
    if doc["buffers"].as_array().is_none_or(|v| v.len() != 1)
        || doc["buffers"][0].get("uri").is_some()
        || doc["images"]
            .as_array()
            .is_some_and(|v| v.iter().any(|im| im.get("uri").is_some()))
        || doc["scenes"].as_array().is_none_or(|v| v.len() != 1)
    {
        return Err("rig export requires one scene with embedded buffers and images".into());
    }
    let mut map = Mapping::default();
    let mut diagnostics = Vec::new();
    let original = import::import_mapped(reference, dir, name, &mut diagnostics, Some(&mut map))?;
    if diagnostics.iter().any(|w| {
        matches!(
            w["code"].as_str(),
            Some("unsupported_animation_channel" | "unsupported_animation_values" | "dropped_clip")
        )
    }) {
        return Err("rig export cannot replace unsupported reference animation channels".into());
    }
    check_surface(asset, &original)?;
    let original_bones: BTreeSet<_> = original.bones.iter().map(|b| b.name.as_str()).collect();
    let ids = joint_nodes(asset, &original, &map, &mut doc)?;
    let by_node: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &node)| (node, i)).collect();
    let mut buf = glb::Buffer {
        bytes: bin.into_owned(),
        views: doc["bufferViews"]
            .as_array_mut()
            .ok_or("missing reference buffer views")?
            .split_off(0),
        accessors: doc["accessors"]
            .as_array_mut()
            .ok_or("missing reference accessors")?
            .split_off(0),
    };
    let skin_table = doc["skins"]
        .as_array()
        .ok_or("rig export requires a skinned mesh")?;
    let mut skins = skin_table.clone();
    let mut revised_skins = BTreeSet::new();
    let mut instance_counts = BTreeMap::new();
    for n in doc["nodes"].as_array().unwrap() {
        if let Some(i) = n["mesh"].as_u64() {
            *instance_counts.entry(i as usize).or_insert(0) += 1;
        }
    }
    for (m, source) in asset.meshes.iter().zip(&map.meshes) {
        if m.weights.is_empty() {
            continue;
        }
        if instance_counts.get(&source.mesh) != Some(&1) {
            return Err("rig export requires a distinct mesh for each skinned instance".into());
        }
        let old_skin = doc["nodes"][source.node]["skin"]
            .as_u64()
            .ok_or("missing skin")? as usize;
        let mut skin = doc["skins"][old_skin].clone();
        // Keep original joint slots stable even when import folded helpers or reordered bones.
        let mut palette = skin["joints"]
            .as_array()
            .ok_or("missing reference joint palette")?
            .iter()
            .map(|node| {
                by_node
                    .get(&(node.as_u64().ok_or("invalid joint")? as usize))
                    .copied()
                    .ok_or("missing reference joint")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let existing: BTreeSet<_> = palette.iter().copied().collect();
        let used: BTreeSet<_> = m.weights.iter().flat_map(|w| w.keys().copied()).collect();
        palette.extend(asset.bones.iter().enumerate().filter_map(|(i, b)| {
            (!existing.contains(&i)
                && (!original_bones.contains(b.name.as_str()) || used.contains(&i)))
            .then_some(i)
        }));
        let slots: BTreeMap<_, _> = palette
            .iter()
            .enumerate()
            .map(|(slot, &i)| (i, slot as u16))
            .collect();
        for (i, raw) in source.vertices.iter().enumerate() {
            let prim = &mut doc["meshes"][source.mesh]["primitives"][i];
            if prim["attributes"].as_object().unwrap().keys().any(|k| {
                (k.starts_with("JOINTS_") && k != "JOINTS_0")
                    || (k.starts_with("WEIGHTS_") && k != "WEIGHTS_0")
            }) {
                return Err(
                    "rig export cannot rewrite more than four influences per vertex".into(),
                );
            }
            weights(&mut buf, m, raw, &slots, prim);
        }
        let inverse = if m.inverse_binds.is_empty() {
            asset
                .bind_matrices()
                .iter()
                .map(|mat| mat.inverse())
                .collect()
        } else {
            m.inverse_binds.clone()
        };
        let flat = palette
            .iter()
            .flat_map(|&i| inverse[i].to_cols_array())
            .collect::<Vec<_>>();
        skin.as_object_mut().unwrap().remove("skeleton");
        skin["joints"] = json!(palette.iter().map(|&i| ids[i]).collect::<Vec<_>>());
        skin["inverseBindMatrices"] = json!(buf.floats(&flat, "MAT4", 16, false));
        if revised_skins.insert(old_skin) {
            skins[old_skin] = skin;
        } else {
            doc["nodes"][source.node]["skin"] = json!(skins.len());
            skins.push(skin);
        }
    }
    if revised_skins.is_empty() {
        return Err("rig export requires a skinned mesh".into());
    }
    let animations = glb::animations(asset, &ids, &mut buf);
    if animations.is_empty() {
        doc.as_object_mut().unwrap().remove("animations");
    } else {
        doc["animations"] = json!(animations);
    }
    doc["skins"] = json!(skins);
    doc["bufferViews"] = Value::Array(buf.views);
    doc["accessors"] = Value::Array(buf.accessors);
    doc["buffers"][0]["byteLength"] = json!(buf.bytes.len());
    glb::encode(&doc, buf.bytes)
}
