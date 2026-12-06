use crate::animation::{Interpolation, Property};
use crate::model::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{Mat4, Vec3};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct Buffer {
    pub(crate) bytes: Vec<u8>,
    pub(crate) views: Vec<Value>,
    pub(crate) accessors: Vec<Value>,
}
impl Buffer {
    pub(crate) fn view(&mut self, bytes: &[u8]) -> usize {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0)
        }
        let i = self.views.len();
        self.views
            .push(json!({"buffer":0,"byteOffset":self.bytes.len(),"byteLength":bytes.len()}));
        self.bytes.extend(bytes);
        i
    }
    pub(crate) fn floats(
        &mut self,
        values: &[f32],
        kind: &str,
        width: usize,
        bounds: bool,
    ) -> usize {
        let v = self.view(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mut item =
            json!({"bufferView":v,"componentType":5126,"count":values.len()/width,"type":kind});
        if bounds {
            let range = |i, reduce: fn(f32, f32) -> f32| {
                values
                    .iter()
                    .copied()
                    .skip(i)
                    .step_by(width)
                    .reduce(reduce)
                    .unwrap()
            };
            item["min"] = json!((0..width).map(|i| range(i, f32::min)).collect::<Vec<_>>());
            item["max"] = json!((0..width).map(|i| range(i, f32::max)).collect::<Vec<_>>());
        }
        self.accessors.push(item);
        self.accessors.len() - 1
    }
    pub(crate) fn joints(&mut self, values: &[u16]) -> usize {
        let v = self.view(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        self.accessors.push(
            json!({"bufferView":v,"componentType":5123,"count":values.len()/4,"type":"VEC4"}),
        );
        self.accessors.len() - 1
    }
}

pub fn texture(asset: &Asset, dir: &ResourceDir, path: &str) -> std::io::Result<Vec<u8>> {
    match asset.images.get(path) {
        Some(data) => STANDARD.decode(data).map_err(std::io::Error::other),
        None => dir.read(path),
    }
}

/// Native texture roles and their glTF material locations. Export and the
/// missing-UV fallback both use this table, so every exported role is checked.
const TEXTURE_ROLES: [(&str, &str); 5] = [
    ("color", "/pbrMetallicRoughness/baseColorTexture"),
    ("metallic_roughness", "/pbrMetallicRoughness/metallicRoughnessTexture"),
    ("normal", "/normalTexture"),
    ("occlusion", "/occlusionTexture"),
    ("emissive", "/emissiveTexture"),
];

pub fn export(asset: &Asset, dir: &ResourceDir, warnings: &mut Vec<Value>) -> Result<Vec<u8>> {
    let mut buf = Buffer::default();
    let (mut materials, mut images, mut textures) = (Vec::new(), Vec::new(), Vec::new());
    let mut known = BTreeMap::new();
    let mut variants = BTreeMap::new();
    for (slot, mat) in asset.materials.iter().enumerate() {
        let mut material = json!({"name":mat.name,"doubleSided":mat.two_sided,"alphaMode":if mat.masked{"MASK"}else{"OPAQUE"},
            "pbrMetallicRoughness":{"baseColorFactor":mat.color,"roughnessFactor":mat.roughness,"metallicFactor":mat.metallic}});
        if mat.emissive != [0.; 3] {
            let strength=mat.emissive.into_iter().fold(1.,f32::max);
            material["emissiveFactor"]=json!(mat.emissive.map(|v|v/strength));
            if strength>1.{material["extensions"]["KHR_materials_emissive_strength"]=json!({"emissiveStrength":strength});}
        }
        for (role, b) in &mat.textures {
            let affected: Vec<_> = asset
                .meshes
                .iter()
                .filter(|m| {
                    !jolteon_cpu::loaders::is_collision_hull_name(&m.name)
                        && m.faces.values().any(|f| f.material == slot)
                })
                .collect();
            if affected.is_empty() {
                continue;
            }

            for m in affected {
                if b.channel >= m.channels() {
                    warnings.push(json!({"code":"missing_uv_channel","mesh":m.name,"slot":mat.name,"texture":b.path,"channel":b.channel}));
                }
            }

            let Some(&(_, location)) = TEXTURE_ROLES.iter().find(|(r, _)| r == role) else {
                warnings.push(
                    json!({"code":"unsupported_material_input","slot":mat.name,"input":role}),
                );
                continue;
            };
            let tex = if let Some(&i) = known.get(&b.path) {
                i
            } else {
                let bytes = match texture(asset, dir, &b.path) {
                    Ok(v) => v,
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        return Err(format!("{} / {}: {e}", mat.name, b.path))
                    }
                    Err(e) => {
                        warnings.push(json!({"code":"unreadable_texture","slot":mat.name,"texture":b.path,"message":e.to_string()}));
                        continue;
                    }
                };
                let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    "image/png"
                } else if bytes.starts_with(&[255, 216, 255]) {
                    "image/jpeg"
                } else {
                    warnings.push(
                        json!({"code":"unsupported_texture","slot":mat.name,"texture":b.path}),
                    );
                    continue;
                };
                let i = images.len();
                images.push(json!({"name":b.path,"bufferView":buf.view(&bytes),"mimeType":mime}));
                textures.push(json!({"source":i}));
                known.insert(b.path.clone(), i);
                i
            };
            let (parent, key) = location.rsplit_once('/').unwrap();
            material.pointer_mut(parent).unwrap()[key] = json!({"index":tex,"texCoord":b.channel});
        }
        materials.push(material);
    }
    let (mut nodes, mut meshes, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    let mut skins = Vec::new();
    for m in &asset.meshes {
        let mut prims = Vec::new();
        let mut unreferenced=std::collections::BTreeSet::new();
        if !m.morphs.is_empty(){
            unreferenced.extend(0..m.positions.len());
            for f in m.faces.values(){for v in &f.vertices{unreferenced.remove(v);}}
        }
        for slot in 0..asset.materials.len() {
            let (mut pos, mut normals, mut uvs) =
                (Vec::new(), Vec::new(), vec![Vec::new(); m.channels()]);
            let (mut joints, mut weights) = (Vec::new(), Vec::new());
            let mut vertices = BTreeMap::new();
            let mut indices = Vec::new();
            let normal_uv = asset.materials[slot]
                .textures
                .get("normal")
                .map(|b| b.channel);
            let surface = crate::tangent::Surface::new(m, slot, normal_uv)?;
            let mut tangents = vec![];
            let mut colors = vec![Vec::new();m.faces.values().next().map_or(0,|f| f.colors.len())];
            let mut targets = vec![(Vec::new(),Vec::new());m.morphs.len()];
            for (i, &(f, t)) in surface.triangles.iter().enumerate() {
                let normal = f.normal(&m.positions);
                for (j, c) in t.into_iter().enumerate() {
                    let tangent = surface.tangents.get(i).map(|ts| ts[j].to_array());
                    let v = f.vertices[c];
                    let n = f.normals.get(c).copied().unwrap_or(normal);
                    let deltas: Vec<_> = m.morphs.values().map(|morph| morph.normals.get(surface.face_ids[i]).map_or(Vec3::ZERO, |ns| ns[c])).collect();
                    let key = (
                        deltas.iter().map(|n| n.to_array().map(f32::to_bits)).collect::<Vec<_>>(),
                        f.colors.iter().map(|ch| ch[c].to_array().map(f32::to_bits)).collect::<Vec<_>>(),
                        v,
                        n.to_array().map(f32::to_bits),
                        tangent.map(|v| v.map(f32::to_bits)),
                        f.uv.iter()
                            .map(|u| u[c].to_array().map(f32::to_bits))
                            .collect::<Vec<_>>(),
                    );
                    let next = u32::try_from(vertices.len()).map_err(|_| "too many vertices")?;
                    if let Some(&index) = vertices.get(&key) {
                        indices.push(index);
                        continue;
                    }
                    vertices.insert(key, next);
                    indices.push(next);
                    if let Some(t) = tangent {
                        tangents.extend(t);
                    }
                    for (dst, ch) in colors.iter_mut().zip(&f.colors) { dst.extend(ch[c].to_array()); }
                    for (((dp,dn),morph),delta) in targets.iter_mut().zip(m.morphs.values()).zip(deltas) {
                        dp.extend(morph.positions.get(&v).copied().unwrap_or_default().to_array());
                        if !morph.normals.is_empty() { dn.extend(delta.to_array()); }
                    }
                    pos.extend((m.positions[v] - asset.pivot).to_array());
                    normals.extend(n.to_array());
                    for (ch, coords) in uvs.iter_mut().enumerate() {
                        coords.extend(f.uv[ch][c].to_array())
                    }
                    if let Some(w) = m.weights.get(v) {
                        let mut js = [0u16; 4];
                        let mut ws = [0.; 4];
                        for (i, (&b, &value)) in w.iter().enumerate() {
                            js[i] = b as u16;
                            ws[i] = value
                        }
                        joints.extend(js);
                        weights.extend(ws);
                    }
                }
            }
            if pos.is_empty() {
                continue;
            }
            // Morph targets may differ on control vertices that are currently outside the draw indices.
            for v in std::mem::take(&mut unreferenced) {
                pos.extend((m.positions[v]-asset.pivot).to_array());
                normals.extend(Vec3::Y.to_array());
                if !tangents.is_empty(){tangents.extend([1.,0.,0.,1.]);}
                for uv in &mut uvs{uv.extend([0.,0.]);}
                for color in &mut colors{color.extend([1.;4]);}
                for ((dp,dn),target) in targets.iter_mut().zip(m.morphs.values()){
                    dp.extend(target.positions.get(&v).copied().unwrap_or_default().to_array());
                    if !target.normals.is_empty(){dn.extend([0.;3]);}
                }
                if let Some(w)=m.weights.get(v){
                    let(mut js,mut ws)=([0u16;4],[0.;4]);
                    for (j,(&b,&val)) in w.iter().enumerate(){js[j]=b as u16;ws[j]=val;}
                    joints.extend(js);weights.extend(ws);
                }
            }
            let mut attrs = json!({"POSITION":buf.floats(&pos,"VEC3",3,true),"NORMAL":buf.floats(&normals,"VEC3",3,false)});
            if !tangents.is_empty() {
                attrs["TANGENT"] = json!(buf.floats(&tangents, "VEC4", 4, false));
            }
            for (ch, uv) in uvs.iter().enumerate() {
                attrs[format!("TEXCOORD_{ch}")] = json!(buf.floats(uv, "VEC2", 2, false))
            }
            for (ch,color) in colors.iter().enumerate() {
                attrs[format!("COLOR_{ch}")] = json!(buf.floats(color,"VEC4",4,false));
            }
            if !weights.is_empty() {
                attrs["JOINTS_0"] = json!(buf.joints(&joints));
                attrs["WEIGHTS_0"] = json!(buf.floats(&weights, "VEC4", 4, false))
            }
            let view = buf.view(
                &indices
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            for accessor in attrs.as_object().unwrap().values() {
                let view = buf.accessors[accessor.as_u64().unwrap() as usize]["bufferView"]
                    .as_u64()
                    .unwrap() as usize;
                buf.views[view]["target"] = json!(34962);
            }
            buf.views[view]["target"] = json!(34963);
            let index = buf.accessors.len();
            buf.accessors.push(json!({"bufferView":view,"count":indices.len(),"componentType":5125,"type":"SCALAR"}));
            let mut prim = json!({"attributes":attrs,"indices":index});
            if !targets.is_empty() {
                prim["targets"] = json!(targets.into_iter().map(|(dp,dn)| {
                    let mut target = json!({"POSITION":buf.floats(&dp,"VEC3",3,true)});
                    if !dn.is_empty() { target["NORMAL"] = json!(buf.floats(&dn,"VEC3",3,false)); }
                    target
                }).collect::<Vec<_>>());
            }
            if !jolteon_cpu::loaders::is_collision_hull_name(&m.name) {
                let missing = asset.materials[slot]
                    .textures
                    .values()
                    .any(|b| b.channel >= m.channels());
                let material = if !missing {
                    slot
                } else {
                    *variants.entry((slot, m.channels())).or_insert_with(|| {
                        let mut mat = materials[slot].clone();
                        for (_, path) in TEXTURE_ROLES {
                            if mat
                                .pointer(path)
                                .and_then(|i| i["texCoord"].as_u64())
                                .is_some_and(|ch| ch as usize >= m.channels())
                            {
                                let (parent, key) = path.rsplit_once('/').unwrap();
                                mat.pointer_mut(parent)
                                    .unwrap()
                                    .as_object_mut()
                                    .unwrap()
                                    .remove(key);
                            }
                        }
                        let id = materials.len();
                        materials.push(mat);
                        id
                    })
                };
                prim["material"] = json!(material);
            }
            prims.push(prim);
        }
        let mut node = json!({"name":m.name,"mesh":meshes.len()});
        if !m.weights.is_empty() {
            node["skin"] = json!(skins.len());
            let inverse: Vec<_> = if m.inverse_binds.is_empty() {
                asset.bind_matrices().iter().map(|m| m.inverse()).collect()
            } else {
                m.inverse_binds.clone()
            };
            let inv: Vec<_> = inverse
                .iter()
                .flat_map(|m| (*m * Mat4::from_translation(asset.pivot)).to_cols_array())
                .collect();
            let base = asset.meshes.len();
            skins.push(json!({"name":asset.name,"joints":(base..base+asset.bones.len()).collect::<Vec<_>>(),"inverseBindMatrices":buf.floats(&inv,"MAT4",16,false)}));
        }
        roots.push(nodes.len());
        nodes.push(node);
        let mut obj = json!({"name":m.name,"primitives":prims});
        if !m.morphs.is_empty() {
            obj["extras"] = json!({"targetNames":m.morphs.keys().collect::<Vec<_>>()});
            obj["weights"] = json!(m.morphs.keys().map(|n| m.morph_defaults.get(n).copied().unwrap_or_default()).collect::<Vec<_>>());
        }
        meshes.push(obj);
    }
    let base = nodes.len();
    if !asset.bones.is_empty() {
        let mut children = vec![Vec::new(); asset.bones.len()];
        for (i, b) in asset.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                children[p].push(base + i)
            } else {
                roots.push(base + i)
            }
        }
        for (i, b) in asset.bones.iter().enumerate() {
            let translation = b.translation
                - if b.parent.is_none() {
                    asset.pivot
                } else {
                    Vec3::ZERO
                };
            let mut n = json!({"name":b.name,"translation":translation,"rotation":b.rotation,"scale":b.scale});
            if !children[i].is_empty() {
                n["children"] = json!(children[i])
            }
            nodes.push(n);
        }
    }
    for (name,s) in &asset.sockets {
        let index = nodes.len();
        let translation = if let Some(parent) = &s.parent {
            let joint = asset.bones.iter().position(|b| &b.name == parent).ok_or("unknown socket joint")?;
            let children = nodes[base+joint].as_object_mut().unwrap().entry("children").or_insert_with(|| json!([]));
            children.as_array_mut().unwrap().push(json!(index));
            s.translation
        } else {
            roots.push(index);
            s.translation - asset.pivot
        };
        nodes.push(json!({"name":format!("SOCKET_{name}"),"extras":{"jolteonSocket":name},"translation":translation,"rotation":s.rotation,"scale":s.scale}));
    }
    let joint_nodes = (base..base + asset.bones.len()).collect::<Vec<_>>();
    let morph_nodes = asset.meshes.iter().enumerate().map(|(node, mesh)| {
        (mesh.name.clone(), (node, mesh.morphs.keys().cloned().collect()))
    }).collect();
    let animations = animations(asset, &joint_nodes, &morph_nodes, &mut buf)?;
    let mut doc = json!({"asset":{"version":"2.0","generator":"Jolteon"},"scene":0,"scenes":[{"nodes":roots}],"nodes":nodes,"meshes":meshes,"materials":materials,"buffers":[{"byteLength":buf.bytes.len()}],"bufferViews":buf.views,"accessors":buf.accessors});
    if asset.materials.iter().any(|m|m.emissive.iter().any(|&e|e>1.)){doc["extensionsUsed"]=json!(["KHR_materials_emissive_strength"]);}
    for (key, values) in [
        ("images", images),
        ("textures", textures),
        ("skins", skins),
        ("animations", animations),
    ] {
        if !values.is_empty() {
            doc[key] = json!(values)
        }
    }
    encode(&doc, buf.bytes)
}

pub(crate) type MorphNodes = BTreeMap<String, (usize, Vec<String>)>;

pub(crate) fn animations(
    asset: &Asset,
    node_ids: &[usize],
    morph_nodes: &MorphNodes,
    buf: &mut Buffer,
) -> Result<Vec<Value>> {
    let mut animations = Vec::new();
    for (name, tracks) in &asset.clips {
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        for track in tracks {
            for (&path, curve) in &track.curves {
                let times: Vec<_> = curve.keys.iter().map(|k| k.time).collect();
                let input = buf.floats(&times, "SCALAR", 1, true);
                let mut values = Vec::new();
                for k in &curve.keys {
                    if curve.interpolation == Interpolation::Cubic {
                        values.extend_from_slice(&k.incoming)
                    }
                    if path == Property::Translation && asset.bones[track.bone].parent.is_none() {
                        values.extend((Vec3::from_slice(&k.value) - asset.pivot).to_array());
                    } else {
                        values.extend_from_slice(&k.value)
                    }
                    if curve.interpolation == Interpolation::Cubic {
                        values.extend_from_slice(&k.outgoing)
                    }
                }
                let output = buf.floats(
                    &values,
                    if path == Property::Rotation {
                        "VEC4"
                    } else {
                        "VEC3"
                    },
                    path.width(),
                    false,
                );
                channels.push(
                    json!({"sampler":samplers.len(),"target":{"node":node_ids[track.bone],"path":path}}),
                );
                samplers.push(
                    json!({"input":input,"output":output,"interpolation":curve.interpolation}),
                );
            }
        }
        if let Some(by_mesh) = asset.morph_tracks.get(name) {
            for (mesh_name, track) in by_mesh {
                let (node, target_names) = morph_nodes
                    .get(mesh_name)
                    .ok_or_else(|| format!("{name}: unknown animated mesh {mesh_name}"))?;
                let mesh = asset
                    .meshes
                    .iter()
                    .find(|m| &m.name == mesh_name)
                    .ok_or("missing animated mesh")?;
                let mapping: Vec<_> = target_names
                    .iter()
                    .map(|target| {
                        (
                            track.targets.iter().position(|t| t == target),
                            mesh.morph_defaults.get(target).copied().unwrap_or_default(),
                        )
                    })
                    .collect();
                let times: Vec<_> = track.keys.iter().map(|k| k.time).collect();
                let input = buf.floats(&times, "SCALAR", 1, true);
                let mut values = Vec::new();
                for key in &track.keys {
                    if track.interpolation == Interpolation::Cubic {
                        values.extend(
                            mapping
                                .iter()
                                .map(|(index, _)| index.map_or(0., |i| key.incoming[i])),
                        );
                    }
                    values.extend(
                        mapping
                            .iter()
                            .map(|(index, default)| index.map_or(*default, |i| key.value[i])),
                    );
                    if track.interpolation == Interpolation::Cubic {
                        values.extend(
                            mapping
                                .iter()
                                .map(|(index, _)| index.map_or(0., |i| key.outgoing[i])),
                        );
                    }
                }
                let output = buf.floats(&values, "SCALAR", 1, false);
                channels.push(
                    json!({"sampler":samplers.len(),"target":{"node":node,"path":"weights"}}),
                );
                samplers.push(
                    json!({"input":input,"output":output,"interpolation":track.interpolation}),
                );
            }
        }
        let mut animation = json!({"name":name,"channels":channels,"samplers":samplers});
        if let Some(extras) = asset.clip_extras.get(name) {
            animation["extras"] = extras.clone();
        }
        if asset.looping.contains(name) || animation["extras"].get("jolteonLoop").is_some() {
            animation["extras"]["jolteonLoop"] = json!(asset.looping.contains(name));
        }
        animations.push(animation);
    }
    Ok(animations)
}

pub(crate) fn encode(doc: &Value, mut bytes: Vec<u8>) -> Result<Vec<u8>> {
    let mut json = serde_json::to_vec(doc).map_err(|e| e.to_string())?;
    while json.len() % 4 != 0 {
        json.push(b' ')
    }
    while bytes.len() % 4 != 0 {
        bytes.push(0)
    }
    let size = u32::try_from(28 + json.len() + bytes.len()).map_err(|_| "GLB exceeds 4 GiB")?;
    let mut out = Vec::with_capacity(size as usize);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(size.to_le_bytes());
    for (tag, bytes) in [(b"JSON", json), (b"BIN\0", bytes)] {
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend(tag);
        out.extend(bytes)
    }
    Ok(out)
}
