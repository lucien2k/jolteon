use crate::animation::{Curve, Interpolation, Point, Property};
use crate::model::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use gltf::{animation::util::ReadOutputs, mesh::Semantic};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn resource(dir: &ResourceDir, uri: &str) -> Result<Vec<u8>> {
    if uri.starts_with("data:") {
        let (_, data) = uri.split_once(";base64,").ok_or("unsupported data URI")?;
        STANDARD.decode(data).map_err(|e| e.to_string())
    } else {
        dir.read_uri(uri).map_err(|e| format!("{uri}: {e}"))
    }
}
/// glTF names need not be unique or nonempty, but editable asset names must be. A clash keeps the
/// first name and suffixes later ones with their glTF index.
fn unique_name(name: Option<&str>, fallback: impl FnOnce() -> String, index: usize, taken: impl Fn(&str) -> bool) -> String {
    let base = name.filter(|n| !n.is_empty()).map_or_else(fallback, str::to_string);
    if !taken(&base) {
        return base;
    }
    let mut candidate = format!("{base}_{index}");
    let mut n = 1;
    while taken(&candidate) {
        candidate = format!("{base}_{index}_{n}");
        n += 1;
    }
    candidate
}
fn decompose(matrix: Mat4) -> Result<(Vec3, Quat, Vec3)> {
    if !matrix.is_finite() || matrix.determinant().abs() < 1e-12 {
        return Err("singular joint transform".into());
    }
    let (s, r, t) = matrix.to_scale_rotation_translation();
    let r = r.normalize();
    if !Mat4::from_scale_rotation_translation(s, r, t).abs_diff_eq(matrix, 1e-4) {
        return Err("joint transform contains shear".into());
    }
    Ok((s, r, t))
}
pub fn import(
    bytes: &[u8],
    dir: &ResourceDir,
    name: &str,
    warnings: &mut Vec<Value>,
) -> Result<Asset> {
    import_mapped(bytes, dir, name, warnings, None)
}

pub(crate) fn import_mapped(
    bytes: &[u8],
    dir: &ResourceDir,
    name: &str,
    warnings: &mut Vec<Value>,
    mut mapping: Option<&mut crate::rig_export::Mapping>,
) -> Result<Asset> {
    let file = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let doc = &file.document;
    let understood=|ext:&str|matches!(ext,"KHR_texture_transform"|"KHR_materials_emissive_strength");
    if let Some(ext) = doc.extensions_required().find(|ext|!understood(ext)) {
        return Err(format!("unsupported required extension {ext}"));
    }
    for ext in doc.extensions_used().filter(|ext|!understood(ext)) {
        warnings.push(json!({"code":"unsupported_extension","name":ext}));
    }
    let buffers: Vec<Vec<u8>> = doc
        .buffers()
        .map(|b| match b.source() {
            gltf::buffer::Source::Bin => file.blob.clone().ok_or("missing binary chunk".into()),
            gltf::buffer::Source::Uri(uri) => resource(dir, uri),
        })
        .collect::<Result<_>>()?;
    for view in doc.views() {
        if view
            .offset()
            .checked_add(view.length())
            .is_none_or(|n| n > buffers[view.buffer().index()].len())
        {
            return Err("buffer view outside input".into());
        }
    }
    for a in doc.accessors() {
        if let Some(v) = a.view() {
            let stride = v.stride().unwrap_or(a.size());
            let end = a.count().checked_sub(1).and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_add(a.size())).and_then(|n| n.checked_add(a.offset()));
            if stride < a.size() || end.is_none_or(|n| n > v.length()) {
                return Err(format!("invalid accessor {}", a.index()));
            }
        } else if a.sparse().is_none() {
            return Err(format!("accessor {} has no data", a.index()));
        }
        if let Some(sp) = a.sparse() {
            warnings.push(json!({"code":"expanded_sparse_accessor","accessor":a.index(),"count":sp.count()}));
            let ix = sp.indices();
            let vs = sp.values();
            let width = ix.index_type().size();
            for (v, offset, size) in [(ix.view(), ix.offset(), width), (vs.view(), vs.offset(), a.size())] {
                if sp.count() == 0 || sp.count() > a.count() || v.stride().is_some()
                    || sp.count().checked_mul(size).and_then(|n| n.checked_add(offset)).is_none_or(|n| n > v.length()) {
                    return Err(format!("invalid sparse accessor {}", a.index()));
                }
            }
            let v = ix.view();
            let start = v.offset() + ix.offset();
            let data = &buffers[v.buffer().index()][start..start + sp.count()*width];
            let mut previous = None;
            for bytes in data.chunks_exact(width) {
                let mut raw = [0u8;4];
                raw[..width].copy_from_slice(bytes);
                let index = u32::from_le_bytes(raw) as usize;
                if index >= a.count() || previous.is_some_and(|p| p >= index) {
                    return Err(format!("invalid sparse index in accessor {}", a.index()));
                }
                previous = Some(index);
            }
        }
    }
    let read = |b: gltf::Buffer| Some(buffers[b.index()].as_slice());
    let mut asset = Asset {
        morph_tracks: Default::default(),
        sockets: Default::default(),
        version: 2,
        name: name.into(),
        pivot: Vec3::ZERO,
        materials: vec![],
        images: BTreeMap::new(),
        meshes: vec![],
        bones: vec![],
        clips: BTreeMap::new(),
        clip_extras: BTreeMap::new(),
        looping: BTreeSet::new(),
    };
    let mut image_names = vec![];
    for im in doc.images() {
        let key = format!("image_{}_{}", im.index(), im.name().unwrap_or("embedded"));
        let payload = match im.source() {
            gltf::image::Source::View { view, .. } => Ok(buffers[view.buffer().index()]
                [view.offset()..view.offset() + view.length()]
                .to_vec()),
            gltf::image::Source::Uri { uri, .. } => {
                if !uri.starts_with("data:") {
                    if let Err(e) = dir.uri_size(uri) {
                        if e.kind() != std::io::ErrorKind::NotFound {
                            return Err(format!("image {uri}: {e}"));
                        }
                    }
                }
                resource(dir, uri)
            }
        };
        match payload {
            Ok(bytes) => {
                asset.images.insert(key.clone(), STANDARD.encode(bytes));
            }
            Err(e) => warnings.push(json!({"code":"unreadable_image","image":key,"message":e})),
        }
        image_names.push(key);
    }
    let first_baked=doc.meshes().flat_map(|m|m.primitives()).flat_map(|p|p.attributes()).filter_map(|(s,_)|match s{Semantic::TexCoords(i)=>Some(i as usize+1),_=>None}).max().unwrap_or(0);
    let mut transforms:Vec<(usize,Vec2,Vec2,f32)>=Vec::new();
    for m in doc.materials() {
        let p = m.pbr_metallic_roughness();
        let mut mat = Material {
            name: unique_name(
                m.name(),
                || format!("Material_{}", m.index().unwrap()),
                m.index().unwrap(),
                |n| asset.materials.iter().any(|x| x.name == n),
            ),
            color: p.base_color_factor(),
            metallic: p.metallic_factor(),
            emissive: m.emissive_factor(),
            roughness: p.roughness_factor(),
            two_sided: m.double_sided(),
            masked: m.alpha_mode() == gltf::material::AlphaMode::Mask,
            textures: BTreeMap::new(),
        };
        if let Some(strength)=m.emissive_strength(){
            mat.emissive=mat.emissive.map(|v|v*strength);
            warnings.push(json!({"code":"baked_emissive_strength","slot":mat.name,"strength":strength}));
        }
        let material_json=serde_json::to_value(&doc.as_json().materials[m.index().unwrap()]).map_err(|e|e.to_string())?;
        for (role, b) in [
            (
                "color",
                p.base_color_texture().map(|x| (x.texture(), x.tex_coord())),
            ),
            (
                "metallic_roughness",
                p.metallic_roughness_texture()
                    .map(|x| (x.texture(), x.tex_coord())),
            ),
            (
                "normal",
                m.normal_texture().map(|x| (x.texture(), x.tex_coord())),
            ),
            (
                "emissive",
                m.emissive_texture().map(|x| (x.texture(), x.tex_coord())),
            ),
            (
                "occlusion",
                m.occlusion_texture().map(|x| (x.texture(), x.tex_coord())),
            ),
        ] {
            if let Some((t, ch)) = b {
                let mut channel=ch as usize;
                let field=match role {"color"=>"/pbrMetallicRoughness/baseColorTexture","metallic_roughness"=>"/pbrMetallicRoughness/metallicRoughnessTexture","normal"=>"/normalTexture","emissive"=>"/emissiveTexture",_=>"/occlusionTexture"};
                if let Some(ext)=material_json.pointer(field).and_then(|v|v.pointer("/extensions/KHR_texture_transform")){
                    let vec2=|key:&str,default:Vec2|->Result<Vec2>{ext.get(key).map(|v|serde_json::from_value::<Vec2>(v.clone()).map_err(|e|e.to_string())).unwrap_or(Ok(default))};
                    let offset=vec2("offset",Vec2::ZERO)?;let scale=vec2("scale",Vec2::ONE)?;
                    let radians=ext.get("rotation").and_then(Value::as_f64).unwrap_or(0.) as f32;
                    let source=ext.get("texCoord").and_then(Value::as_u64).unwrap_or(ch as u64) as usize;
                    let transform=(source,offset,scale,radians);
                    let i=transforms.iter().position(|v|*v==transform).unwrap_or_else(||{transforms.push(transform);transforms.len()-1});
                    channel=first_baked+i;warnings.push(json!({"code":"baked_texture_transform","slot":mat.name,"role":role,"channel":channel}));
                }
                mat.textures.insert(
                    role.into(),
                    Binding {
                        path: image_names[t.source().index()].clone(),
                        channel,
                    },
                );
            }
        }
        if m.alpha_mode() == gltf::material::AlphaMode::Blend
            || m.alpha_cutoff().is_some_and(|v| v != 0.5)
            || m.normal_texture().is_some_and(|t| t.scale() != 1.)
            || m.occlusion_texture().is_some_and(|t| t.strength() != 1.)
        {
            warnings.push(json!({"code":"unsupported_material_features","slot":mat.name}));
        }
        asset.materials.push(mat);
    }
    let scene = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .ok_or("missing scene")?;
    let count = doc.nodes().len();
    let mut world = vec![Mat4::IDENTITY; count];
    let mut parents = vec![None; count];
    let mut order = vec![];
    let mut seen = BTreeSet::new();
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, None, Mat4::IDENTITY)).collect();
    while let Some((node, parent, parent_world)) = stack.pop() {
        let i = node.index();
        if !seen.insert(i) {
            return Err("repeated or cyclic node in scene".into());
        }
        parents[i] = parent;
        world[i] = parent_world * Mat4::from_cols_array_2d(&node.transform().matrix());
        for child in node.children() {
            stack.push((child, Some(i), world[i]))
        }
        order.push(node);
    }
    let mut joint_nodes: BTreeSet<_> = order
        .iter()
        .filter_map(|n| n.skin())
        .flat_map(|s| s.joints().map(|j| j.index()))
        .collect();
    // A moving helper, or one with nonuniform scale, must remain a transform
    // node. Folding it into a child would lose its animation or introduce shear.
    let animated: BTreeSet<_> = doc
        .animations()
        .flat_map(|a| a.channels())
        .filter(|c| c.target().property() != gltf::animation::Property::MorphTargetWeights)
        .map(|c| c.target().node().index())
        .collect();
    let mut ancestors = BTreeSet::new();
    for &j in &joint_nodes {
        let mut parent = parents[j];
        while let Some(i) = parent {
            if !ancestors.insert(i) {
                break;
            }
            parent = parents[i];
        }
    }
    for node in &order {
        let i = node.index();
        if ancestors.contains(&i) {
            let (_, _, s) = node.transform().decomposed();
            if animated.contains(&i) || s.iter().any(|&x| x <= 0.) || s[0] != s[1] || s[1] != s[2] {
                joint_nodes.insert(i);
            }
        }
    }
    let mut bone_map = BTreeMap::new();
    let mut pre = vec![Mat4::IDENTITY; count];
    for n in order.iter().filter(|n| joint_nodes.contains(&n.index())) {
        let i = n.index();
        let mut ancestor = parents[i];
        while let Some(p) = ancestor {
            if joint_nodes.contains(&p) {
                break;
            }
            let helper = doc.nodes().nth(p).ok_or("missing joint ancestor")?;
            pre[i] = Mat4::from_cols_array_2d(&helper.transform().matrix()) * pre[i];
            ancestor = parents[p];
        }
        let (lt, lr, ls) = n.transform().decomposed();
        let (scale, rotation, translation) = if pre[i] == Mat4::IDENTITY {
            (
                Vec3::from(ls),
                Quat::from_array(lr).normalize(),
                Vec3::from(lt),
            )
        } else {
            decompose(pre[i] * Mat4::from_cols_array_2d(&n.transform().matrix()))?
        };
        if let Some(map) = mapping.as_deref_mut() {
            map.bone_nodes.push(i);
        }
        bone_map.insert(i, asset.bones.len());
        let bone_name = unique_name(n.name(), || format!("Bone_{i}"), i, |name| {
            asset.bones.iter().any(|b| b.name == name)
        });
        if n.name().is_some_and(|original| original != bone_name) {
            warnings.push(json!({"code":"renamed_duplicate","kind":"joint","node":i,"from":n.name(),"to":bone_name}));
        }
        asset.bones.push(Bone {
            name: bone_name,
            parent: ancestor.map(|p| bone_map[&p]),
            scale,
            rotation,
            translation,
        });
    }
    for n in &order {
        if n.mesh().is_some() || joint_nodes.contains(&n.index()) { continue; }
        let Some(name) = n.name().and_then(|n| n.strip_prefix("SOCKET_")) else { continue; };
        let mut parent = parents[n.index()];
        while let Some(i) = parent { if bone_map.contains_key(&i) { break; } parent = parents[i]; }
        let matrix = parent.map_or(world[n.index()], |i| world[i].inverse() * world[n.index()]);
        let (scale,rotation,translation) = matrix.to_scale_rotation_translation();
        if !Mat4::from_scale_rotation_translation(scale,rotation,translation).abs_diff_eq(matrix,1e-4) { return Err(format!("socket {name} has shear")); }
        if asset.sockets.insert(name.into(), Socket {parent:parent.map(|i| asset.bones[bone_map[&i]].name.clone()),translation,rotation,scale}).is_some() {
            return Err(format!("duplicate socket {name}"));
        }
    }
    let mut morph_nodes = BTreeMap::new();
    for n in &order {
        let Some(source) = n.mesh() else { continue };
        let mut mesh = Mesh {
            name: unique_name(
                n.name().filter(|s| !s.is_empty()).or(source.name()),
                || name.to_string(),
                n.index(),
                |candidate| asset.meshes.iter().any(|m| m.name == candidate),
            ),
            positions: vec![],
            faces: BTreeMap::new(),
            weights: vec![],
            seams: BTreeSet::new(),
            inverse_binds: vec![],
            ..Mesh::default()
        };
        let count = source.primitives().next().map_or(0, |p| p.morph_targets().len());
        let extras = source.extras().as_ref().map(|v| serde_json::from_str::<Value>(v.get())).transpose().map_err(|e| e.to_string())?;
        let names = match extras.as_ref().and_then(|e| e.get("targetNames")) {
            Some(names) => serde_json::from_value::<Vec<String>>(names.clone()).map_err(|e| e.to_string())?,
            None => (0..count).map(|i| format!("Target_{i}")).collect(),
        };
        if names.len() != count || names.iter().any(String::is_empty) || names.iter().collect::<BTreeSet<_>>().len() != count {
            return Err(format!("invalid morph target names on {}", mesh.name));
        }
        mesh.morphs.extend(names.iter().map(|n| (n.clone(), Morph::default())));
        if let Some(defaults) = n.weights().or_else(|| source.weights()) {
            if defaults.len() != count { return Err("morph weight count mismatch".into()); }
            mesh.morph_defaults.extend(names.iter().cloned().zip(defaults.iter().copied()));
        }
        let uv_count = source.primitives().flat_map(|p| p.attributes()).filter_map(|(s,_)| if let Semantic::TexCoords(c) = s { Some(c as usize + 1) } else { None }).max().unwrap_or(0);
        let color_count = source.primitives().flat_map(|p| p.attributes()).filter_map(|(s,_)| if let Semantic::Colors(c) = s { Some(c as usize + 1) } else { None }).max().unwrap_or(0);
        let mut joint_indices = vec![];
        if let Some(s) = n.skin() {
            joint_indices = s
                .joints()
                .map(|j| {
                    bone_map
                        .get(&j.index())
                        .copied()
                        .ok_or("joint outside active scene".into())
                })
                .collect::<Result<_>>()?;
            mesh.inverse_binds = vec![Mat4::IDENTITY; asset.bones.len()];
            if let Some(mats) = s.reader(read).read_inverse_bind_matrices() {
                let mats: Vec<_> = mats.collect();
                if mats.len() != joint_indices.len() {
                    return Err("incorrect inverse bind count".into());
                }
                for (&i, mat) in joint_indices.iter().zip(mats) {
                    mesh.inverse_binds[i] = Mat4::from_cols_array_2d(&mat)
                }
            }
        }
        let matrix = if joint_indices.is_empty() {
            world[n.index()]
        } else {
            Mat4::IDENTITY
        };
        let normal_matrix = matrix.inverse().transpose();
        let mut vertices = BTreeMap::new();
        let mut raw_vertices = Vec::new();
        let mut raw_corners = Vec::new();
        let mut unweighted = 0usize;
        for prim in source.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                return Err(format!(
                    "{}: only triangle primitives are supported",
                    mesh.name
                ));
            }
            for (s, _) in prim.attributes() {
                if !matches!(
                    s,
                    Semantic::Positions
                        | Semantic::Normals
                        | Semantic::TexCoords(_)
                        | Semantic::Colors(_)
                        | Semantic::Joints(_)
                        | Semantic::Weights(_)
                ) {
                    warnings.push(json!({"code":"dropped_attribute","mesh":mesh.name,"attribute":format!("{s:?}")}))
                }
            }
            if prim.morph_targets().len() != count { return Err("inconsistent primitive morph target count".into()); }
            let r = prim.reader(read);
            let pos: Vec<_> = r
                .read_positions()
                .ok_or("missing positions")?
                .map(|p| matrix.transform_point3(Vec3::from(p)))
                .collect();
            let normals: Vec<_> = r
                .read_normals()
                .into_iter()
                .flatten()
                .map(|p| {
                    normal_matrix
                        .transform_vector3(Vec3::from(p))
                        .normalize_or_zero()
                })
                .collect();
            let mut uv = Vec::new();
            for ch in 0..uv_count {
                uv.push(match r.read_tex_coords(ch as u32) {
                    Some(it) => it.into_f32().map(Vec2::from).collect::<Vec<_>>(),
                    None => {
                        warnings.push(json!({"code":"filled_uv_channel","mesh":mesh.name,"primitive":prim.index(),"channel":ch}));
                        vec![Vec2::ZERO; pos.len()]
                    }
                });
            }
            let baked:BTreeSet<_>=prim.material().index().into_iter().flat_map(|i|asset.materials[i].textures.values()).map(|b|b.channel).filter(|&c|c>=first_baked && !transforms.is_empty()).collect();
            // Material slots may span several primitives; allocate each transformed set at the same index everywhere.
            let mesh_baked=source.primitives().filter_map(|p|p.material().index()).flat_map(|i|asset.materials[i].textures.values()).map(|b|b.channel).filter(|&c|c>=first_baked && !transforms.is_empty()).max();
            if let Some(last)=mesh_baked {
                if last-first_baked>=transforms.len(){return Err("invalid transformed texture coordinate channel".into());}
                uv.resize_with(first_baked,||vec![Vec2::ZERO;pos.len()]);
                for (i,&(source,offset,scale,angle)) in transforms.iter().enumerate().take(last-first_baked+1){
                    let channel=if baked.contains(&(first_baked+i)){
                        let original=uv.get(source).filter(|_|source<uv_count).ok_or("texture transform references missing UV channel")?;
                        let (s,c)=angle.sin_cos();original.iter().map(|p|{let p=*p*scale; offset+Vec2::new(c*p.x-s*p.y,s*p.x+c*p.y)}).collect()
                    }else{vec![Vec2::ZERO;pos.len()]};
                    uv.push(channel);
                }
            }
            let colors: Vec<Vec<Vec4>> = (0..color_count).map(|ch| r.read_colors(ch as u32)
                .map(|it| it.into_rgba_f32().map(Vec4::from).collect())
                .unwrap_or_else(|| vec![Vec4::ONE;pos.len()])).collect();
            if colors.iter().any(|c| c.len() != pos.len()) { return Err("color count mismatch".into()); }
            let mut targets = Vec::new();
            for (dp, dn, dt) in r.read_morph_targets() {
                let dp: Vec<_> = dp.into_iter().flatten().map(|v| matrix.transform_vector3(Vec3::from(v))).collect();
                let mut dn: Vec<_> = dn.into_iter().flatten().map(|v| normal_matrix.transform_vector3(Vec3::from(v))).collect();
                if (!dp.is_empty() && dp.len() != pos.len()) || (!dn.is_empty() && (dn.len() != pos.len() || normals.len() != pos.len())) {
                    return Err("morph attribute count mismatch".into());
                }
                if !dn.is_empty() {
                    for (d, n) in dn.iter_mut().zip(r.read_normals().unwrap()) {
                        let len = normal_matrix.transform_vector3(Vec3::from(n)).length();
                        if len > 0. { *d /= len; }
                    }
                }
                if dt.is_some() { warnings.push(json!({"code":"dropped_morph_tangents","mesh":mesh.name})); }
                targets.push((dp,dn));
            }
            if uv.iter().any(|c| c.len() != pos.len())
                || (!normals.is_empty() && normals.len() != pos.len())
            {
                return Err("attribute count mismatch".into());
            }
            let mut weights = vec![BTreeMap::new(); pos.len()];
            if !joint_indices.is_empty() {
                let sets: BTreeSet<_> = prim.attributes().filter_map(|(s,_)| match s { Semantic::Weights(i)|Semantic::Joints(i) => Some(i), _=>None }).collect();
                if !sets.contains(&0) { return Err("missing skin joints/weights".into()); }
                for set in sets {
                    let js = r.read_joints(set).ok_or("missing skin joints")?.into_u16();
                    let ws = r.read_weights(set).ok_or("missing weights")?.into_f32();
                    if js.len() != pos.len() || ws.len() != pos.len() { return Err("skin attribute count mismatch".into()); }
                    for ((dst, js), ws) in weights.iter_mut().zip(js).zip(ws) {
                        for (j,w) in js.into_iter().zip(ws) {
                            if !w.is_finite() || w < 0. { return Err("invalid skin weight".into()); }
                            if w > 0. {
                                *dst.entry(*joint_indices.get(j as usize).ok_or("invalid joint")?).or_insert(0.) += w;
                            }
                        }
                    }
                }
                let mut truncated = 0;
                let mut largest_discarded=0f32;
                for dst in &mut weights {
                    if dst.len() > 4 {
                        let mut top: Vec<_> = dst.iter().map(|(&k,&w)| (k,w)).collect();
                        top.sort_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                        largest_discarded=largest_discarded.max(top[4].1);
                        *dst = top.into_iter().take(4).collect();
                        truncated += 1;
                    }
                    if dst.is_empty() {
                        // Some exporters write all-zero weights for vertices outside every
                        // group. Bind them rigidly to the skin's first joint and report it.
                        dst.insert(joint_indices[0], 1.);
                        unweighted += 1;
                    } else {
                        crate::blender::normalize(dst)?;
                    }
                }
                if truncated > 0 { warnings.push(json!({"code":"retained_four_influences","mesh":mesh.name,"vertices":truncated,"largest_discarded_weight":largest_discarded})); }
            }
            let local: Vec<_> = pos
                .iter()
                .zip(weights).enumerate()
                .map(|(raw, (&p, w))| {
                    let key = (
                        p.to_array().map(f32::to_bits),
                        targets.iter().map(|(dp,_)| dp.get(raw).copied().unwrap_or_default().to_array().map(f32::to_bits)).collect::<Vec<_>>(),
                        w.iter()
                            .map(|(&i, &v)| (i, v.to_bits()))
                            .collect::<Vec<_>>(),
                    );
                    *vertices.entry(key).or_insert_with(|| {
                        let i = mesh.positions.len();
                        mesh.positions.push(p);
                        for (name,(dp,_)) in names.iter().zip(&targets) {
                            if let Some(&d) = dp.get(raw).filter(|d| **d != Vec3::ZERO) {
                                mesh.morphs.get_mut(name).unwrap().positions.insert(i,d);
                            }
                        }
                        if !joint_indices.is_empty() {
                            mesh.weights.push(w)
                        }
                        i
                    })
                })
                .collect();
            let indices: Vec<_> = r
                .read_indices()
                .map(|s| s.into_u32().collect())
                .unwrap_or_else(|| (0..pos.len() as u32).collect());
            if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= pos.len()) {
                return Err("invalid triangle indices".into());
            }
            let material = match prim.material().index() {
                Some(i) => i,
                None => {
                    let i = doc.materials().len();
                    if asset.materials.len() == i {
                        asset.materials.push(Material {
                            name: unique_name(None, || format!("Default_{i}"), i, |n| {
                                asset.materials.iter().any(|m| m.name == n)
                            }),
                            color: [1.; 4],
                            roughness: 1.,
                            metallic: 0.,
                            emissive: [0.; 3],
                            masked: false,
                            two_sided: false,
                            textures: BTreeMap::new(),
                        })
                    }
                    i
                }
            };
            let mut dropped = 0;
            let mut repaired_corner_normals = 0;
            let mut corners = Vec::new();
            for (i, t) in indices.as_chunks::<3>().0.iter().enumerate() {
                let mut ix = [t[0] as usize, t[1] as usize, t[2] as usize];
                if matrix.determinant() < 0. {
                    ix.swap(1, 2)
                }
                let [a, b, c] = ix.map(|i| pos[i]);
                let animated_area=targets.iter().any(|(dp,_)| {
                    if dp.is_empty(){return false;}
                    let [x,y,z]=ix.map(|j|pos[j]+dp[j]);
                    (y-x).cross(z-x).length_squared()>1e-24
                });
                if (b - a).cross(c - a).length_squared() <= 1e-24 && !animated_area {
                    dropped += 1;
                    continue;
                }
                let face = Face {
                    vertices: ix.map(|i| local[i]).to_vec(),
                    material,
                    colors: colors.iter().map(|ch| ix.map(|i| ch[i]).to_vec()).collect(),
                    uv: uv.iter().map(|u| ix.map(|i| u[i]).to_vec()).collect(),
                    normals: if normals.is_empty() {
                        vec![]
                    } else {
                        let mut ns = ix.map(|i| normals[i]);
                        let fallback = (b-a).cross(c-a).normalize_or_zero();
                        for n in &mut ns {
                            if *n == Vec3::ZERO {
                                *n = fallback;
                                repaired_corner_normals += 1;
                            }
                        }
                        if ns.contains(&Vec3::ZERO) { vec![] } else { ns.to_vec() }
                    },
                };
                let id = format!("p{}_f{i}", prim.index());
                for (name,(_,dn)) in names.iter().zip(&targets) {
                    if !dn.is_empty() {
                        let deltas = ix.map(|i| dn[i]);
                        if deltas.iter().any(|&v| v != Vec3::ZERO) { mesh.morphs.get_mut(name).unwrap().normals.insert(id.clone(), deltas.to_vec()); }
                    }
                }
                if mapping.is_some(){ corners.push((id.clone(),ix)); }
                mesh.faces.insert(id, face);
            }
            if mapping.is_some() {
                raw_vertices.push(local);
                raw_corners.push(corners);
            }
            if repaired_corner_normals != 0 {
                warnings.push(json!({"code":"invalid_corner_normals_replaced","mesh":mesh.name,
                    "primitive":prim.index(),"count":repaired_corner_normals}));
            }
            if dropped > 0 {
                warnings.push(
                    json!({"code":"degenerate_faces_removed","mesh":mesh.name,"count":dropped}),
                );
            }
        }
        if unweighted > 0 {
            warnings.push(json!({"code":"unweighted_vertices_bound","mesh":mesh.name,"count":unweighted,
                "joint":asset.bones[joint_indices[0]].name}));
        }
        if let Some(map) = mapping.as_deref_mut() {
            map.meshes.push(crate::rig_export::MeshMapping {
                node: n.index(),
                mesh: source.index(),
                vertices: raw_vertices,
                corners: raw_corners,
                matrix,
            });
        }
        if !names.is_empty() {
            morph_nodes.insert(n.index(), (mesh.name.clone(), names));
        }
        asset.meshes.push(mesh);
    }
    for anim in doc.animations() {
        let name = anim
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("Clip_{}", anim.index()));
        let mut tracks: BTreeMap<usize, Track> = BTreeMap::new();
        let mut morph_tracks = BTreeMap::new();
        for c in anim.channels() {
            let node = c.target().node();
            let i = node.index();
            let reader = c.reader(read);
            let times: Vec<_> = reader
                .read_inputs()
                .ok_or("missing animation times")?
                .collect();
            let interpolation = match c.sampler().interpolation() {
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => Interpolation::Cubic,
            };
            let stride = if interpolation == Interpolation::Cubic {
                3
            } else {
                1
            };
            if c.target().property() == gltf::animation::Property::MorphTargetWeights {
                let Some((mesh, targets)) = morph_nodes.get(&i) else {
                    if seen.contains(&i) {
                        return Err(format!(
                            "{name}: weight channel on node {i} has no morph targets"
                        ));
                    }
                    warnings.push(json!({"code":"unsupported_animation_channel","clip":name,"node":i}));
                    continue;
                };
                let Some(ReadOutputs::MorphTargetWeights(weights)) = reader.read_outputs() else {
                    return Err(format!("{name}: invalid morph weight output"));
                };
                let weights: Vec<_> = weights.into_f32().collect();
                let width = targets.len();
                let block = width.checked_mul(stride).ok_or("morph channel too wide")?;
                if times.len().checked_mul(block) != Some(weights.len()) {
                    return Err(format!("{name}: morph weight key/value count mismatch"));
                }
                let keys = times
                    .into_iter()
                    .zip(weights.chunks_exact(block))
                    .map(|(time, values)| {
                        if interpolation == Interpolation::Cubic {
                            Point {
                                time,
                                incoming: values[..width].to_vec(),
                                value: values[width..2 * width].to_vec(),
                                outgoing: values[2 * width..].to_vec(),
                            }
                        } else {
                            Point::new(time, values.to_vec())
                        }
                    })
                    .collect();
                let track = MorphWeightTrack {
                    targets: targets.clone(),
                    interpolation,
                    keys,
                };
                if morph_tracks.insert(mesh.clone(), track).is_some() {
                    return Err(format!("{name}: duplicate weights channel on {mesh}"));
                }
                continue;
            }
            let Some(&bone) = bone_map.get(&i) else {
                warnings.push(json!({"code":"unsupported_animation_channel","clip":name,"node":i}));
                continue;
            };
            let (path, values): (Property, Vec<Vec4>) =
                match reader.read_outputs().ok_or("missing animation values")? {
                    ReadOutputs::Translations(v) => (
                        Property::Translation,
                        v.map(|x| Vec3::from(x).extend(0.)).collect(),
                    ),
                    ReadOutputs::Scales(v) => (
                        Property::Scale,
                        v.map(|x| Vec3::from(x).extend(0.)).collect(),
                    ),
                    ReadOutputs::Rotations(v) => (
                        Property::Rotation,
                        v.into_f32().map(Vec4::from_array).collect(),
                    ),
                    _ => {
                        warnings.push(
                            json!({"code":"unsupported_animation_values","clip":name,"node":i}),
                        );
                        continue;
                    }
                };
            if times.len().checked_mul(stride) != Some(values.len()) {
                return Err(format!("{name}: animation key/value count mismatch"));
            }
            let (helper_scale, helper_rotation, _) = decompose(pre[i])?;
            if path == Property::Rotation
                && !helper_scale.abs_diff_eq(Vec3::splat(helper_scale.x), 1e-5)
            {
                return Err(format!(
                    "{name}: animated joint below a nonuniformly scaled helper requires baking"
                ));
            }
            let rest = &asset.bones[bone];
            let (_, _, local_scale) = node.transform().decomposed();
            let scale_factor = rest.scale / Vec3::from(local_scale);
            let convert = |v: Vec4, tangent: bool| {
                let result = match path {
                    Property::Translation => if tangent {
                        pre[i].transform_vector3(v.truncate())
                    } else {
                        pre[i].transform_point3(v.truncate())
                    }
                    .extend(0.),
                    Property::Scale => (scale_factor * v.truncate()).extend(0.),
                    Property::Rotation => {
                        Vec4::from_array((helper_rotation * Quat::from_vec4(v)).to_array())
                    }
                };
                path.components(result)
            };
            let keys = times
                .into_iter()
                .zip(values.chunks_exact(stride))
                .map(|(time, v)| {
                    let mut point = Point::new(time, convert(v[stride / 2], false));
                    if stride == 3 {
                        point.incoming = convert(v[0], true);
                        point.outgoing = convert(v[2], true);
                    }
                    point
                })
                .collect();
            let track = tracks.entry(bone).or_insert_with(|| Track {
                bone,
                curves: BTreeMap::new(),
            });
            if track
                .curves
                .insert(
                    path,
                    Curve {
                        interpolation,
                        keys,
                    },
                )
                .is_some()
            {
                return Err(format!("{name}: duplicate joint channel"));
            }
        }
        let tracks: Vec<_> = tracks.into_values().collect();
        if !tracks.is_empty() || !morph_tracks.is_empty() {
            // Exporters often reuse one take name (e.g. `mixamo.com`) for every clip.
            let unique = unique_name(Some(&name), String::new, anim.index(), |n| {
                asset.clips.contains_key(n)
            });
            if unique != name {
                warnings.push(json!({"code":"renamed_duplicate","kind":"clip","from":name,"to":unique}));
            }
            let name = unique;
            if let Some(raw) = anim.extras() {
                let extras: Value = serde_json::from_str(raw.get()).map_err(|e| e.to_string())?;
                if extras.get("jolteonLoop").and_then(Value::as_bool) == Some(true) {
                    asset.looping.insert(name.clone());
                }
                asset.clip_extras.insert(name.clone(), extras);
            }
            if !morph_tracks.is_empty() {
                asset.morph_tracks.insert(name.clone(), morph_tracks);
            }
            asset.clips.insert(name, tracks);
        } else {
            warnings.push(json!({"code":"dropped_clip","clip":name}));
        }
    }
    if asset.uses_v3_features() { asset.version = 3; }
    asset.validate()?;
    Ok(asset)
}
