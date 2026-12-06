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
    if let Some(ext) = doc.extensions_required().next() {
        return Err(format!("unsupported required extension {ext}"));
    }
    for ext in doc.extensions_used() {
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
        let v = a.view().ok_or("sparse accessors require conversion")?;
        let stride = v.stride().unwrap_or(a.size());
        let end = a
            .count()
            .checked_sub(1)
            .and_then(|n| n.checked_mul(stride))
            .and_then(|n| n.checked_add(a.size()))
            .and_then(|n| n.checked_add(a.offset()));
        if a.sparse().is_some() || stride < a.size() || end.is_none_or(|n| n > v.length()) {
            return Err(format!("invalid or sparse accessor {}", a.index()));
        }
    }
    let read = |b: gltf::Buffer| Some(buffers[b.index()].as_slice());
    let mut asset = Asset {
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
                mat.textures.insert(
                    role.into(),
                    Binding {
                        path: image_names[t.source().index()].clone(),
                        channel: ch as usize,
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
        };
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
                        | Semantic::Joints(0)
                        | Semantic::Weights(0)
                ) {
                    warnings.push(json!({"code":"dropped_attribute","mesh":mesh.name,"attribute":format!("{s:?}")}))
                }
            }
            if prim.morph_targets().len() > 0 {
                warnings.push(json!({"code":"dropped_morph_targets","mesh":mesh.name}))
            }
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
            let mut uv = vec![];
            for ch in 0.. {
                let Some(it) = r.read_tex_coords(ch) else {
                    break;
                };
                uv.push(it.into_f32().map(Vec2::from).collect::<Vec<_>>());
            }
            if uv.iter().any(|c| c.len() != pos.len())
                || (!normals.is_empty() && normals.len() != pos.len())
            {
                return Err("attribute count mismatch".into());
            }
            let mut weights = vec![BTreeMap::new(); pos.len()];
            if !joint_indices.is_empty() {
                let js = r.read_joints(0).ok_or("missing skin joints")?.into_u16();
                let ws = r.read_weights(0).ok_or("missing weights")?.into_f32();
                if js.len() != pos.len() || ws.len() != pos.len() {
                    return Err("skin attribute count mismatch".into());
                }
                for ((dst, js), ws) in weights.iter_mut().zip(js).zip(ws) {
                    for (j, w) in js.into_iter().zip(ws) {
                        if w > 0. {
                            *dst.entry(*joint_indices.get(j as usize).ok_or("invalid joint")?)
                                .or_insert(0.) += w;
                        }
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
            }
            let local: Vec<_> = pos
                .iter()
                .zip(weights)
                .map(|(&p, w)| {
                    let key = (
                        p.to_array().map(f32::to_bits),
                        w.iter()
                            .map(|(&i, &v)| (i, v.to_bits()))
                            .collect::<Vec<_>>(),
                    );
                    *vertices.entry(key).or_insert_with(|| {
                        let i = mesh.positions.len();
                        mesh.positions.push(p);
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
            for (i, t) in indices.as_chunks::<3>().0.iter().enumerate() {
                let mut ix = [t[0] as usize, t[1] as usize, t[2] as usize];
                if matrix.determinant() < 0. {
                    ix.swap(1, 2)
                }
                let [a, b, c] = ix.map(|i| pos[i]);
                if (b - a).cross(c - a).length_squared() <= 1e-24 {
                    dropped += 1;
                    continue;
                }
                let face = Face {
                    vertices: ix.map(|i| local[i]).to_vec(),
                    material,
                    uv: uv.iter().map(|u| ix.map(|i| u[i]).to_vec()).collect(),
                    normals: if normals.is_empty() {
                        vec![]
                    } else {
                        ix.map(|i| normals[i]).to_vec()
                    },
                };
                mesh.faces.insert(format!("p{}_f{i}", prim.index()), face);
            }
            if mapping.is_some() {
                raw_vertices.push(local);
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
            });
        }
        asset.meshes.push(mesh);
    }
    for anim in doc.animations() {
        let name = anim
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("Clip_{}", anim.index()));
        let mut tracks: BTreeMap<usize, Track> = BTreeMap::new();
        for c in anim.channels() {
            let node = c.target().node();
            let i = node.index();
            let Some(&bone) = bone_map.get(&i) else {
                warnings.push(json!({"code":"unsupported_animation_channel","clip":name,"node":i}));
                continue;
            };
            let reader = c.reader(read);
            let times: Vec<_> = reader
                .read_inputs()
                .ok_or("missing animation times")?
                .collect();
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
        if !tracks.is_empty() {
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
            asset.clips.insert(name, tracks);
        } else {
            warnings.push(json!({"code":"dropped_clip","clip":name}));
        }
    }
    asset.validate()?;
    Ok(asset)
}
