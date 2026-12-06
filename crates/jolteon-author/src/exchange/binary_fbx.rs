use crate::model::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use fbxcel::{
    low::v7400::AttributeValue as A,
    tree::{any::AnyTree, v7400::NodeHandle},
};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use jolteon_io::ResourceDir;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Cursor,
};

pub(super) type N<'a> = NodeHandle<'a>;
pub(super) fn child<'a>(node: N<'a>, name: &str) -> Option<N<'a>> {
    node.children_by_name(name).next()
}
pub(super) fn string(v: Option<&A>) -> Option<&str> {
    if let Some(A::String(s)) = v {
        Some(s.split('\0').next().unwrap_or(s))
    } else {
        None
    }
}
pub(super) fn integer(v: Option<&A>) -> Option<i64> {
    match v? {
        A::I64(x) => Some(*x),
        A::I32(x) => Some((*x).into()),
        A::I16(x) => Some((*x).into()),
        _ => None,
    }
}
pub(super) fn number(v: &A) -> Option<f64> {
    match v {
        A::F64(x) => Some(*x),
        A::F32(x) => Some((*x).into()),
        a => integer(Some(a)).map(|v| v as f64),
    }
}
pub(super) fn label(n: N<'_>) -> &str {
    string(n.attributes().get(1)).unwrap_or("")
}
pub(super) fn class(n: N<'_>) -> &str {
    string(n.attributes().get(2)).unwrap_or("")
}
pub(super) fn prop<'a>(n: N<'a>, name: &str) -> Option<&'a [A]> {
    child(n, "Properties70")?
        .children_by_name("P")
        .find(|p| string(p.attributes().first()) == Some(name))
        .and_then(|n| n.attributes().get(4..))
}
fn scalar(n: N, name: &str, default: f64) -> f64 {
    prop(n, name)
        .and_then(|p| number(p.first()?))
        .unwrap_or(default)
}
pub(super) fn vec_prop(n: N, name: &str, default: Vec3) -> Vec3 {
    prop(n, name)
        .and_then(|p| {
            Some(Vec3::new(
                number(p.first()?)? as f32,
                number(p.get(1)?)? as f32,
                number(p.get(2)?)? as f32,
            ))
        })
        .unwrap_or(default)
}
fn floats(n: N, name: &str) -> Result<Vec<f32>> {
    match child(n, name).and_then(|a| a.attributes().first()) {
        Some(A::ArrF64(a)) => Ok(a.iter().map(|v| *v as f32).collect()),
        Some(A::ArrF32(a)) => Ok(a.clone()),
        _ => Err(format!("missing FBX array {name}")),
    }
}
fn ints<'a>(n: N<'a>, name: &str) -> Result<&'a [i32]> {
    match child(n, name).and_then(|a| a.attributes().first()) {
        Some(A::ArrI32(a)) => Ok(a),
        _ => Err(format!("missing FBX integer array {name}")),
    }
}
fn text_prop<'a>(n: N<'a>, name: &str) -> Option<&'a str> {
    string(child(n, name)?.attributes().first())
}
pub(super) struct Graph<'a> {
    pub nodes: BTreeMap<i64, N<'a>>,
    pub links: Vec<(i64, i64, String)>,
    pub parent: BTreeMap<i64, i64>,
    pub basis: Mat4,
}
impl<'a> Graph<'a> {
    pub fn children(&self, id: i64, kind: &str) -> Vec<(i64, N<'a>)> {
        self.links
            .iter()
            .filter(|(_, p, _)| *p == id)
            .filter_map(|(c, _, _)| {
                self.nodes
                    .get(c)
                    .filter(|n| n.name() == kind)
                    .map(|n| (*c, *n))
            })
            .collect()
    }
    pub fn world(&self, id: i64, overrides: &BTreeMap<i64, [Vec3; 3]>) -> Result<Mat4> {
        let mut chain = vec![];
        let mut next = Some(id);
        let mut seen = BTreeSet::new();
        while let Some(i) = next {
            if !seen.insert(i) {
                return Err("cyclic FBX model hierarchy".into());
            }
            chain.push(i);
            next = self.parent.get(&i).copied();
        }
        let mut world = Mat4::IDENTITY;
        for i in chain.into_iter().rev() {
            world *= local(self.nodes[&i], overrides.get(&i).copied())?;
        }
        Ok(world)
    }
}

pub(super) fn trs(n: N) -> [Vec3; 3] {
    [
        vec_prop(n, "Lcl Translation", Vec3::ZERO),
        vec_prop(n, "Lcl Rotation", Vec3::ZERO),
        vec_prop(n, "Lcl Scaling", Vec3::ONE),
    ]
}
fn rotation(d: Vec3, order: usize) -> Result<Quat> {
    let a = d.x.to_radians();
    let b = d.y.to_radians();
    let c = d.z.to_radians();
    let (o, x, y, z) = match order {
        0 => (EulerRot::ZYX, c, b, a),
        1 => (EulerRot::YZX, b, c, a),
        2 => (EulerRot::XZY, a, c, b),
        3 => (EulerRot::ZXY, c, a, b),
        4 => (EulerRot::YXZ, b, a, c),
        5 => (EulerRot::XYZ, a, b, c),
        _ => return Err("unsupported FBX Euler order".into()),
    };
    Ok(Quat::from_euler(o, x, y, z))
}
fn local(n: N, animated: Option<[Vec3; 3]>) -> Result<Mat4> {
    let [t, r, s] = animated.unwrap_or_else(|| trs(n));
    let p = |name: &str| vec_prop(n, name, Vec3::ZERO);
    let rp = p("RotationPivot");
    let sp = p("ScalingPivot");
    let order = scalar(n, "RotationOrder", 0.) as usize;
    let rot = rotation(p("PreRotation"), 0)?
        * rotation(r, order)?
        * rotation(p("PostRotation"), 0)?.inverse();
    Ok(Mat4::from_translation(t + p("RotationOffset") + rp)
        * Mat4::from_quat(rot)
        * Mat4::from_translation(-rp + p("ScalingOffset") + sp)
        * Mat4::from_scale(s)
        * Mat4::from_translation(-sp))
}
fn axes(n: N) -> Result<Mat4> {
    let unit = scalar(n, "UnitScaleFactor", 1.) as f32 / 100.;
    let mut rows = [Vec3::ZERO; 3];
    let mut used = BTreeSet::new();
    for (i, (a, s, def, sign)) in [
        ("CoordAxis", "CoordAxisSign", 0, 1),
        ("UpAxis", "UpAxisSign", 1, 1),
        ("FrontAxis", "FrontAxisSign", 2, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let axis = scalar(n, a, def as f64) as usize;
        let sign = scalar(n, s, sign as f64) as f32;
        if axis >= 3 || !used.insert(axis) || sign.abs() != 1. || unit <= 0. {
            return Err("invalid FBX axis or units".into());
        }
        rows[i][axis] = sign * unit;
    }
    Ok(Mat4::from_mat3(
        Mat3::from_cols(rows[0], rows[1], rows[2]).transpose(),
    ))
}
struct Layer {
    values: Vec<f32>,
    indices: Option<Vec<i32>>,
    mapping: String,
    width: usize,
}
impl Layer {
    fn new(n: N, values: &str, index: &str, width: usize) -> Result<Self> {
        let mapping = text_prop(n, "MappingInformationType")
            .ok_or("missing FBX layer mapping")?
            .to_owned();
        let indices = match text_prop(n, "ReferenceInformationType") {
            Some("Direct") => None,
            Some("Index" | "IndexToDirect") => Some(ints(n, index)?.to_vec()),
            _ => return Err("unsupported FBX layer reference".into()),
        };
        Ok(Self {
            values: floats(n, values)?,
            indices,
            mapping,
            width,
        })
    }
    fn get(&self, v: usize, f: usize, c: usize) -> Result<&[f32]> {
        let j = match self.mapping.as_str() {
            "ByVertice" | "ByVertex" | "ByControlPoint" => v,
            "ByPolygon" => f,
            "ByPolygonVertex" => c,
            "AllSame" => 0,
            _ => return Err(format!("unsupported FBX layer mapping {}", self.mapping)),
        };
        let i = if let Some(ids) = &self.indices {
            *ids.get(j).ok_or("FBX layer index out of bounds")? as usize
        } else {
            j
        };
        let start = i
            .checked_mul(self.width)
            .ok_or("FBX layer offset overflow")?;
        self.values
            .get(
                start
                    ..start
                        .checked_add(self.width)
                        .ok_or("FBX layer offset overflow")?,
            )
            .ok_or_else(|| "FBX layer data out of bounds".into())
    }
}
fn geometry(
    g: &Graph,
    id: i64,
    geo: N,
    slots: &[usize],
    warnings: &mut Vec<Value>,
) -> Result<Mesh> {
    let model = g.nodes[&id];
    let mut mesh = Mesh {
        name: label(model).into(),
        ..Default::default()
    };
    let geometric = Mat4::from_scale_rotation_translation(
        vec_prop(model, "GeometricScaling", Vec3::ONE),
        rotation(vec_prop(model, "GeometricRotation", Vec3::ZERO), 0)?,
        vec_prop(model, "GeometricTranslation", Vec3::ZERO),
    );
    let mat = g.basis * g.world(id, &Default::default())? * geometric;
    let normals = mat.inverse().transpose();
    let pos = floats(geo, "Vertices")?;
    if pos.len() % 3 != 0 {
        return Err("invalid FBX vertex array".into());
    }
    mesh.positions = pos
        .chunks_exact(3)
        .map(|p| mat.transform_point3(Vec3::from_slice(p)))
        .collect();
    let ns = child(geo, "LayerElementNormal")
        .map(|n| Layer::new(n, "Normals", "NormalsIndex", 3))
        .transpose()?;
    let layers = |name: &str, values: &str, index: &str, width: usize| -> Result<Vec<Layer>> {
        let mut nodes = geo.children_by_name(name).collect::<Vec<_>>();
        nodes.sort_by_key(|n| integer(n.attributes().first()));
        nodes
            .into_iter()
            .map(|n| Layer::new(n, values, index, width))
            .collect()
    };
    let uvs = layers("LayerElementUV", "UV", "UVIndex", 2)?;
    let colors = layers("LayerElementColor", "Colors", "ColorIndex", 4)?;
    let material = child(geo, "LayerElementMaterial")
        .map(|n| {
            Ok::<_, String>((
                text_prop(n, "MappingInformationType").unwrap_or("AllSame"),
                ints(n, "Materials")?,
            ))
        })
        .transpose()?;
    let mut corner = 0;
    let mut f = Face::default();
    let mut faces = 0;
    for (raw, &ix) in ints(geo, "PolygonVertexIndex")?.iter().enumerate() {
        let v = if ix < 0 { !ix } else { ix } as usize;
        if v >= mesh.positions.len() {
            return Err("FBX position index out of bounds".into());
        }
        f.vertices.push(v);
        if let Some(layer) = &ns {
            f.normals.push(
                normals
                    .transform_vector3(Vec3::from_slice(layer.get(v, faces, raw)?))
                    .normalize_or_zero(),
            );
        }
        if f.uv.is_empty() {
            f.uv.resize(uvs.len(), Vec::new());
        }
        for (coords, layer) in f.uv.iter_mut().zip(&uvs) {
            let a = layer.get(v, faces, raw)?;
            coords.push(Vec2::new(a[0], 1. - a[1]));
        }
        if f.colors.is_empty() {
            f.colors.resize(colors.len(), Vec::new());
        }
        for (ch, layer) in f.colors.iter_mut().zip(&colors) {
            ch.push(Vec4::from_slice(layer.get(v, faces, raw)?));
        }
        corner += 1;
        if ix >= 0 {
            continue;
        }
        let slot = if let Some((mapping, indices)) = material {
            if !matches!(mapping, "AllSame" | "ByPolygon") {
                return Err("unsupported FBX material mapping".into());
            }
            indices
                .get(if mapping == "ByPolygon" { faces } else { 0 })
                .copied()
                .unwrap_or(0)
                .max(0) as usize
        } else {
            0
        };
        f.material = slots
            .get(slot)
            .copied()
            .ok_or("FBX material index outside model slots")?;
        if mat.determinant() < 0. {
            f.vertices.reverse();
            f.normals.reverse();
            for ch in &mut f.uv {
                ch.reverse();
            }
            for ch in &mut f.colors {
                ch.reverse();
            }
        }
        if f.normals.iter().any(|n| !n.is_normalized()) {
            f.normals.clear();
        }
        if corner >= 3
            && f.vertices.iter().collect::<BTreeSet<_>>().len() == corner
            && f.normal(&mesh.positions) != Vec3::ZERO
        {
            mesh.faces
                .insert(format!("f{faces}"), std::mem::take(&mut f));
        } else {
            warnings.push(json!({"code":"degenerate_faces_removed","mesh":mesh.name,"face":faces}));
            f = Face::default();
        }
        faces += 1;
        corner = 0;
    }
    if corner != 0 {
        return Err("unterminated FBX polygon".into());
    }
    Ok(mesh)
}

pub(super) fn joint_local(
    g: &Graph,
    id: i64,
    parent: Option<i64>,
    overrides: &BTreeMap<i64, [Vec3; 3]>,
) -> Result<Mat4> {
    let transform = g.basis * g.world(id, overrides)? * g.basis.inverse();
    let base = match parent {
        Some(p) => g.basis * g.world(p, overrides)? * g.basis.inverse(),
        None => Mat4::IDENTITY,
    };
    Ok(base.inverse() * transform)
}
fn material_slots(
    g: &Graph,
    dir: &ResourceDir,
    a: &mut Asset,
    warnings: &mut Vec<Value>,
) -> Result<BTreeMap<i64, usize>> {
    let mut indices = BTreeMap::new();
    let mut order = Vec::new();
    let mut seen = BTreeSet::new();
    for &(id, _, _) in &g.links {
        if g.nodes.get(&id).is_some_and(|n| n.name() == "Material") && seen.insert(id) {
            order.push(id);
        }
    }
    order.extend(
        g.nodes
            .iter()
            .filter(|(id, n)| n.name() == "Material" && !seen.contains(id))
            .map(|(&id, _)| id),
    );
    for id in order {
        let node = g.nodes[&id];
        let mut mat = super::material(label(node).into());
        if mat.name.is_empty() || a.materials.iter().any(|m| m.name == mat.name) {
            mat.name = format!("Material_{id}");
        }
        let diffuse =
            vec_prop(node, "DiffuseColor", Vec3::ONE) * scalar(node, "DiffuseFactor", 1.) as f32;
        mat.color = diffuse.clamp(Vec3::ZERO, Vec3::ONE).extend(1.).to_array();
        mat.emissive = (vec_prop(node, "EmissiveColor", Vec3::ZERO)
            * scalar(node, "EmissiveFactor", 1.) as f32)
            .max(Vec3::ZERO)
            .to_array();
        for (tex, parent, property) in &g.links {
            if *parent != id {
                continue;
            }
            let Some(texture) = g.nodes.get(tex).filter(|n| n.name() == "Texture") else {
                continue;
            };
            let role = match property.as_str() {
                "DiffuseColor" | "Diffuse" => "color",
                "NormalMap" => "normal",
                "EmissiveColor" => "emissive",
                _ => {
                    warnings.push(json!({"code":"unsupported_fbx_texture_binding","slot":mat.name,"property":property}));
                    continue;
                }
            };
            let video = g.children(*tex, "Video").first().map(|p| p.1);
            let embedded = video
                .and_then(|v| child(v, "Content"))
                .and_then(|n| n.attributes().first())
                .and_then(|a| match a {
                    A::Binary(v) => Some(v.as_slice()),
                    _ => None,
                });
            let path = text_prop(*texture, "RelativeFilename")
                .or_else(|| video.and_then(|v| text_prop(v, "RelativeFilename")))
                .or_else(|| text_prop(*texture, "FileName"))
                .unwrap_or("")
                .replace('\\', "/");
            let key = if let Some(bytes) = embedded {
                let ext = if bytes.starts_with(b"\x89PNG") {
                    "png"
                } else if bytes.starts_with(&[255, 216, 255]) {
                    "jpg"
                } else {
                    "bin"
                };
                let key = format!("fbx_media_{tex}.{ext}");
                a.images.insert(key.clone(), STANDARD.encode(bytes));
                key
            } else if !path.is_empty() {
                // Exporters often store absolute workstation paths even in RelativeFilename. Resolve a
                // portable filename inside the asset root, and never open an absolute media reference.
                let path = if std::path::Path::new(&path).is_absolute()
                    || path.as_bytes().get(1) == Some(&b':')
                {
                    let file = path
                        .rsplit('/')
                        .next()
                        .ok_or("invalid FBX texture filename")?;
                    let local = if path.rsplit('/').nth(1) == Some("textures") {
                        format!("../textures/{file}")
                    } else {
                        file.to_string()
                    };
                    warnings.push(
                        json!({"code":"rebased_fbx_media_reference","texture":file,"local":local}),
                    );
                    local
                } else {
                    path
                };
                match dir.read(&path) {
                    Ok(bytes) => {
                        a.images.insert(path.clone(), STANDARD.encode(bytes));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        warnings.push(
                            json!({"code":"unreadable_texture","slot":mat.name,"texture":path}),
                        );
                    }
                    Err(e) => return Err(format!("FBX texture {path}: {e}")),
                }
                path
            } else {
                warnings.push(json!({"code":"missing_fbx_texture","slot":mat.name}));
                continue;
            };
            mat.textures.insert(
                role.into(),
                Binding {
                    path: key,
                    channel: 0,
                },
            );
        }
        indices.insert(id, a.materials.len());
        a.materials.push(mat);
    }
    Ok(indices)
}
fn cluster_weights(
    g: &Graph,
    geo: i64,
    mesh: &mut Mesh,
    bones: &BTreeMap<i64, usize>,
    binds: &[Mat4],
    warnings: &mut Vec<Value>,
) -> Result<()> {
    let skins = g
        .children(geo, "Deformer")
        .into_iter()
        .filter(|(_, n)| class(*n) == "Skin")
        .collect::<Vec<_>>();
    if skins.is_empty() {
        return Ok(());
    }
    mesh.weights.resize(mesh.positions.len(), BTreeMap::new());
    mesh.inverse_binds = binds.iter().map(|m| m.inverse()).collect();
    let mut fallback = None;
    for (skin, _) in skins {
        for (cluster, n) in g.children(skin, "Deformer") {
            if class(n) != "Cluster" {
                continue;
            }
            let (id, _) = g
                .children(cluster, "Model")
                .into_iter()
                .next()
                .ok_or("skin cluster without bone")?;
            let j = *bones.get(&id).ok_or("unknown cluster bone")?;
            fallback.get_or_insert(j);
            if child(n, "TransformLink").is_some() {
                let raw = floats(n, "TransformLink")?;
                let raw: [f32; 16] = raw.try_into().map_err(|_| "invalid FBX cluster matrix")?;
                let world = g.basis * Mat4::from_cols_array(&raw) * g.basis.inverse();
                mesh.inverse_binds[j] = world.inverse();
            }
            if child(n, "Indexes").is_none() {
                continue;
            }
            let v = ints(n, "Indexes")?;
            let ws = floats(n, "Weights")?;
            if v.len() != ws.len() {
                return Err("FBX cluster weight count mismatch".into());
            }
            for (&v, w) in v.iter().zip(ws) {
                if !w.is_finite() || w < 0. {
                    return Err("invalid FBX skin weight".into());
                }
                if w > 0. {
                    *mesh
                        .weights
                        .get_mut(v as usize)
                        .ok_or("invalid FBX skin vertex")?
                        .entry(j)
                        .or_default() += w;
                }
            }
        }
    }
    let mut discarded = 0f32;
    let mut truncated = 0;
    let mut unweighted = 0;
    for weights in &mut mesh.weights {
        if weights.len() > 4 {
            let mut strongest: Vec<_> = weights.iter().map(|(&i, &w)| (i, w)).collect();
            strongest.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            discarded = discarded.max(strongest[4].1);
            truncated += 1;
            *weights = strongest.into_iter().take(4).collect();
        }
        if weights.is_empty() {
            weights.insert(fallback.ok_or("empty FBX skin")?, 1.);
            unweighted += 1;
        }
        crate::blender::normalize(weights)?;
    }
    if truncated > 0 {
        warnings.push(json!({"code":"retained_four_influences","mesh":mesh.name,"vertices":truncated,"largest_discarded_weight":discarded}));
    }
    if unweighted > 0 {
        warnings
            .push(json!({"code":"unweighted_vertices_bound","mesh":mesh.name,"count":unweighted}));
    }
    Ok(())
}

pub fn import(
    bytes: &[u8],
    dir: &ResourceDir,
    name: &str,
    warnings: &mut Vec<Value>,
) -> Result<Asset> {
    let tree = AnyTree::from_seekable_reader(Cursor::new(bytes))
        .map_err(|e| format!("binary FBX: {e}"))?;
    let AnyTree::V7400(version, tree, _) = tree else {
        return Err("unsupported FBX binary version".into());
    };
    if version.major_minor() < (7, 1) {
        return Err("binary FBX 7.1 or newer required".into());
    }
    let root = tree.root();
    let objects = child(root, "Objects").ok_or("missing FBX Objects")?;
    let mut graph = Graph {
        nodes: BTreeMap::new(),
        links: Vec::new(),
        parent: BTreeMap::new(),
        basis: axes(child(root, "GlobalSettings").ok_or("missing FBX global settings")?)?,
    };
    for node in objects.children() {
        if let Some(id) = integer(node.attributes().first()) {
            if graph.nodes.insert(id, node).is_some() {
                return Err("duplicate FBX object id".into());
            }
        }
    }
    for c in child(root, "Connections")
        .ok_or("missing FBX connections")?
        .children_by_name("C")
    {
        let vals = c.attributes();
        let src = integer(vals.get(1)).ok_or("invalid FBX connection")?;
        let dst = integer(vals.get(2)).ok_or("invalid FBX connection")?;
        graph
            .links
            .push((src, dst, string(vals.get(3)).unwrap_or("").into()));
        if graph.nodes.get(&src).is_some_and(|n| n.name() == "Model")
            && graph.nodes.get(&dst).is_some_and(|n| n.name() == "Model")
        {
            if graph.parent.insert(src, dst).is_some() {
                return Err("multiple parents for FBX model".into());
            }
        }
    }
    let g = &graph;
    let mut out = super::asset(name);
    let materials = material_slots(g, dir, &mut out, warnings)?;
    let mut joint_ids: BTreeSet<_> = g
        .nodes
        .iter()
        .filter(|(_, n)| n.name() == "Model" && class(**n) == "LimbNode")
        .map(|(&id, _)| id)
        .collect();
    for (&id, _) in g
        .nodes
        .iter()
        .filter(|(_, n)| n.name() == "Deformer" && class(**n) == "Cluster")
    {
        joint_ids.extend(g.children(id, "Model").into_iter().map(|p| p.0));
    }
    let mut parents = BTreeMap::new();
    for &id in &joint_ids {
        let mut p = g.parent.get(&id).copied();
        let mut seen = BTreeSet::new();
        while let Some(i) = p {
            if !seen.insert(i) {
                return Err("cyclic FBX joint hierarchy".into());
            }
            if joint_ids.contains(&i) {
                break;
            }
            p = g.parent.get(&i).copied();
        }
        parents.insert(id, p);
    }
    let mut bones = BTreeMap::new();
    while bones.len() < joint_ids.len() {
        let prev = bones.len();
        for &id in &joint_ids {
            if bones.contains_key(&id) || parents[&id].is_some_and(|p| !bones.contains_key(&p)) {
                continue;
            }
            let local = joint_local(g, id, parents[&id], &Default::default())?;
            let (scale, rotation, translation) = local.to_scale_rotation_translation();
            let name = label(g.nodes[&id]).to_string();
            let index = out.bones.len();
            out.bones.push(Bone {
                name,
                parent: parents[&id].map(|i| bones[&i]),
                translation,
                rotation: rotation.normalize(),
                scale,
            });
            bones.insert(id, index);
        }
        if prev == bones.len() {
            return Err("cyclic FBX joints".into());
        }
    }
    let binds = out.bind_matrices();
    for (&id, &n) in g.nodes.iter().filter(|(_, n)| n.name() == "Model") {
        if label(n).starts_with("SOCKET_") {
            let p = g.parent.get(&id).copied().filter(|p| bones.contains_key(p));
            let local = joint_local(g, id, p, &Default::default())?;
            let (scale, rotation, translation) = local.to_scale_rotation_translation();
            out.sockets.insert(
                label(n)[7..].into(),
                Socket {
                    parent: p.map(|p| out.bones[bones[&p]].name.clone()),
                    translation,
                    rotation,
                    scale,
                },
            );
        }
        for (gid, geo) in g.children(id, "Geometry") {
            if class(geo) != "Mesh" {
                warnings.push(json!({"code":"dropped_fbx_geometry","class":class(geo)}));
                continue;
            }
            let mut slots: Vec<_> = g
                .children(id, "Material")
                .into_iter()
                .map(|(id, _)| materials[&id])
                .collect();
            if slots.is_empty() {
                let i = out
                    .materials
                    .iter()
                    .position(|m| m.name == "Default")
                    .unwrap_or_else(|| {
                        out.materials.push(super::material("Default".into()));
                        out.materials.len() - 1
                    });
                slots.push(i);
            }
            let mut m = geometry(g, id, geo, &slots, warnings)?;
            if out.meshes.iter().any(|x| x.name == m.name) {
                m.name = format!("{}_{gid}", m.name);
            }
            cluster_weights(g, gid, &mut m, &bones, &binds, warnings)?;
            out.meshes.push(m);
        }
    }
    super::fbx_motion::import(g, &bones, &parents, &mut out, warnings)?;
    if out.uses_v3_features() {
        out.version = 3;
    }
    out.validate()?;
    Ok(out)
}
