use super::*;
use hullyeah_core::{bvh::TriBvh, math::Vec3 as HVec, mesh::Mesh as HMesh};
pub(super) fn hvec(p: Vec3) -> HVec {
    HVec::new(p.x as f64, p.y as f64, p.z as f64)
}
pub(super) fn vec3(p: HVec) -> Vec3 {
    Vec3::new(p.x as f32, p.y as f32, p.z as f32)
}
pub(super) struct Surface {
    pub mesh: HMesh,
    tree: TriBvh,
    refs: Vec<(String, [usize; 3])>,
}
impl Surface {
    pub fn new(m: &Mesh) -> Result<Self> {
        let mut mesh = HMesh::new(&m.name);
        mesh.verts = m.positions.iter().copied().map(hvec).collect();
        let mut refs = Vec::new();
        for (id, f) in &m.faces {
            for tri in f.triangles(&m.positions)? {
                refs.push((id.clone(), tri));
                mesh.tris.push(tri.map(|j| f.vertices[j]));
            }
        }
        if refs.is_empty() {
            return Err("empty projection surface".into());
        }
        let tree = TriBvh::build(&mesh);
        Ok(Self { mesh, tree, refs })
    }
    pub fn closest(&self, p: Vec3) -> Result<(Vec3, Vec3, usize, [f32; 3])> {
        let (q, n, i, w, _) = self
            .tree
            .closest_point_bary(hvec(p))
            .ok_or("empty projection surface")?;
        Ok((vec3(q), vec3(n), i, w.map(|v| v as f32)))
    }
    fn weights(&self, m: &Mesh, p: Vec3) -> Result<(String, [usize; 3], [f32; 3])> {
        let (_, _, i, w) = self.closest(p)?;
        let (id, t) = &self.refs[i];
        Ok((id.clone(), t.map(|j| m.faces[id].vertices[j]), w))
    }
}
pub(super) fn transfer(src: &Mesh, surface: &Surface, out: &mut Mesh) -> Result<()> {
    out.inverse_binds = src.inverse_binds.clone();
    out.morph_defaults = src.morph_defaults.clone();
    for key in src.morphs.keys() {
        out.morphs.insert(key.clone(), Morph::default());
    }
    for (i, &p) in out.positions.iter().enumerate() {
        let (_, vs, w) = surface.weights(src, p)?;
        if !src.weights.is_empty() {
            let mut weights = BTreeMap::new();
            for j in 0..3 {
                for (b, v) in &src.weights[vs[j]] {
                    *weights.entry(*b).or_insert(0.) += v * w[j];
                }
            }
            let mut top: Vec<_> = weights.into_iter().filter(|(_, w)| *w > 0.).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            top.truncate(4);
            let sum: f32 = top.iter().map(|p| p.1).sum();
            out.weights
                .push(top.into_iter().map(|(b, v)| (b, v / sum)).collect());
        }
        for (key, morph) in &src.morphs {
            let d: Vec3 = (0..3)
                .filter_map(|j| Some(*morph.positions.get(&vs[j])? * w[j]))
                .sum();
            if d != Vec3::ZERO {
                out.morphs.get_mut(key).unwrap().positions.insert(i, d);
            }
        }
    }
    for (id, f) in &mut out.faces {
        let center =
            f.vertices.iter().map(|&v| out.positions[v]).sum::<Vec3>() / f.vertices.len() as f32;
        let (_, _, ti, _) = surface.closest(center)?;
        let (from, _) = &surface.refs[ti];
        let original = &src.faces[from];
        f.material = original.material;
        // Choose one source face to keep split attributes on the same side of a seam.
        // Its corners can occupy different triangles of an n-gon.
        let tris = original.triangles(&src.positions)?;
        let weights: Vec<_> = f
            .vertices
            .iter()
            .map(|&v| {
                let p = hvec(out.positions[v]);
                tris.iter()
                    .map(|t| {
                        let [a, b, c] = t.map(|j| hvec(src.positions[original.vertices[j]]));
                        let (q, u, v, w) = hullyeah_core::bvh::closest_pt_on_tri(p, a, b, c);
                        ((q - p).len_sq(), (*t, [u as f32, v as f32, w as f32]))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap()
                    .1
            })
            .collect();
        f.uv = original
            .uv
            .iter()
            .map(|ch| {
                weights
                    .iter()
                    .map(|(t, w)| (0..3).map(|j| ch[t[j]] * w[j]).sum())
                    .collect()
            })
            .collect();
        f.colors = original
            .colors
            .iter()
            .map(|ch| {
                weights
                    .iter()
                    .map(|(t, w)| {
                        (0..3)
                            .map(|j| ch[t[j]] * w[j])
                            .sum::<Vec4>()
                            .clamp(Vec4::ZERO, Vec4::ONE)
                    })
                    .collect()
            })
            .collect();
        let normal = f.normal(&out.positions);
        let sign = if normal.dot(original.normal(&src.positions)) < 0. {
            -1.
        } else {
            1.
        };
        if !original.normals.is_empty() {
            f.normals = weights
                .iter()
                .map(|(t, w)| {
                    (0..3)
                        .map(|j| original.normals[t[j]] * (sign * w[j]))
                        .sum::<Vec3>()
                        .try_normalize()
                        .unwrap_or(normal)
                })
                .collect();
        }
        for (key, mo) in &src.morphs {
            if let Some(ns) = mo.normals.get(from) {
                let n = weights
                    .iter()
                    .map(|(t, w)| (0..3).map(|j| ns[t[j]] * (sign * w[j])).sum())
                    .collect();
                out.morphs
                    .get_mut(key)
                    .unwrap()
                    .normals
                    .insert(id.clone(), n);
            }
        }
    }
    // Remapped corners can share positions while keeping different UVs.
    for (e, uses) in out.edges() {
        if uses.len() == 2 {
            let (id, i) = &uses[0];
            let (jd, j) = &uses[1];
            let (a, b) = (&out.faces[id], &out.faces[jd]);
            let ka = (*i + 1) % a.vertices.len();
            let kb = (*j + 1) % b.vertices.len();
            if a.uv
                .iter()
                .zip(&b.uv)
                .any(|(u, v)| u[*i].distance(v[kb]) > 1e-5 || u[ka].distance(v[*j]) > 1e-5)
            {
                out.seams.insert(e);
            }
        }
    }
    Ok(())
}
pub(super) fn raw(name: String, positions: Vec<Vec3>, tris: &[[usize; 3]]) -> Mesh {
    Mesh {
        name,
        positions,
        faces: tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    format!("f{i}"),
                    Face {
                        vertices: t.to_vec(),
                        ..Default::default()
                    },
                )
            })
            .collect(),
        ..Default::default()
    }
}
pub(super) fn replace_part(
    m: &mut Mesh,
    selected: &BTreeSet<String>,
    new: &Mesh,
    prefix: &str,
) -> Result<()> {
    let keep: BTreeSet<_> = m
        .faces
        .keys()
        .filter(|id| !selected.contains(*id))
        .cloned()
        .collect();
    let mut out = if keep.is_empty() {
        Mesh {
            name: m.name.clone(),
            ..Default::default()
        }
    } else {
        submesh(m, &keep)?
    };
    append(&mut out, new, prefix)?;
    *m = out;
    Ok(())
}
pub(super) fn remesh(
    m: &mut Mesh,
    s: &BTreeSet<String>,
    cell: f32,
    smooth: usize,
    project: bool,
) -> Result<()> {
    let src = submesh(m, s)?;
    let surface = Surface::new(&src)?;
    let bb = surface.mesh.aabb().size();
    let extent = bb.x.max(bb.y).max(bb.z);
    let res = (extent / cell as f64).round() as usize;
    if cell <= 0. || !(16..=160).contains(&res) || smooth > 100 {
        return Err(format!("cell size must give 16..160 voxels on longest axis ({extent} m); smoothing allows 0..100 passes"));
    }
    let mut rebuilt = surface.mesh.clone();
    hullyeah_core::voxel::voxel_remesh(&mut rebuilt, res, smooth, project);
    let mut out = raw(
        m.name.clone(),
        rebuilt.verts.into_iter().map(vec3).collect(),
        &rebuilt.tris,
    );
    transfer(&src, &surface, &mut out)?;
    replace_part(m, s, &out, "remesh_")
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boolean {
    Union,
    Difference,
    Intersection,
}
pub(super) fn boolean(
    m: &mut Mesh,
    s: &BTreeSet<String>,
    target: &Mesh,
    mode: Boolean,
) -> Result<()> {
    use boolmesh::prelude::*;
    fn manifold(m: &HMesh) -> Result<Manifold> {
        Manifold::new(
            &m.verts
                .iter()
                .flat_map(|v| [v.x, v.y, v.z])
                .collect::<Vec<_>>(),
            &m.tris.iter().flatten().copied().collect::<Vec<_>>(),
        )
    }
    let src = submesh(m, s)?;
    let a = Surface::new(&src)?;
    let b = Surface::new(target)?;
    let op = match mode {
        Boolean::Union => OpType::Add,
        Boolean::Difference => OpType::Subtract,
        Boolean::Intersection => OpType::Intersect,
    };
    let result = compute_boolean(&manifold(&a.mesh)?, &manifold(&b.mesh)?, op)?;
    if result.nf == 0 {
        let keep: BTreeSet<_> = m
            .faces
            .keys()
            .filter(|id| !s.contains(*id))
            .cloned()
            .collect();
        if keep.is_empty() {
            return Err("boolean would leave an empty mesh".into());
        }
        *m = submesh(m, &keep)?;
        return Ok(());
    }
    let tris: Vec<_> = result
        .hs
        .chunks_exact(3)
        .map(|h| [h[0].tail, h[1].tail, h[2].tail])
        .collect();
    let mut out = raw(
        m.name.clone(),
        result
            .ps
            .iter()
            .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32))
            .collect(),
        &tris,
    );
    let mut combined = src;
    append(&mut combined, target, "boolean_operand_")?;
    let surface = Surface::new(&combined)?;
    transfer(&combined, &surface, &mut out)?;
    replace_part(m, s, &out, "boolean_")
}
