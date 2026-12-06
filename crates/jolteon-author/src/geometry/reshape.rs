use super::*;
#[derive(Default, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    #[default]
    Both,
    Positive,
    Negative,
}

fn loops(m: &Mesh, edges: &BTreeSet<[usize; 2]>) -> Result<Vec<Vec<usize>>> {
    let mut next = BTreeMap::new();
    for (e, uses) in m.edges() {
        if uses.len() != 1 || !edges.contains(&e) {
            continue;
        }
        let (id, i) = &uses[0];
        let f = &m.faces[id];
        let a = f.vertices[*i];
        let b = f.vertices[(i + 1) % f.vertices.len()];
        if next.insert(b, a).is_some() {
            return Err("boundary branches; select one closed loop".into());
        }
    }
    let mut result = Vec::new();
    while let Some((&start, _)) = next.first_key_value() {
        let mut pts = vec![start];
        let mut v = start;
        while let Some(q) = next.remove(&v) {
            v = q;
            if v == start {
                break;
            }
            pts.push(v);
        }
        if v == start && pts.len() >= 3 {
            result.push(pts);
        }
    }
    Ok(result)
}
pub(super) fn fill(
    m: &mut Mesh,
    edges: &BTreeSet<[usize; 2]>,
    max: usize,
    prefix: &str,
) -> Result<()> {
    for (i, vs) in loops(m, edges)?.into_iter().enumerate() {
        if vs.len() > max {
            continue;
        }
        let name = format!("{prefix}_{i}");
        if m.faces.contains_key(&name) {
            return Err(format!("face {name} already exists"));
        }
        let adjacent = m.edges();
        let (id, _) = &adjacent[&edge(vs[0], vs[1])][0];
        let template = m.faces[id].clone();
        generate::face(m, name.clone(), vs, None);
        let f = m.faces.get_mut(&name).unwrap();
        let uv = f.uv[0].clone();
        f.material = template.material;
        f.uv = vec![uv; template.uv.len()];
        f.colors = vec![vec![Vec4::ONE; f.vertices.len()]; template.colors.len()];
        let vertices = f.vertices.clone();
        for (j, &v) in vertices.iter().enumerate() {
            let e = edge(v, vertices[(j + 1) % vertices.len()]);
            let (id, _) = &adjacent[&e][0];
            let source = &m.faces[id];
            let k = source.vertices.iter().position(|u| *u == v).unwrap();
            let colors: Vec<_> = source.colors.iter().map(|c| c[k]).collect();
            let dest = m.faces.get_mut(&name).unwrap();
            for (i, value) in colors.into_iter().enumerate() {
                dest.colors[i][j] = value;
            }
        }
    }
    Ok(())
}
fn cap_cut(m: &mut Mesh, edges: &BTreeSet<[usize; 2]>, normal: Vec3) -> Result<()> {
    let rings = loops(m, edges)?;
    if rings.len() < 2 {
        return fill(m, edges, usize::MAX, "cut_cap");
    }
    let u = normal.any_orthonormal_vector();
    let v = normal.cross(u);
    let points: Vec<Vec<Vec2>> = rings
        .iter()
        .map(|r| {
            r.iter()
                .map(|&i| Vec2::new(m.positions[i].dot(u), m.positions[i].dot(v)))
                .collect()
        })
        .collect();
    let inside = |p: Vec2, ring: &[Vec2]| {
        let mut hits = false;
        for (i, &a) in ring.iter().enumerate() {
            let b = ring[(i + 1) % ring.len()];
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                hits = !hits;
            }
        }
        hits
    };
    let depth: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, r)| {
            points
                .iter()
                .enumerate()
                .filter(|(j, b)| i != *j && inside(r[0], b))
                .count()
        })
        .collect();
    if depth.iter().all(|d| *d == 0) {
        return fill(m, edges, usize::MAX, "cut_cap");
    }
    let adjacent = m.edges();
    for (i, ring) in rings.iter().enumerate().filter(|(i, _)| depth[*i] % 2 == 0) {
        let mut vertices = ring.clone();
        let mut holes = Vec::new();
        for (j, h) in rings.iter().enumerate() {
            if depth[j] == depth[i] + 1 && inside(points[j][0], &points[i]) {
                holes.push(vertices.len());
                vertices.extend(h);
            }
        }
        let coords: Vec<_> = vertices
            .iter()
            .flat_map(|&k| [m.positions[k].dot(u) as f64, m.positions[k].dot(v) as f64])
            .collect();
        let material = m.faces[&adjacent[&edge(ring[0], ring[1])][0].0].material;
        let mut corners = BTreeMap::new();
        for r in &rings {
            for (j, &k) in r.iter().enumerate() {
                let f = &m.faces[&adjacent[&edge(k, r[(j + 1) % r.len()])][0].0];
                let c = f.vertices.iter().position(|&v| v == k).unwrap();
                corners.insert(
                    k,
                    (
                        f.uv.len(),
                        f.colors.iter().map(|ch| ch[c]).collect::<Vec<_>>(),
                    ),
                );
            }
        }
        let indices = earcutr::earcut(&coords, &holes, 2).map_err(|e| e.to_string())?;
        for (j, t) in indices.chunks_exact(3).enumerate() {
            let id = format!("cut_cap_{i}_{j}");
            if m.faces.contains_key(&id) {
                return Err("cut cap name conflict".into());
            }
            let mut vs: Vec<_> = t.iter().map(|&k| vertices[k]).collect();
            if (m.positions[vs[1]] - m.positions[vs[0]])
                .cross(m.positions[vs[2]] - m.positions[vs[0]])
                .dot(normal)
                < 0.
            {
                vs.reverse();
            }
            let uv: Vec<_> = vs
                .iter()
                .map(|&k| Vec2::new(m.positions[k].dot(u), m.positions[k].dot(v)))
                .collect();
            let attrs = &corners[&vs[0]];
            let colors = (0..attrs.1.len())
                .map(|ch| vs.iter().map(|k| corners[k].1[ch]).collect())
                .collect();
            m.faces.insert(
                id,
                Face {
                    material,
                    uv: vec![uv; attrs.0],
                    colors,
                    vertices: vs,
                    ..Default::default()
                },
            );
        }
    }
    Ok(())
}
pub(super) fn solidify(m: &mut Mesh, ids: &BTreeSet<String>, thickness: f32) -> Result<()> {
    if thickness == 0. || !thickness.is_finite() {
        return Err("shell thickness must be finite and nonzero".into());
    }
    let mut inner = submesh(m, ids)?;
    let start = m.positions.len();
    let bound: Vec<_> = inner
        .edges()
        .into_values()
        .filter(|u| u.len() == 1)
        .map(|u| u[0].clone())
        .collect();
    let mut dirs = vec![Vec3::ZERO; inner.positions.len()];
    let original_ids: BTreeSet<_> = ids
        .iter()
        .flat_map(|id| m.faces[id].vertices.iter().copied())
        .collect();
    let original: Vec<_> = original_ids.into_iter().collect();
    for f in inner.faces.values() {
        let n = f.normal(&inner.positions);
        for &v in &f.vertices {
            dirs[v] += n;
        }
    }
    for (p, n) in inner.positions.iter_mut().zip(dirs) {
        *p -= thickness * n.normalize_or_zero();
    }
    for id in ids {
        flip(&mut inner, id);
    }
    append(m, &inner, "shell_")?;
    let mut shell_faces: Vec<_> = ids
        .iter()
        .flat_map(|id| [id.clone(), format!("shell_{id}")])
        .collect();
    for (i, (id, j)) in bound.into_iter().enumerate() {
        let f = &m.faces[&id];
        let k = (j + 1) % f.vertices.len();
        let (a, b) = (f.vertices[j], f.vertices[k]);
        let (ia, ib) = (
            original.binary_search(&a).unwrap(),
            original.binary_search(&b).unwrap(),
        );
        let mut rim = face_corners(f, &[k, j, j, k]);
        rim.vertices = vec![b, a, start + ia, start + ib];
        rim.normals.clear();
        let w = m.positions[a].distance(m.positions[b]);
        for ch in &mut rim.uv {
            *ch = vec![
                Vec2::ZERO,
                Vec2::X * w,
                Vec2::new(w, thickness.abs()),
                Vec2::Y * thickness.abs(),
            ];
        }
        let key = format!("rim_{i}");
        shell_faces.push(key.clone());
        if m.faces.insert(key, rim).is_some() {
            return Err("rim name conflict".into());
        }
    }
    if thickness < 0. {
        for id in shell_faces {
            flip(m, &id);
        }
    }
    Ok(())
}

fn interpolated_vertex(m: &mut Mesh, a: usize, b: usize, t: f32) -> usize {
    let i = m.positions.len();
    m.positions.push(m.positions[a].lerp(m.positions[b], t));
    if !m.weights.is_empty() {
        let mut w = m.weights[a].clone();
        for v in w.values_mut() {
            *v *= 1. - t;
        }
        for (&j, &v) in &m.weights[b] {
            *w.entry(j).or_default() += t * v;
        }
        let mut top: Vec<_> = w.into_iter().filter(|(_, v)| *v > 0.).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(4);
        let total: f32 = top.iter().map(|p| p.1).sum();
        m.weights
            .push(top.into_iter().map(|(j, v)| (j, v / total)).collect());
    }
    for mo in m.morphs.values_mut() {
        let d = mo
            .positions
            .get(&a)
            .copied()
            .unwrap_or_default()
            .lerp(mo.positions.get(&b).copied().unwrap_or_default(), t);
        if d != Vec3::ZERO {
            mo.positions.insert(i, d);
        }
    }
    i
}
pub(super) fn bisect(
    m: &mut Mesh,
    s: &Selection,
    normal: Vec3,
    offset: f32,
    keep: Side,
    cap: bool,
) -> Result<()> {
    let n = normal.try_normalize().ok_or("zero bisect normal")?;
    let mut intersections = BTreeMap::new();
    let mut cut = BTreeSet::new();
    for id in &s.faces {
        let src = m.faces.remove(id).unwrap();
        let dots: Vec<_> = src
            .vertices
            .iter()
            .map(|&v| n.dot(m.positions[v]) - offset)
            .collect();
        let old_normals: BTreeMap<_, _> = m
            .morphs
            .iter_mut()
            .filter_map(|(key, v)| Some((key.clone(), v.normals.remove(id)?)))
            .collect();
        for sign in [1., -1.] {
            if (sign > 0. && keep == Side::Negative) || (sign < 0. && keep == Side::Positive) {
                continue;
            }
            if sign < 0. && keep == Side::Both && dots.iter().all(|d| d.abs() < 1e-6) {
                continue;
            }
            let mut samples = Vec::new();
            for j in 0..src.vertices.len() {
                let k = (j + 1) % src.vertices.len();
                let (a, b) = (src.vertices[j], src.vertices[k]);
                let (da, db) = (dots[j], dots[k]);
                if da * sign >= -1e-6 {
                    samples.push((a, j, j, 0.));
                }
                if (da > 1e-6 && db < -1e-6) || (da < -1e-6 && db > 1e-6) {
                    let t = da / (da - db);
                    let e = edge(a, b);
                    let v = *intersections
                        .entry(e)
                        .or_insert_with(|| interpolated_vertex(m, a, b, t));
                    samples.push((v, j, k, t));
                }
            }
            if samples.len() < 3 {
                continue;
            }
            let key = if keep == Side::Both && sign < 0. && m.faces.contains_key(id) {
                format!("{id}_negative")
            } else {
                id.clone()
            };
            if m.faces.contains_key(&key) {
                return Err("bisect face name conflict".into());
            }
            let mut f = Face {
                material: src.material,
                vertices: samples.iter().map(|s| s.0).collect(),
                ..Default::default()
            };
            f.uv = src
                .uv
                .iter()
                .map(|ch| {
                    samples
                        .iter()
                        .map(|&(_, a, b, t)| ch[a].lerp(ch[b], t))
                        .collect()
                })
                .collect();
            f.colors = src
                .colors
                .iter()
                .map(|ch| {
                    samples
                        .iter()
                        .map(|&(_, a, b, t)| ch[a].lerp(ch[b], t))
                        .collect()
                })
                .collect();
            if !src.normals.is_empty() {
                f.normals = samples
                    .iter()
                    .map(|&(_, a, b, t)| {
                        src.normals[a]
                            .lerp(src.normals[b], t)
                            .try_normalize()
                            .unwrap_or(src.normals[a])
                    })
                    .collect();
            }
            for mo in &old_normals {
                let (ns_key, ns) = mo;
                m.morphs.get_mut(ns_key).unwrap().normals.insert(
                    key.clone(),
                    samples
                        .iter()
                        .map(|&(_, a, b, t)| ns[a].lerp(ns[b], t))
                        .collect(),
                );
            }
            for (j, &a) in f.vertices.iter().enumerate() {
                let b = f.vertices[(j + 1) % f.vertices.len()];
                if (n.dot(m.positions[a]) - offset).abs() < 1e-5
                    && (n.dot(m.positions[b]) - offset).abs() < 1e-5
                {
                    cut.insert(edge(a, b));
                }
            }
            m.faces.insert(key, f);
        }
    }
    for (e, v) in intersections {
        if m.seams.remove(&e) {
            m.seams.extend([edge(e[0], v), edge(v, e[1])]);
        }
    }
    let live = m.edges();
    m.seams.retain(|e| live.contains_key(e));
    if cap && keep != Side::Both {
        cap_cut(m, &cut, if keep == Side::Positive { -n } else { n })?;
    }
    let ids = m.faces.keys().cloned().collect();
    *m = submesh(m, &ids)?;
    Ok(())
}
pub(super) fn bevel(m: &mut Mesh, sel: &Selection, width: f32, segments: usize) -> Result<()> {
    if !width.is_finite() || width <= 0. || !(1..=64).contains(&segments) {
        return Err("bevel needs positive width and 1..64 segments".into());
    }
    let edges = m.edges();
    let selected: BTreeSet<_> = sel
        .edges
        .iter()
        .filter(|e| {
            let u = &edges[*e];
            u.len() == 2
                && m.faces[&u[0].0]
                    .normal(&m.positions)
                    .dot(m.faces[&u[1].0].normal(&m.positions))
                    < 1. - 1e-6
        })
        .copied()
        .collect();
    if selected.is_empty() {
        return Ok(());
    }
    let affected: BTreeSet<_> = selected.iter().flatten().copied().collect();
    let touched: BTreeSet<_> = m
        .faces
        .iter()
        .filter(|(_, f)| f.vertices.iter().any(|v| affected.contains(v)))
        .map(|(id, _)| id.clone())
        .collect();
    // Generate patches on complete connected components so their outer vertices stay shared.
    let all = m.faces.keys().cloned().collect();
    let part_ids = islands(m, &all)
        .into_iter()
        .filter(|part| !part.is_disjoint(&touched))
        .flatten()
        .collect();
    let src = submesh(m, &part_ids)?;
    let first = src.faces.keys().next().unwrap();
    let prefix: String = first
        .char_indices()
        .take_while(|(i, c)| {
            src.faces
                .keys()
                .all(|id| id.get(*i..).is_some_and(|s| s.starts_with(*c)))
        })
        .map(|(_, c)| c)
        .collect();
    let orig: Vec<_> = part_ids
        .iter()
        .flat_map(|id| m.faces[id].vertices.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let selected: BTreeSet<_> = selected
        .iter()
        .map(|e| e.map(|v| orig.binary_search(&v).unwrap()))
        .collect();
    let mut out = Mesh::default();
    let mut grid = BTreeMap::new();
    let mut owners = Vec::new();
    let mut corner = BTreeMap::new();
    fn vertex(
        out: &mut Mesh,
        grid: &mut BTreeMap<(usize, [i64; 3]), usize>,
        owners: &mut Vec<usize>,
        v: usize,
        p: Vec3,
    ) -> usize {
        *grid
            .entry((v, (p.as_dvec3() * 1e7).round().as_i64vec3().to_array()))
            .or_insert_with(|| {
                owners.push(v);
                out.positions.push(p);
                out.positions.len() - 1
            })
    }
    for (id, f) in &src.faces {
        let n = f.normal(&src.positions);
        let len = f.vertices.len();
        let mut vs = Vec::new();
        for (j, &v) in f.vertices.iter().enumerate() {
            let a = f.vertices[(j + len - 1) % len];
            let b = f.vertices[(j + 1) % len];
            let p = src.positions[v];
            let prev = (p - src.positions[a]).normalize();
            let next = (src.positions[b] - p).normalize();
            let u = n.cross(prev);
            let w = n.cross(next);
            let da = if selected.contains(&edge(a, v)) {
                width
            } else {
                0.
            };
            let db = if selected.contains(&edge(v, b)) {
                width
            } else {
                0.
            };
            let k = u.dot(w);
            let denom = 1. - k * k;
            let delta = if denom.abs() < 1e-7 {
                u * da
            } else {
                u * ((da - k * db) / denom) + w * ((db - k * da) / denom)
            };
            let idx = vertex(&mut out, &mut grid, &mut owners, v, p + delta);
            corner.insert((id.clone(), v), idx);
            vs.push(idx);
        }
        out.faces.insert(
            id.clone(),
            Face {
                vertices: vs,
                ..Default::default()
            },
        );
    }
    for (e, uses) in src.edges() {
        if !selected.contains(&e) {
            continue;
        }
        let (id, j) = &uses[0];
        let other = &uses[1].0;
        let f = &src.faces[id];
        let a = f.vertices[*j];
        let b = f.vertices[(*j + 1) % f.vertices.len()];
        let mut previous = [corner[&(id.clone(), a)], corner[&(id.clone(), b)]];
        let start = previous.map(|i| out.positions[i]);
        let end = [corner[&(other.clone(), a)], corner[&(other.clone(), b)]];
        for step in 1..=segments {
            let t = step as f32 / segments as f32;
            let mut current = end;
            if step < segments {
                for (k, v) in [a, b].into_iter().enumerate() {
                    let p = start[k] * (1. - t).powi(2)
                        + src.positions[v] * 2. * t * (1. - t)
                        + out.positions[end[k]] * t * t;
                    current[k] = vertex(&mut out, &mut grid, &mut owners, v, p);
                }
            }
            let name = format!("{prefix}bevel_{}_{}_{}", e[0], e[1], step);
            if out
                .faces
                .insert(
                    name,
                    Face {
                        vertices: vec![previous[1], previous[0], current[0], current[1]],
                        ..Default::default()
                    },
                )
                .is_some()
            {
                return Err("bevel name conflict".into());
            }
            previous = current;
        }
    }
    // On unselected edges, the two incident faces can acquire distinct trimmed endpoints.
    let mut collapse = BTreeMap::new();
    for (e, uses) in src.edges() {
        if uses.len() != 2 || selected.contains(&e) {
            continue;
        }
        for &v in &e {
            let a = corner[&(uses[0].0.clone(), v)];
            let b = corner[&(uses[1].0.clone(), v)];
            if out.positions[a].distance(out.positions[b]) < width * 1e-4 + 1e-7 {
                if a != b {
                    collapse.insert(a.max(b), a.min(b));
                }
            } else if out.positions[a] == src.positions[v] {
                collapse.insert(a, b);
            } else if out.positions[b] == src.positions[v] {
                collapse.insert(b, a);
            }
        }
    }
    for f in out.faces.values_mut() {
        for v in &mut f.vertices {
            if let Some(&i) = collapse.get(v) {
                *v = i;
            }
        }
    }
    let boundaries: BTreeSet<_> = out
        .edges()
        .into_iter()
        .filter(|(e, u)| u.len() == 1 && owners[e[0]] == owners[e[1]])
        .map(|(e, _)| e)
        .collect();
    fill(
        &mut out,
        &boundaries,
        usize::MAX,
        &format!("{prefix}bevel_corner"),
    )?;
    let surface = kernel::Surface::new(&src)?;
    kernel::transfer(&src, &surface, &mut out)?;
    let ids = out.faces.keys().cloned().collect();
    out = submesh(&out, &ids)?;
    kernel::replace_part(m, &part_ids, &out, "")
}
