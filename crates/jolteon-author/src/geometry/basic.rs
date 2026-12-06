use super::*;

// Keep per-corner channels indexed exactly like the face's vertex loop.
fn take_corners<T: Copy>(items: &[T], corners: &[usize]) -> Vec<T> {
    if items.is_empty() {
        vec![]
    } else {
        corners.iter().map(|&i| items[i]).collect()
    }
}
pub(super) fn face_corners(f: &Face, corners: &[usize]) -> Face {
    Face {
        vertices: take_corners(&f.vertices, corners),
        material: f.material,
        uv: f.uv.iter().map(|c| take_corners(c, corners)).collect(),
        normals: take_corners(&f.normals, corners),
        colors: f.colors.iter().map(|c| take_corners(c, corners)).collect(),
    }
}
pub(super) fn flip(m: &mut Mesh, id: &str) {
    let f = m.faces.get_mut(id).unwrap();
    f.vertices.reverse();
    for ch in &mut f.uv {
        ch.reverse();
    }
    for ch in &mut f.colors {
        ch.reverse();
    }
    f.normals.reverse();
    for n in &mut f.normals {
        *n = -*n;
    }
    for morph in m.morphs.values_mut() {
        if let Some(ns) = morph.normals.get_mut(id) {
            ns.reverse();
            for n in ns {
                *n = -*n;
            }
        }
    }
}
pub(super) fn submesh(m: &Mesh, ids: &BTreeSet<String>) -> Result<Mesh> {
    if ids.is_empty() {
        return Err("empty face selection".into());
    }
    let mut out = m.clone();
    out.faces.retain(|id, _| ids.contains(id));
    let edges = out.edges();
    out.seams.retain(|e| edges.contains_key(e));
    for morph in out.morphs.values_mut() {
        morph.normals.retain(|id, _| ids.contains(id));
    }
    let used: BTreeSet<_> = out
        .faces
        .values()
        .flat_map(|f| f.vertices.iter().copied())
        .collect();
    let map = used
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new))
        .collect();
    compact(&mut out, &map, &used);
    Ok(out)
}
fn compact(m: &mut Mesh, map: &BTreeMap<usize, usize>, keep: &BTreeSet<usize>) {
    m.positions = keep.iter().map(|&old| m.positions[old]).collect();
    if !m.weights.is_empty() {
        m.weights = keep.iter().map(|&old| m.weights[old].clone()).collect();
    }
    for f in m.faces.values_mut() {
        for i in &mut f.vertices {
            *i = map[i];
        }
    }
    m.seams = m
        .seams
        .iter()
        .filter_map(|[a, b]| Some(edge(*map.get(a)?, *map.get(b)?)))
        .filter(|e| e[0] != e[1])
        .collect();
    for morph in m.morphs.values_mut() {
        morph.positions = keep
            .iter()
            .filter_map(|i| Some((map[i], *morph.positions.get(i)?)))
            .collect();
    }
}
pub(super) fn append(m: &mut Mesh, src: &Mesh, prefix: &str) -> Result<()> {
    if !m.positions.is_empty()
        && (m.weights.is_empty() != src.weights.is_empty() || m.inverse_binds != src.inverse_binds)
    {
        return Err("cannot join meshes with different skin bindings".into());
    }
    let offset = m.positions.len();
    let channels = m.channels().max(src.channels());
    let colors = m
        .faces
        .values()
        .chain(src.faces.values())
        .map(|f| f.colors.len())
        .max()
        .unwrap_or(0);
    for f in m.faces.values_mut() {
        f.colors
            .resize_with(colors, || vec![Vec4::ONE; f.vertices.len()]);
        f.uv.resize_with(channels, || vec![Vec2::ZERO; f.vertices.len()]);
    }
    m.positions.extend_from_slice(&src.positions);
    m.weights.extend(src.weights.clone());
    m.inverse_binds = src.inverse_binds.clone();
    for (id, face) in &src.faces {
        let name = format!("{prefix}{id}");
        if m.faces.contains_key(&name) {
            return Err(format!("duplicate face {name}"));
        }
        let mut f = face.clone();
        for i in &mut f.vertices {
            *i += offset;
        }
        f.colors
            .resize_with(colors, || vec![Vec4::ONE; f.vertices.len()]);
        f.uv.resize_with(channels, || vec![Vec2::ZERO; f.vertices.len()]);
        m.faces.insert(name, f);
    }
    for [a, b] in &src.seams {
        m.seams.insert([a + offset, b + offset]);
    }
    for (name, morph) in &src.morphs {
        let dest = m.morphs.entry(name.clone()).or_default();
        dest.positions
            .extend(morph.positions.iter().map(|(i, p)| (i + offset, *p)));
        dest.normals.extend(
            morph
                .normals
                .iter()
                .map(|(id, n)| (format!("{prefix}{id}"), n.clone())),
        );
    }
    for (name, &v) in &src.morph_defaults {
        if m.morph_defaults
            .insert(name.clone(), v)
            .is_some_and(|w| w != v)
        {
            return Err(format!("conflicting default for morph {name}"));
        }
    }
    Ok(())
}

pub(super) fn transform(m: &mut Mesh, s: &Selection, mat: Mat4) -> Result<()> {
    if !mat.is_finite() || mat.determinant().abs() < 1e-12 || mat.row(3) != Vec4::W {
        return Err("transform requires an invertible affine matrix".into());
    }
    let normal = Mat3::from_mat4(mat).inverse().transpose();
    for &i in &s.vertices {
        m.positions[i] = mat.transform_point3(m.positions[i]);
        for morph in m.morphs.values_mut() {
            if let Some(p) = morph.positions.get_mut(&i) {
                *p = mat.transform_vector3(*p);
            }
        }
    }
    for (id, f) in &mut m.faces {
        for (j, &i) in f.vertices.iter().enumerate() {
            if s.vertices.contains(&i) {
                let old = f.normals.get(j).copied();
                for morph in m.morphs.values_mut() {
                    if let Some(ns) = morph.normals.get_mut(id) {
                        ns[j] = match old {
                            Some(n) => {
                                (normal * (n + ns[j])).normalize_or_zero()
                                    - (normal * n).normalize_or_zero()
                            }
                            None => normal * ns[j],
                        };
                    }
                }
                if let Some(n) = f.normals.get_mut(j) {
                    *n = (normal * *n).normalize_or_zero();
                }
            }
        }
        if mat.determinant() < 0. && f.vertices.iter().all(|v| s.vertices.contains(v)) {
            f.vertices.reverse();
            f.normals.reverse();
            for ch in &mut f.uv {
                ch.reverse();
            }
            for ch in &mut f.colors {
                ch.reverse();
            }
            for morph in m.morphs.values_mut() {
                if let Some(n) = morph.normals.get_mut(id) {
                    n.reverse();
                }
            }
        }
    }
    Ok(())
}
pub(super) fn weld(m: &mut Mesh, s: &BTreeSet<usize>, distance: f32) -> Result<()> {
    if !distance.is_finite() || distance < 0. {
        return Err("invalid weld distance".into());
    }
    let cell = distance.max(1e-10);
    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    let mut representatives = Vec::new();
    for (i, &p) in m.positions.iter().enumerate() {
        let mut rep = i;
        if s.contains(&i) {
            let [x, y, z] = (p / cell).floor().as_i64vec3().to_array();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(ids) = grid.get(&[
                            x.saturating_add(dx),
                            y.saturating_add(dy),
                            z.saturating_add(dz),
                        ]) {
                            for &j in ids {
                                if p.distance(m.positions[j]) <= distance {
                                    rep = rep.min(j);
                                }
                            }
                        }
                    }
                }
            }
            if rep == i {
                grid.entry([x, y, z]).or_default().push(i);
            }
        }
        representatives.push(rep);
    }
    let keep: BTreeSet<_> = representatives.iter().copied().collect();
    let new: BTreeMap<_, _> = keep
        .iter()
        .copied()
        .enumerate()
        .map(|(a, b)| (b, a))
        .collect();
    let map = representatives
        .iter()
        .enumerate()
        .map(|(i, r)| (i, new[r]))
        .collect();
    compact(m, &map, &keep);
    let ids: Vec<_> = m.faces.keys().cloned().collect();
    for id in ids {
        let f = &m.faces[&id];
        let mut seen = BTreeSet::new();
        let corners: Vec<_> = f
            .vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| seen.insert(**v))
            .map(|(i, _)| i)
            .collect();
        if corners.len() == f.vertices.len() {
            continue;
        }
        if corners.len() < 3 {
            m.faces.remove(&id);
            for mo in m.morphs.values_mut() {
                mo.normals.remove(&id);
            }
            continue;
        }
        let face = face_corners(f, &corners);
        m.faces.insert(id.clone(), face);
        for mo in m.morphs.values_mut() {
            if let Some(n) = mo.normals.get_mut(&id) {
                *n = take_corners(n, &corners);
            }
        }
    }
    let e = m.edges();
    m.seams.retain(|x| e.contains_key(x));
    Ok(())
}
pub(super) fn triangulate(m: &mut Mesh, s: &BTreeSet<String>) -> Result<()> {
    for id in s {
        let f = &m.faces[id];
        if f.vertices.len() == 3 {
            continue;
        }
        let tris = f.triangles(&m.positions)?;
        let old = m.faces.remove(id).unwrap();
        for (i, tri) in tris.iter().enumerate() {
            let name = format!("{id}_t{i}");
            if m.faces
                .insert(name.clone(), face_corners(&old, tri))
                .is_some()
            {
                return Err("triangulated face name conflict".into());
            }
            for mo in m.morphs.values_mut() {
                if let Some(n) = mo.normals.get(id) {
                    mo.normals.insert(name.clone(), take_corners(n, tri));
                }
            }
        }
        for mo in m.morphs.values_mut() {
            mo.normals.remove(id);
        }
    }
    Ok(())
}
pub(super) fn recalculate(m: &mut Mesh, s: &BTreeSet<String>) -> Result<()> {
    let edges = m.edges();
    for part in islands(m, s) {
        let mut stack = vec![part.first().unwrap().clone()];
        let mut reverse = BTreeMap::from([(stack[0].clone(), false)]);
        while let Some(id) = stack.pop() {
            let f = &m.faces[&id];
            for (i, &a) in f.vertices.iter().enumerate() {
                let b = f.vertices[(i + 1) % f.vertices.len()];
                let uses = &edges[&edge(a, b)];
                if uses.len() > 2 {
                    return Err("cannot orient nonmanifold edge".into());
                }
                for (next, j) in uses {
                    if next == &id || !part.contains(next) {
                        continue;
                    }
                    let flip = reverse[&id] ^ (m.faces[next].vertices[*j] == a);
                    if let Some(old) = reverse.insert(next.clone(), flip) {
                        if old != flip {
                            return Err("nonorientable mesh".into());
                        }
                    } else {
                        stack.push(next.clone());
                    }
                }
            }
        }
        let mut vol = 0.;
        for (id, rev) in &reverse {
            let f = &m.faces[id];
            for tri in f.triangles(&m.positions)? {
                let [a, b, c] = tri.map(|i| m.positions[f.vertices[i]].as_dvec3());
                vol += a.dot(b.cross(c)) * if *rev { -1. } else { 1. };
            }
        }
        for (id, rev) in reverse {
            if rev ^ (vol < 0.) {
                flip(m, &id);
            }
            let f = m.faces.get_mut(&id).unwrap();
            f.normals = vec![f.normal(&m.positions); f.vertices.len()];
        }
    }
    Ok(())
}
pub(super) fn weighted_normals(
    m: &mut Mesh,
    s: &Selection,
    degrees: f32,
    favor: bool,
) -> Result<()> {
    let cut = cos_angle(degrees)?;
    let mut contributions = BTreeMap::new();
    let mut normals = BTreeMap::new();
    for (id, f) in &m.faces {
        let n = f.normal(&m.positions);
        normals.insert(id.clone(), n);
        let mut area = 0.;
        for t in f.triangles(&m.positions)? {
            let [a, b, c] = t.map(|i| m.positions[f.vertices[i]]);
            area += (b - a).cross(c - a).length() / 2.;
        }
        for (i, &v) in f.vertices.iter().enumerate() {
            let count = f.vertices.len();
            let p = m.positions[v];
            let a = m.positions[f.vertices[(i + count - 1) % count]] - p;
            let b = m.positions[f.vertices[(i + 1) % count]] - p;
            contributions.insert(
                (v, id.clone()),
                n * a.angle_between(b) * if favor { area * area } else { area },
            );
        }
    }
    let mut neighbors: BTreeMap<(usize, String), Vec<String>> = BTreeMap::new();
    for (edge, uses) in m.edges() {
        if let [(a, _), (b, _)] = uses.as_slice() {
            if normals[a].dot(normals[b]) >= cut - 1e-6 {
                for v in edge {
                    neighbors.entry((v, a.clone())).or_default().push(b.clone());
                    neighbors.entry((v, b.clone())).or_default().push(a.clone());
                }
            }
        }
    }
    let mut cache = BTreeMap::new();
    for id in &s.faces {
        let f = m.faces.get_mut(id).unwrap();
        let mut corners = Vec::new();
        for &v in &f.vertices {
            let key = (v, id.clone());
            let normal = if let Some(&n) = cache.get(&key) {
                n
            } else {
                let mut seen = BTreeSet::from([id.clone()]);
                let mut pending = vec![id.clone()];
                let mut sum = Vec3::ZERO;
                while let Some(face) = pending.pop() {
                    let current = (v, face);
                    sum += contributions[&current];
                    for neighbor in neighbors.get(&current).into_iter().flatten() {
                        if seen.insert(neighbor.clone()) {
                            pending.push(neighbor.clone());
                        }
                    }
                }
                let n = sum.try_normalize().unwrap_or(normals[id]);
                for face in seen {
                    cache.insert((v, face), n);
                }
                n
            };
            corners.push(normal);
        }
        f.normals = corners;
    }
    Ok(())
}
pub(super) fn smooth(
    m: &mut Mesh,
    s: &BTreeSet<usize>,
    factor: f32,
    iterations: usize,
    pin: bool,
) -> Result<()> {
    if !(0.0..=1.0).contains(&factor) || iterations > 10000 {
        return Err("invalid smooth settings".into());
    }
    let mut neighbors = vec![Vec::new(); m.positions.len()];
    let mut boundary = BTreeSet::new();
    for ([a, b], uses) in m.edges() {
        neighbors[a].push(b);
        neighbors[b].push(a);
        if uses.len() != 2 {
            boundary.extend([a, b]);
        }
    }
    for _ in 0..iterations {
        let p = m.positions.clone();
        for &v in s {
            if neighbors[v].is_empty() || (pin && boundary.contains(&v)) {
                continue;
            }
            let mean = neighbors[v].iter().map(|&u| p[u]).sum::<Vec3>() / neighbors[v].len() as f32;
            m.positions[v] = p[v].lerp(mean, factor);
        }
    }
    for f in m
        .faces
        .values_mut()
        .filter(|f| f.vertices.iter().any(|i| s.contains(i)))
    {
        f.normals.clear();
    }
    Ok(())
}
