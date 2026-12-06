use super::*;

#[derive(Clone, Default, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Selector {
    #[default]
    All,
    Faces(Vec<String>),
    Prefix(String),
    Material(usize),
    Island(String),
    Normal {
        direction: Vec3,
        degrees: f32,
    },
    Box {
        min: Vec3,
        max: Vec3,
    },
    Boundary,
    Sharp(f32),
    Union(Vec<Selector>),
    Intersection(Vec<Selector>),
    Difference(Box<[Selector; 2]>),
    Named(String),
}

#[derive(Clone, Default)]
pub struct Selection {
    pub faces: BTreeSet<String>,
    pub vertices: BTreeSet<usize>,
    pub edges: BTreeSet<[usize; 2]>,
}

impl Selection {
    fn from_faces(m: &Mesh, faces: BTreeSet<String>) -> Result<Self> {
        let mut s = Self::default();
        for id in &faces {
            let f = m
                .faces
                .get(id)
                .ok_or_else(|| format!("unknown face {id}"))?;
            for (i, &v) in f.vertices.iter().enumerate() {
                s.vertices.insert(v);
                s.edges
                    .insert(edge(v, f.vertices[(i + 1) % f.vertices.len()]));
            }
        }
        s.faces = faces;
        Ok(s)
    }

    fn combine(&mut self, rhs: Self, op: &Selector) {
        fn combine_set<T: Ord>(s: &mut BTreeSet<T>, r: BTreeSet<T>, op: &Selector) {
            match op {
                Selector::Union(_) => s.extend(r),
                Selector::Intersection(_) => s.retain(|i| r.contains(i)),
                _ => s.retain(|i| !r.contains(i)),
            }
        }
        combine_set(&mut self.faces, rhs.faces, op);
        combine_set(&mut self.edges, rhs.edges, op);
        combine_set(&mut self.vertices, rhs.vertices, op);
    }
}

pub fn islands(m: &Mesh, allowed: &BTreeSet<String>) -> Vec<BTreeSet<String>> {
    let mut adjacent: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for uses in m.edges().values() {
        for (id, _) in uses {
            adjacent
                .entry(id.clone())
                .or_default()
                .extend(uses.iter().map(|(n, _)| n.clone()));
        }
    }
    let mut pending = allowed.clone();
    let mut result = Vec::new();
    while let Some(root) = pending.pop_first() {
        let mut part = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            for n in &adjacent[&id] {
                if pending.remove(n) {
                    stack.push(n.clone());
                }
            }
            part.insert(id);
        }
        result.push(part);
    }
    result
}

impl Selector {
    pub fn resolve(&self, m: &Mesh, named: &BTreeMap<String, Selector>) -> Result<Selection> {
        self.resolve_depth(m, named, 0)
    }
    fn resolve_depth(
        &self,
        m: &Mesh,
        named: &BTreeMap<String, Selector>,
        depth: usize,
    ) -> Result<Selection> {
        if depth > 64 {
            return Err("selection is cyclic or exceeds 64 levels".into());
        }
        let all = || m.faces.keys().cloned().collect::<BTreeSet<_>>();
        let faces = match self {
            Self::All => {
                let mut s = Selection::from_faces(m, all())?;
                s.vertices.extend(0..m.positions.len());
                return Ok(s);
            }
            Self::Named(key) => {
                return named
                    .get(key)
                    .ok_or_else(|| format!("unknown selection {key}"))?
                    .resolve_depth(m, named, depth + 1)
            }
            Self::Faces(ids) => ids.iter().cloned().collect(),
            Self::Prefix(p) => m
                .faces
                .keys()
                .filter(|id| id.starts_with(p))
                .cloned()
                .collect(),
            Self::Material(slot) => m
                .faces
                .iter()
                .filter(|(_, f)| f.material == *slot)
                .map(|(id, _)| id.clone())
                .collect(),
            Self::Island(id) => islands(m, &all())
                .into_iter()
                .find(|part| part.contains(id))
                .ok_or_else(|| format!("unknown face {id}"))?,
            Self::Normal { direction, degrees } => {
                let dir = direction
                    .try_normalize()
                    .ok_or("zero selection direction")?;
                let cut = cos_angle(*degrees)?;
                m.faces
                    .iter()
                    .filter(|(_, f)| f.normal(&m.positions).dot(dir) >= cut)
                    .map(|(id, _)| id.clone())
                    .collect()
            }
            Self::Box { min, max } => {
                if !min.is_finite() || !max.is_finite() || !min.cmple(*max).all() {
                    return Err("invalid selection bounds".into());
                }
                let vertices: BTreeSet<_> = m
                    .positions
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.cmpge(*min).all() && p.cmple(*max).all())
                    .map(|(i, _)| i)
                    .collect();
                let faces = m
                    .faces
                    .iter()
                    .filter(|(_, f)| f.vertices.iter().all(|i| vertices.contains(i)))
                    .map(|(n, _)| n.clone())
                    .collect();
                let edges = m
                    .edges()
                    .into_keys()
                    .filter(|e| e.iter().all(|i| vertices.contains(i)))
                    .collect();
                return Ok(Selection {
                    faces,
                    vertices,
                    edges,
                });
            }
            Self::Boundary | Self::Sharp(_) => {
                let sharp = if let Self::Sharp(d) = self {
                    Some(cos_angle(*d)?)
                } else {
                    None
                };
                let mut s = Selection::default();
                for (e, uses) in m.edges() {
                    let pass = match sharp {
                        None => uses.len() == 1,
                        Some(cut) => {
                            uses.len() == 2
                                && m.faces[&uses[0].0]
                                    .normal(&m.positions)
                                    .dot(m.faces[&uses[1].0].normal(&m.positions))
                                    < cut
                        }
                    };
                    if pass {
                        s.edges.insert(e);
                        s.vertices.extend(e);
                        s.faces.extend(uses.into_iter().map(|(id, _)| id));
                    }
                }
                return Ok(s);
            }
            Self::Union(parts) | Self::Intersection(parts) => {
                let mut iter = parts.iter();
                let mut s = iter
                    .next()
                    .ok_or("selection needs operands")?
                    .resolve_depth(m, named, depth + 1)?;
                for p in iter {
                    s.combine(p.resolve_depth(m, named, depth + 1)?, self);
                }
                return Ok(s);
            }
            Self::Difference(pair) => {
                let mut s = pair[0].resolve_depth(m, named, depth + 1)?;
                s.combine(pair[1].resolve_depth(m, named, depth + 1)?, self);
                return Ok(s);
            }
        };
        Selection::from_faces(m, faces)
    }
}

pub fn cos_angle(d: f32) -> Result<f32> {
    if !(0.0..=180.0).contains(&d) {
        return Err("angle must be between 0 and 180 degrees".into());
    }
    Ok(d.to_radians().cos())
}
