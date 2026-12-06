use crate::{animation, glb, model::*, tangent, uv};
use glam::Vec3;
use jolteon_cpu::loaders::{decode_image_rgba, detect_lod_level, is_collision_hull_name};
use jolteon_io::ResourceDir;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    version: u32,
    rules: BTreeMap<String, Rule>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rule {
    severity: Severity,
    min: Option<f64>,
    max: Option<f64>,
    #[serde(default)]
    channel: usize,
    #[serde(default = "resolution")]
    resolution: u32,
    #[serde(default)]
    padding: u32,
    #[serde(default)]
    names: Vec<String>,
    template: Option<String>,
}
fn resolution() -> u32 {
    1024
}
#[derive(Deserialize, serde::Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Severity {
    Warning,
    Error,
}
impl Rule {
    fn passes(&self, value: f64) -> bool {
        value.is_finite()
            && self.min.is_none_or(|v| value >= v)
            && self.max.is_none_or(|v| value <= v)
    }
}

#[derive(Default)]
struct Measurement {
    min: Option<f64>,
    max: Option<f64>,
    offenders: Vec<String>,
    count: usize,
}
impl Measurement {
    fn record(&mut self, label: impl ToString, n: f64, rule: &Rule) {
        self.min = Some(self.min.map_or(n, |v| v.min(n)));
        self.max = Some(self.max.map_or(n, |v| v.max(n)));
        self.count += 1;
        if !rule.passes(n) {
            self.offenders.push(label.to_string());
        }
    }
}

pub fn lint(
    asset: &Asset,
    dir: &ResourceDir,
    profile: Profile,
    load: impl Fn(&str) -> Result<Asset>,
) -> Result<Value> {
    if profile.version != 1 || profile.rules.is_empty() {
        return Err("expected a v1 lint profile with rules".into());
    }
    let mut passed = true;
    let mut reports = Vec::new();
    for (name, rule) in profile.rules {
        if rule.min.is_none() && rule.max.is_none()
            || rule.min.zip(rule.max).is_some_and(|(l, h)| l > h)
        {
            return Err(format!("rule {name} needs a valid inclusive min or max"));
        }
        let mut m = Measurement::default();
        measure(asset, dir, &name, &rule, &load, &mut m)?;
        let ok = m.offenders.is_empty();
        passed &= ok || rule.severity != Severity::Error;
        reports.push(json!({"rule":name,"severity":rule.severity,"status":if m.count==0 {"not_applicable"} else if ok {"pass"}else{"fail"},
            "measured":{"min":m.min,"max":m.max,"count":m.count},"limit":{"min":rule.min,"max":rule.max},
            "offending_elements":m.offenders}));
    }
    Ok(json!({"passed":passed,"rules":reports}))
}

fn measure(
    a: &Asset,
    dir: &ResourceDir,
    name: &str,
    r: &Rule,
    load: &impl Fn(&str) -> Result<Asset>,
    result: &mut Measurement,
) -> Result<()> {
    let mut put = |id: &str, n: f64| result.record(id, n, r);
    let bad = |b: bool| if b { 1. } else { 0. };
    match name {
        "structure" => match a.validate() {
            Ok(()) => put(&a.name, 0.),
            Err(e) => put(&e, 1.),
        },
        "materials" => put(&a.name, a.materials.len() as f64),
        "joints" => put(&a.name, a.bones.len() as f64),
        "hull_count" => put(
            &a.name,
            a.meshes
                .iter()
                .filter(|m| is_collision_hull_name(&m.name))
                .count() as f64,
        ),
        "missing_sockets" => {
            for n in &r.names {
                put(n, bad(!a.sockets.contains_key(n)))
            }
        }
        "unused_materials" => {
            let used: BTreeSet<_> = a
                .meshes
                .iter()
                .flat_map(|m| m.faces.values().map(|f| f.material))
                .collect();
            for (i, m) in a.materials.iter().enumerate() {
                put(&m.name, bad(!used.contains(&i)));
            }
        }
        "material_factors" => {
            for m in &a.materials {
                for n in m
                    .color
                    .iter()
                    .chain(&m.emissive)
                    .chain([&m.roughness, &m.metallic])
                {
                    put(&m.name, *n as f64);
                }
            }
        }
        "textures" | "texture_dimension" | "missing_texture" => {
            let paths: BTreeSet<_> = a
                .materials
                .iter()
                .flat_map(|m| m.textures.values().map(|b| &b.path))
                .collect();
            if name == "textures" {
                put(&a.name, paths.len() as f64)
            } else {
                for p in paths {
                    let image = glb::texture(a, dir, p)
                        .map_err(|e| e.to_string())
                        .and_then(|bytes| decode_image_rgba(&bytes));
                    match (name, image) {
                        ("missing_texture", im) => put(p, bad(im.is_err())),
                        (_, Ok((w, h, _))) => {
                            put(p, w.into());
                            put(p, h.into());
                        }
                        (_, Err(e)) => return Err(format!("{p}: {e}")),
                    }
                }
            }
        }
        "rest_scale_nonuniformity" => {
            for b in &a.bones {
                let s = b.scale.abs();
                put(&b.name, (s.max_element() - s.min_element()) as f64);
            }
        }
        "rig_hierarchy" => {
            let template = load(
                r.template
                    .as_deref()
                    .ok_or("rig_hierarchy requires template")?,
            )?;
            let hierarchy = |a: &Asset| {
                a.bones
                    .iter()
                    .map(|b| {
                        (
                            b.name.clone(),
                            b.parent
                                .and_then(|p| a.bones.get(p))
                                .map(|p| p.name.clone()),
                        )
                    })
                    .collect::<BTreeMap<_, _>>()
            };
            let left = hierarchy(a);
            let right = hierarchy(&template);
            for k in left.keys().chain(right.keys()).collect::<BTreeSet<_>>() {
                put(k, bad(left.get(k) != right.get(k)));
            }
        }
        "duration"
        | "root_travel_error"
        | "loop_position_seam"
        | "loop_angle_seam"
        | "unknown_joint_tracks" => {
            for (clip, tracks) in &a.clips {
                let end = animation::clip_duration(a, clip)?;
                if name == "duration" {
                    put(clip, end as f64);
                    continue;
                }
                if name == "unknown_joint_tracks" {
                    for t in tracks {
                        put(&format!("{clip}/{}", t.bone), bad(t.bone >= a.bones.len()));
                    }
                    continue;
                }
                if name.starts_with("loop_") && !a.looping.contains(clip) {
                    continue;
                }
                if tracks.iter().any(|t| t.bone >= a.bones.len()) {
                    return Err(format!("unknown joint in {clip}"));
                }
                let first = crate::world_matrices(&animation::sample_bones(a, clip, 0., false)?);
                let last = crate::world_matrices(&animation::sample_bones(a, clip, end, false)?);
                for (i, b) in a.bones.iter().enumerate() {
                    let (_, q, p) = first[i].to_scale_rotation_translation();
                    let (_, other_q, other_p) = last[i].to_scale_rotation_translation();
                    let id = format!("{clip}/{}", b.name);
                    match name {
                        "loop_angle_seam" => put(&id, q.angle_between(other_q).to_degrees().into()),
                        "loop_position_seam" => put(&id, p.distance(other_p).into()),
                        _ if b.parent.is_none() => {
                            if let Some(expected) = a
                                .clip_extras
                                .get(clip)
                                .and_then(|v| v.get("actorTravelMeters"))
                            {
                                let mut delta = other_p - p;
                                delta.y = 0.;
                                let error = if let Some(distance) = expected.as_f64() {
                                    (delta.length() as f64 - distance).abs()
                                } else {
                                    delta.distance(
                                        serde_json::from_value::<Vec3>(expected.clone()).map_err(
                                            |_| "actorTravelMeters must be a displacement vector",
                                        )?,
                                    ) as f64
                                };
                                put(&id, error);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        "triangles" | "draw_vertices" | "lod_ratio" => {
            let mut levels = BTreeMap::<u8, usize>::new();
            for m in a.meshes.iter().filter(|m| !is_collision_hull_name(&m.name)) {
                let count = if name == "draw_vertices" {
                    draw_vertices(a, m)?
                } else {
                    m.faces
                        .values()
                        .map(|f| f.vertices.len().saturating_sub(2))
                        .sum()
                };
                *levels.entry(detect_lod_level(&m.name)).or_default() += count;
            }
            let mut previous = None;
            for (lod, n) in levels {
                let label = format!("LOD{lod}");
                if name == "lod_ratio" {
                    if let Some(p) = previous {
                        put(&label, n as f64 / p as f64)
                    }
                } else {
                    put(&label, n as f64)
                }
                previous = Some(n);
            }
        }
        "size" | "pivot_offset" => {
            if let Some((lo, hi)) = bounds(
                a.meshes
                    .iter()
                    .filter(|m| !is_collision_hull_name(&m.name))
                    .flat_map(|m| m.positions.iter().copied()),
            ) {
                put(
                    &a.name,
                    if name == "size" {
                        (hi - lo).max_element()
                    } else {
                        ((lo + hi) * 0.5 - a.pivot).length()
                    } as f64,
                )
            }
        }
        _ => {
            for m in &a.meshes {
                mesh_rule(a, m, name, r, &mut put)?
            }
        }
    }
    Ok(())
}

pub fn bounds(iter: impl Iterator<Item = Vec3>) -> Option<(Vec3, Vec3)> {
    iter.map(|p| (p, p))
        .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
}

fn draw_vertices(a: &Asset, m: &Mesh) -> Result<usize> {
    let mut count = 0;
    for slot in m
        .faces
        .values()
        .map(|f| f.material)
        .collect::<BTreeSet<_>>()
    {
        let material = a.materials.get(slot).ok_or("invalid material slot")?;
        if !safe_indices(m) {
            return Err("draw vertex count requires valid corner indices".into());
        }
        let surface =
            tangent::Surface::new(m, slot, material.textures.get("normal").map(|b| b.channel))?;
        let mut keys = HashSet::new();
        for (i, &(f, t)) in surface.triangles.iter().enumerate() {
            let flat = f.normal(&m.positions);
            for (j, c) in t.into_iter().enumerate() {
                let mut key =
                    vec![u32::try_from(f.vertices[c]).map_err(|_| "vertex index overflow")?];
                key.extend(
                    f.normals
                        .get(c)
                        .copied()
                        .unwrap_or(flat)
                        .to_array()
                        .map(f32::to_bits),
                );
                if let Some(ts) = surface.tangents.get(i) {
                    key.extend(ts[j].to_array().map(f32::to_bits))
                }
                for uv in &f.uv {
                    key.extend(uv[c].to_array().map(f32::to_bits))
                }
                for ch in &f.colors {
                    key.extend(ch[c].to_array().map(f32::to_bits))
                }
                for shape in m.morphs.values() {
                    key.extend(
                        shape
                            .normals
                            .get(surface.face_ids[i])
                            .and_then(|ns| ns.get(c))
                            .copied()
                            .unwrap_or(Vec3::ZERO)
                            .to_array()
                            .map(f32::to_bits),
                    );
                }
                keys.insert(key);
            }
        }
        count += keys.len();
    }
    Ok(count)
}

fn safe_indices(m: &Mesh) -> bool {
    m.faces.values().all(|f| {
        f.vertices.len() >= 3
            && f.vertices.iter().all(|&v| v < m.positions.len())
            && f.uv.iter().all(|c| c.len() == f.vertices.len())
            && f.colors.iter().all(|c| c.len() == f.vertices.len())
    })
}

fn mesh_rule(
    a: &Asset,
    m: &Mesh,
    name: &str,
    r: &Rule,
    put: &mut impl FnMut(&str, f64),
) -> Result<()> {
    let flag = |b| if b { 1. } else { 0. };
    let id = |element: &str| format!("{}/{}", m.name, element);
    match name {
        "degenerate_faces" => {
            for (fid, f) in &m.faces {
                let invalid = f.vertices.len() < 3
                    || f.vertices.iter().any(|&i| i >= m.positions.len())
                    || f.normal(&m.positions) == Vec3::ZERO
                    || f.triangles(&m.positions).is_err();
                put(&id(fid), flag(invalid));
            }
        }
        "nonmanifold_edges" | "open_edges" | "winding" => {
            for ([v, w], inc) in m.edges() {
                let bad = match name {
                    "open_edges" => inc.len() == 1,
                    "nonmanifold_edges" => inc.len() > 2,
                    _ => {
                        inc.len() == 2
                            && m.faces[&inc[0].0].vertices[inc[0].1]
                                == m.faces[&inc[1].0].vertices[inc[1].1]
                    }
                };
                put(&format!("{}/{v}-{w}", m.name), flag(bad));
            }
        }
        "loose_vertices" => {
            let used: BTreeSet<_> = m
                .faces
                .values()
                .flat_map(|f| f.vertices.iter().copied())
                .collect();
            for i in 0..m.positions.len() {
                put(&id(&i.to_string()), flag(!used.contains(&i)));
            }
        }
        "missing_morphs" => {
            for n in &r.names {
                put(&id(n), flag(!m.morphs.contains_key(n)));
            }
        }
        "missing_uv" => put(&m.name, flag(r.channel >= m.channels())),
        "texture_uv" => {
            for (fid, f) in &m.faces {
                let mat = a
                    .materials
                    .get(f.material)
                    .ok_or("invalid material index")?;
                put(
                    &id(fid),
                    flag(mat.textures.values().any(|b| b.channel >= f.uv.len())),
                );
            }
        }
        "uv_range" | "texel_density" => {
            for (fid, f) in &m.faces {
                let uv =
                    f.uv.get(r.channel)
                        .ok_or_else(|| format!("missing UV{} on {}", r.channel, m.name))?;
                if name == "uv_range" {
                    for p in uv {
                        put(&id(fid), p.x.into());
                        put(&id(fid), p.y.into());
                    }
                } else {
                    if f.vertices.iter().any(|&v| v >= m.positions.len())
                        || uv.len() != f.vertices.len()
                    {
                        return Err("invalid face for density".into());
                    }
                    let (mut units, mut texels) = (0., 0.);
                    for tri in f.triangles(&m.positions)? {
                        let [p, q, s] = tri.map(|i| m.positions[f.vertices[i]]);
                        let [u, v, w] = tri.map(|i| uv[i]);
                        units += (q - p).cross(s - p).length();
                        texels += (v - u).perp_dot(w - u).abs();
                    }
                    put(
                        &id(fid),
                        f64::from((texels / units).sqrt() * r.resolution as f32),
                    );
                }
            }
        }
        "uv_overlap" | "uv_padding" => {
            if !safe_indices(m) {
                return Err("invalid UV corner geometry".into());
            }
            let suffix = if name == "uv_overlap" {
                ": overlap"
            } else {
                ": insufficient island padding"
            };
            let warnings = uv::lightmap(m, r.channel, r.resolution, r.padding)?;
            for issue in warnings.iter().filter(|s| s.ends_with(suffix)) {
                put(&id(issue), 1.);
            }
            put(&m.name, 0.);
        }
        "influences" | "unweighted" => {
            for i in 0..m.positions.len() {
                let n = m.weights.get(i).map_or(0, BTreeMap::len);
                put(
                    &id(&i.to_string()),
                    if name == "influences" {
                        n as f64
                    } else {
                        flag(n == 0)
                    },
                );
            }
        }
        "lod_naming" => {
            if let Some((_, suffix)) = m.name.to_uppercase().rsplit_once("_LOD") {
                put(&m.name, flag(suffix.parse::<u8>().is_err()));
            }
        }
        "collision_naming" => {
            if is_collision_hull_name(&m.name) {
                let rest = &m.name[4..];
                let base = rest
                    .rsplit_once('_')
                    .filter(|(_, s)| s.parse::<u32>().is_ok())
                    .map_or(rest, |(s, _)| s);
                put(
                    &m.name,
                    flag(!a.meshes.iter().any(|other| other.name == base)),
                );
            }
        }
        "hull_vertices" if is_collision_hull_name(&m.name) => {
            put(&m.name, m.positions.len() as f64)
        }
        "hull_volume" if is_collision_hull_name(&m.name) => {
            let mut sum = 0.;
            if !safe_indices(m) {
                return Err(format!("invalid hull {}", m.name));
            }
            for f in m.faces.values() {
                for tri in f.triangles(&m.positions)? {
                    let [a, b, c] = tri.map(|i| m.positions[f.vertices[i]].as_dvec3());
                    sum += a.dot(b.cross(c)) / 6.;
                }
            }
            put(&m.name, sum.abs());
        }
        "hull_vertices" | "hull_volume" => {}
        "inside_out" | "self_intersection" => super::audit_geometry::measure(m, name, put)?,
        "hull_coverage" => {
            if !is_collision_hull_name(&m.name) {
                super::audit_geometry::coverage(a, m, put)?;
            }
        }
        _ => return Err(format!("unknown lint rule '{name}'")),
    }
    Ok(())
}

#[cfg(test)]
mod tests;
