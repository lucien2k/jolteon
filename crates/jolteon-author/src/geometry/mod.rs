use crate::model::*;
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
mod selector;
use selector::{cos_angle, islands};
pub use selector::{Selection, Selector};
mod basic;
mod collision;
pub(crate) use collision::outside_distances;
mod decomposition;
mod generate;
mod kernel;
mod normals;
mod production;
mod reshape;
use basic::*;

fn yes() -> bool {
    true
}
fn unit() -> f32 {
    1.0
}
fn full() -> f32 {
    360.0
}
fn sides() -> usize {
    32
}
fn up() -> Vec3 {
    Vec3::Y
}
fn identity() -> Mat4 {
    Mat4::IDENTITY
}
fn one_vec() -> Vec3 {
    Vec3::ONE
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    WeightedNormals {
        #[serde(default)]
        select: Selector,
        #[serde(default = "full_smooth")]
        sharp_angle: f32,
        #[serde(default)]
        favor_large_faces: bool,
        post_smooth_angle: Option<f32>,
        #[serde(default)]
        face_order: Vec<String>,
    },
    Mirror {
        #[serde(default)]
        select: Selector,
        normal: Vec3,
        #[serde(default)]
        offset: f32,
        #[serde(default)]
        weld_distance: f32,
        #[serde(default)]
        flip_uv: bool,
        #[serde(default)]
        joint_remap: BTreeMap<String, String>,
    },
    Weld {
        #[serde(default)]
        select: Selector,
        distance: f32,
    },
    Join {
        meshes: Vec<String>,
    },
    Separate {
        #[serde(default)]
        select: Selector,
        by: SeparateBy,
    },
    Transform {
        #[serde(default)]
        select: Selector,
        matrix: Mat4,
    },
    Triangulate {
        #[serde(default)]
        select: Selector,
    },
    RecalculateNormals {
        #[serde(default)]
        select: Selector,
    },
    Flip {
        #[serde(default)]
        select: Selector,
    },
    Bevel {
        #[serde(default)]
        select: Selector,
        width: f32,
        #[serde(default = "once")]
        segments: usize,
    },
    Bisect {
        #[serde(default)]
        select: Selector,
        normal: Vec3,
        #[serde(default)]
        offset: f32,
        #[serde(default)]
        keep: reshape::Side,
        #[serde(default)]
        cap: bool,
    },
    FillHoles {
        #[serde(default)]
        select: Selector,
        max_edges: Option<usize>,
    },
    Solidify {
        #[serde(default)]
        select: Selector,
        thickness: f32,
    },
    Smooth {
        #[serde(default)]
        select: Selector,
        #[serde(default = "unit")]
        factor: f32,
        #[serde(default = "once")]
        iterations: usize,
        #[serde(default = "yes")]
        pin_boundary: bool,
    },
    CollisionHull(collision::Fit),
    CollisionDecompose(collision::Decompose),
    CollisionBox(collision::BoxFit),
    CollisionCapsule(collision::Fit),
    CollisionSphere(collision::Fit),
    Shrinkwrap {
        #[serde(default)]
        select: Selector,
        target: String,
        #[serde(default)]
        offset: f32,
    },
    Boolean {
        #[serde(default)]
        select: Selector,
        target: String,
        mode: kernel::Boolean,
    },
    Remesh {
        #[serde(default)]
        select: Selector,
        cell_size: f32,
        #[serde(default = "once")]
        smooth: usize,
        #[serde(default = "yes")]
        project: bool,
    },
    Primitive(generate::Primitive),
    Sweep(generate::Sweep),
    Pipe(generate::Pipe),
    Lathe(generate::Lathe),
    Cable(generate::Cable),
    Array(generate::Array),
}
fn once() -> usize {
    1
}
fn full_smooth() -> f32 {
    180.
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeparateBy {
    Material,
    Island,
}

impl Operation {
    pub(crate) fn apply(
        self,
        asset: &mut Asset,
        index: usize,
        named: &BTreeMap<String, Selector>,
    ) -> Result<Value> {
        let m = &mut asset.meshes[index];
        match self {
            Self::WeightedNormals {
                select,
                sharp_angle,
                favor_large_faces,
                post_smooth_angle,
                face_order,
            } => {
                if let Some(angle) = post_smooth_angle {
                    normals::smooth_after_weighting(
                        m,
                        &select.resolve(m, named)?,
                        angle,
                        favor_large_faces,
                        &face_order,
                    )?
                } else {
                    weighted_normals(
                        m,
                        &select.resolve(m, named)?,
                        sharp_angle,
                        favor_large_faces,
                    )?
                }
            }
            Self::Mirror {
                select,
                normal,
                offset,
                weld_distance,
                flip_uv,
                joint_remap,
            } => {
                let n = normal.try_normalize().ok_or("zero mirror normal")?;
                let mut copy = submesh(m, &select.resolve(m, named)?.faces)?;
                let reflection = Mat3::from_cols(
                    Vec3::X - 2. * n * n.x,
                    Vec3::Y - 2. * n * n.y,
                    Vec3::Z - 2. * n * n.z,
                );
                let matrix = Mat4::from_translation(2. * offset * n) * Mat4::from_mat3(reflection);
                let all = Selector::All.resolve(&copy, named)?;
                transform(&mut copy, &all, matrix)?;
                let lookup = |name: &str| {
                    asset
                        .bones
                        .iter()
                        .position(|b| b.name == name)
                        .ok_or_else(|| format!("unknown joint {name}"))
                };
                let mut map = BTreeMap::new();
                for (a, b) in joint_remap {
                    map.insert(lookup(&a)?, lookup(&b)?);
                }
                for w in &mut copy.weights {
                    let mut next = BTreeMap::new();
                    for (&i, &v) in w.iter() {
                        *next.entry(*map.get(&i).unwrap_or(&i)).or_default() += v;
                    }
                    *w = next;
                }
                if flip_uv {
                    for f in copy.faces.values_mut() {
                        for uv in f.uv.iter_mut().flatten() {
                            uv.x = 1. - uv.x;
                        }
                    }
                }
                let mut weld_set = select.resolve(m, named)?.vertices;
                let first = m.positions.len();
                append(m, &copy, "mirror_")?;
                weld_set.extend(first..m.positions.len());
                if weld_distance < 0. {
                    return Err("negative weld distance".into());
                }
                if weld_distance > 0. {
                    weld(m, &weld_set, weld_distance)?;
                }
            }
            Self::Weld { select, distance } => {
                weld(m, &select.resolve(m, named)?.vertices, distance)?
            }
            Self::Join { meshes } => {
                let target = m.name.clone();
                let mut used = BTreeSet::new();
                for name in &meshes {
                    if name == &target || !used.insert(name.clone()) {
                        return Err("invalid join source".into());
                    }
                    let src = asset
                        .meshes
                        .iter()
                        .find(|m| &m.name == name)
                        .ok_or("unknown join mesh")?
                        .clone();
                    append(&mut asset.meshes[index], &src, &format!("{name}_"))?;
                }
                asset.meshes.retain(|m| !used.contains(&m.name));
                return Ok(json!({"mesh":target,"joined":meshes}));
            }
            Self::Separate { select, by } => {
                let s = select.resolve(m, named)?;
                let mut groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                match by {
                    SeparateBy::Material => {
                        for id in &s.faces {
                            groups
                                .entry(format!("slot{}", m.faces[id].material))
                                .or_default()
                                .insert(id.clone());
                        }
                    }
                    SeparateBy::Island => {
                        for (i, part) in islands(m, &s.faces).into_iter().enumerate() {
                            groups.insert(format!("part{i}"), part);
                        }
                    }
                }
                let mut keep: BTreeSet<_> = m
                    .faces
                    .keys()
                    .filter(|n| !s.faces.contains(*n))
                    .cloned()
                    .collect();
                let mut parts = Vec::new();
                for (suffix, ids) in groups {
                    if keep.is_empty() {
                        keep = ids;
                        continue;
                    }
                    let mut part = submesh(m, &ids)?;
                    part.name = format!("{}_{suffix}", m.name);
                    parts.push(part);
                }
                *m = submesh(m, &keep)?;
                asset.meshes.extend(parts);
            }
            Self::Transform { select, matrix } => transform(m, &select.resolve(m, named)?, matrix)?,
            Self::Triangulate { select } => triangulate(m, &select.resolve(m, named)?.faces)?,
            Self::RecalculateNormals { select } => {
                recalculate(m, &select.resolve(m, named)?.faces)?
            }
            Self::Flip { select } => {
                for id in select.resolve(m, named)?.faces {
                    flip(m, &id);
                }
            }
            Self::Bevel {
                select,
                width,
                segments,
            } => reshape::bevel(m, &select.resolve(m, named)?, width, segments)?,
            Self::Bisect {
                select,
                normal,
                offset,
                keep,
                cap,
            } => reshape::bisect(m, &select.resolve(m, named)?, normal, offset, keep, cap)?,
            Self::FillHoles { select, max_edges } => reshape::fill(
                m,
                &select.resolve(m, named)?.edges,
                max_edges.unwrap_or(usize::MAX),
                "fill",
            )?,
            Self::Solidify { select, thickness } => {
                reshape::solidify(m, &select.resolve(m, named)?.faces, thickness)?
            }
            Self::Smooth {
                select,
                factor,
                iterations,
                pin_boundary,
            } => smooth(
                m,
                &select.resolve(m, named)?.vertices,
                factor,
                iterations,
                pin_boundary,
            )?,
            Self::CollisionBox(op) => {
                return collision::create(
                    asset,
                    index,
                    named,
                    op.fit,
                    collision::Kind::Box(op.oriented),
                )
            }
            Self::CollisionHull(op) => {
                return collision::create(asset, index, named, op, collision::Kind::Hull)
            }
            Self::CollisionCapsule(op) => {
                return collision::create(asset, index, named, op, collision::Kind::Capsule)
            }
            Self::CollisionSphere(op) => {
                return collision::create(asset, index, named, op, collision::Kind::Sphere)
            }
            Self::CollisionDecompose(op) => {
                return collision::create(
                    asset,
                    index,
                    named,
                    op.fit,
                    collision::Kind::Decompose(op.settings),
                )
            }
            Self::Shrinkwrap {
                select,
                target,
                offset,
            } => {
                let i = asset
                    .meshes
                    .iter()
                    .position(|m| m.name == target)
                    .ok_or("unknown shrinkwrap target")?;
                let surface = kernel::Surface::new(&asset.meshes[i])?;
                let m = &mut asset.meshes[index];
                let s = select.resolve(m, named)?;
                for v in s.vertices {
                    let (p, n, ..) = surface.closest(m.positions[v])?;
                    m.positions[v] = p + n * offset;
                }
                for id in s.faces {
                    m.faces.get_mut(&id).unwrap().normals.clear();
                }
            }
            Self::Boolean {
                select,
                target,
                mode,
            } => {
                if target == asset.meshes[index].name {
                    return Err("boolean operands must be separate meshes".into());
                }
                let b = asset
                    .meshes
                    .iter()
                    .find(|m| m.name == target)
                    .ok_or("unknown boolean target")?
                    .clone();
                let m = &mut asset.meshes[index];
                kernel::boolean(m, &select.resolve(m, named)?.faces, &b, mode)?;
            }
            Self::Remesh {
                select,
                cell_size,
                smooth,
                project,
            } => kernel::remesh(
                m,
                &select.resolve(m, named)?.faces,
                cell_size,
                smooth,
                project,
            )?,
            Self::Primitive(op) => op.apply(m)?,
            Self::Sweep(op) => op.apply(m)?,
            Self::Pipe(op) => op.apply(m)?,
            Self::Lathe(op) => op.apply(m)?,
            Self::Cable(op) => op.apply(m)?,
            Self::Array(op) => op.apply(asset, index, named)?,
        }
        let m = &asset.meshes[index];
        Ok(json!({"mesh":m.name,"vertices":m.positions.len(),"faces":m.faces.len()}))
    }
}

#[cfg(test)]
mod tests;
