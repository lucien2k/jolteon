use super::binary_fbx::{self as fbx, Graph};
use crate::{
    animation::{Curve, Interpolation, Point, Property, Track},
    model::*,
};
use fbxcel::low::v7400::AttributeValue as A;
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

struct Axis<'a> {
    times: &'a [i64],
    values: &'a [f32],
    step: bool,
}
impl Axis<'_> {
    fn sample(&self, tick: i64) -> f32 {
        let i = self.times.partition_point(|&t| t < tick);
        if i == 0 {
            return self.values[0];
        }
        if i == self.times.len() {
            return self.values[i - 1];
        }
        if self.times[i] == tick {
            return self.values[i];
        }
        if self.step {
            return self.values[i - 1];
        }
        let t = (tick - self.times[i - 1]) as f64 / (self.times[i] - self.times[i - 1]) as f64;
        self.values[i - 1] + (self.values[i] - self.values[i - 1]) * t as f32
    }
}
pub fn import(
    g: &Graph,
    bones: &BTreeMap<i64, usize>,
    parents: &BTreeMap<i64, Option<i64>>,
    out: &mut Asset,
    warnings: &mut Vec<Value>,
) -> Result<()> {
    for (&stack, n) in g.nodes.iter().filter(|(_, v)| v.name() == "AnimationStack") {
        let name = fbx::label(*n);
        let layers = g.children(stack, "AnimationLayer");
        if layers.len() > 1 {
            return Err(format!("FBX clip {name} has multiple animation layers"));
        }
        let mut axes = BTreeMap::new();
        let mut times = BTreeSet::new();
        let mut cubic = false;
        for (lid, _) in layers {
            for (cid, _) in g.children(lid, "AnimationCurveNode") {
                let Some((_, model, property)) = g.links.iter().find(|(src, dst, p)| {
                    *src == cid
                        && g.nodes.get(dst).is_some_and(|n| n.name() == "Model")
                        && !p.is_empty()
                }) else {
                    continue;
                };
                let path = match property.as_str() {
                    "Lcl Translation" => 0,
                    "Lcl Rotation" => 1,
                    "Lcl Scaling" => 2,
                    _ => {
                        warnings.push(json!({"code":"unsupported_fbx_animation_property","property":property}));
                        continue;
                    }
                };
                for (src, dst, ch) in &g.links {
                    if *dst != cid {
                        continue;
                    }
                    let Some(node) = g.nodes.get(src).filter(|n| n.name() == "AnimationCurve")
                    else {
                        continue;
                    };
                    let channel = match ch.as_str() {
                        "d|X" => 0,
                        "d|Y" => 1,
                        "d|Z" => 2,
                        _ => return Err("invalid FBX curve axis".into()),
                    };
                    let ts = match fbx::child(*node, "KeyTime").and_then(|n| n.attributes().first())
                    {
                        Some(A::ArrI64(v)) => v.as_slice(),
                        _ => return Err("missing FBX key times".into()),
                    };
                    let vs = match fbx::child(*node, "KeyValueFloat")
                        .and_then(|n| n.attributes().first())
                    {
                        Some(A::ArrF32(v)) => v.as_slice(),
                        _ => return Err("missing FBX key values".into()),
                    };
                    if ts.len() != vs.len() || ts.windows(2).any(|v| v[0] >= v[1]) {
                        return Err("invalid FBX curve keys".into());
                    }
                    if ts.is_empty() {
                        continue;
                    }
                    let flags = match fbx::child(*node, "KeyAttrFlags")
                        .and_then(|n| n.attributes().first())
                    {
                        Some(A::ArrI32(v)) => v.as_slice(),
                        _ => &[],
                    };
                    let step = !flags.is_empty() && flags.iter().all(|f| f & 2 != 0);
                    cubic |= flags.iter().any(|f| f & 8 != 0);
                    axes.insert(
                        (*model, path, channel),
                        Axis {
                            times: ts,
                            values: vs,
                            step,
                        },
                    );
                    times.extend(ts);
                }
            }
        }
        if axes.is_empty() {
            continue;
        }
        let first = *times.first().unwrap();
        let mut tracks: Vec<_> = out
            .bones
            .iter()
            .enumerate()
            .map(|(i, _)| Track {
                bone: i,
                curves: BTreeMap::new(),
            })
            .collect();
        for &tick in &times {
            let mut overrides: BTreeMap<i64, [Vec3; 3]> = BTreeMap::new();
            for (&(id, p, c), axis) in &axes {
                overrides
                    .entry(id)
                    .or_insert_with(|| fbx::trs(g.nodes[&id]))[p][c] = axis.sample(tick);
            }
            let t = ((tick - first) as f64 / 46186158000.) as f32;
            for (&id, &i) in bones {
                let (s, q, d) = fbx::joint_local(g, id, parents[&id], &overrides)?
                    .to_scale_rotation_translation();
                for (p, v) in [
                    (Property::Translation, d.to_array().to_vec()),
                    (Property::Rotation, q.normalize().to_array().to_vec()),
                    (Property::Scale, s.to_array().to_vec()),
                ] {
                    tracks[i]
                        .curves
                        .entry(p)
                        .or_insert_with(|| Curve {
                            interpolation: Interpolation::Linear,
                            keys: Vec::new(),
                        })
                        .keys
                        .push(Point::new(t, v));
                }
            }
        }
        if cubic {
            warnings.push(json!({"code":"fbx_cubic_animation_linearized","clip":name}));
        }
        warnings
            .push(json!({"code":"fbx_euler_tracks_sampled","clip":name,"key_times":times.len()}));
        out.clips.insert(name.into(), tracks);
    }
    Ok(())
}
