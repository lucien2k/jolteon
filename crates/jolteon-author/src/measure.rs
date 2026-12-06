//! Sample authored joint transforms and morph weights, including the exact clip endpoint, without wrapping.
use crate::{
    animation::{self, Axis},
    model::*,
    playback::frame_count,
};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub fps: u16,
    #[serde(default)]
    pub joints: Vec<String>,
    #[serde(default)]
    pub morphs: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub relative_to: Option<String>,
    #[serde(default)]
    pub transforms: bool,
    #[serde(default)]
    pub crossings: Vec<Pair>,
    #[serde(default)]
    pub contacts: Vec<crate::solve::Contact>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pair {
    first: String,
    second: String,
    axis: Axis,
}

impl Request {
    /// The same request with every joint name translated for another rig.
    pub fn renamed(&self, rename: impl Fn(&str) -> String) -> Self {
        Self {
            fps: self.fps,
            morphs: self.morphs.clone(),
            contacts: self
                .contacts
                .iter()
                .cloned()
                .map(|mut c| {
                    c.joint = rename(&c.joint);
                    c
                })
                .collect(),
            joints: self.joints.iter().map(|j| rename(j)).collect(),
            relative_to: self.relative_to.as_deref().map(&rename),
            transforms: self.transforms,
            crossings: self
                .crossings
                .iter()
                .map(|p| Pair {
                    first: rename(&p.first),
                    second: rename(&p.second),
                    axis: p.axis,
                })
                .collect(),
        }
    }
}

#[derive(Serialize)]
pub struct Range {
    min: Vec3,
    max: Vec3,
    pub range: Vec3,
}

#[derive(Serialize)]
pub struct WeightRange {
    min: f32,
    max: f32,
}

#[derive(Default)]
struct Crossings {
    last: Option<(f32, f32)>,
    first_sign: Option<f32>,
    starts_at_zero: bool,
    zero_since: Option<f32>,
    times: Vec<f32>,
}
impl Crossings {
    fn push(&mut self, time: f32, v: f32) {
        if v == 0. {
            self.zero_since.get_or_insert(time);
            if time == 0. {
                self.starts_at_zero = true;
            }
            return;
        }
        self.first_sign.get_or_insert(v.signum());
        if let Some((t, prev)) = self.last {
            if prev.signum() != v.signum() {
                self.times.push(
                    self.zero_since
                        .unwrap_or(t + (time - t) * (-prev) / (v - prev)),
                );
            }
        }
        self.zero_since = None;
        self.last = Some((time, v));
    }
    fn finish(mut self, pair: &Pair, looping: bool, end: f32) -> Value {
        if looping
            && self.starts_at_zero
            && self.zero_since.is_some()
            && self.last.map(|(_, v)| v.signum()) != self.first_sign
        {
            self.times.insert(0, 0.);
        }
        let mut intervals: Vec<_> = self.times.windows(2).map(|p| p[1] - p[0]).collect();
        if looping {
            if let (Some(first), Some(last)) = (self.times.first(), self.times.last()) {
                intervals.push(end - last + first);
            }
        }
        json!({"pair":pair,"times_seconds":self.times,"intervals_seconds":intervals})
    }
}
#[derive(Serialize)]
pub struct Measurement {
    clip: String,
    duration_seconds: f32,
    fps: u16,
    sample_count: u32,
    coordinate_system: &'static str,
    space: &'static str,
    relative_to: Option<String>,
    joint_order: Vec<String>,
    pub positions: BTreeMap<String, Range>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    morph_weight_ranges: BTreeMap<String, BTreeMap<String, WeightRange>>,
    crossings: Vec<Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    contacts: BTreeMap<String, Vec<crate::solve::Interval>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frames: Option<Vec<Value>>,
}
fn pose(a: &Asset, clip: &str, time: f32, relative: Option<usize>) -> Result<(Vec<Mat4>, Mat4)> {
    let m = world_matrices(&animation::sample_bones(a, clip, time, false)?);
    let basis = if let Some(i) = relative {
        if m[i].determinant() == 0. {
            return Err(format!("singular reference joint at {time}s"));
        }
        m[i].inverse()
    } else {
        Mat4::IDENTITY
    };
    Ok((m, basis))
}

#[derive(Default, Serialize)]
pub struct Peak {
    angle_degrees: f32,
    angle_seconds: f32,
    distance_m: f32,
    seconds: f32,
}
/// Compare positions at the same instant, including the exact endpoint. Short clips hold their last pose.
/// `requests` name the same joints on each rig, in the same order; results use the left names.
pub fn peak_differences(
    assets: [&Asset; 2],
    names: [&str; 2],
    ends: [f32; 2],
    requests: [&Request; 2],
) -> Result<BTreeMap<String, Peak>> {
    let end = ends[0].max(ends[1]);
    let fps = requests[0].fps;
    let intervals = frame_count(end, fps)?;
    let relative_index = |side: usize| {
        requests[side]
            .relative_to
            .as_ref()
            .map(|n| animation::joint_index(assets[side], n))
            .transpose()
    };
    let relative = [relative_index(0)?, relative_index(1)?];
    if requests[0].joints.len() != requests[1].joints.len() {
        return Err("joint lists differ in length".into());
    }
    let mut peaks = requests[0]
        .joints
        .iter()
        .zip(&requests[1].joints)
        .map(|(l, r)| {
            Ok((
                l,
                animation::joint_index(assets[0], l)?,
                animation::joint_index(assets[1], r)?,
                Peak::default(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    for tick in 0..=if end == 0. { 0 } else { intervals } {
        let time = (tick as f32 / f32::from(fps)).min(end);
        let (left, l) = pose(assets[0], names[0], time.min(ends[0]), relative[0])?;
        let (right, r) = pose(assets[1], names[1], time.min(ends[1]), relative[1])?;
        for (_, i, j, peak) in &mut peaks {
            let p = l.transform_point3(left[*i].w_axis.truncate());
            let q = r.transform_point3(right[*j].w_axis.truncate());
            let distance = p.distance(q);
            if !distance.is_finite() {
                return Err(format!("nonfinite joint difference at {time}s"));
            }
            let lq = (l * left[*i]).to_scale_rotation_translation().1.normalize();
            let rq = (r * right[*j])
                .to_scale_rotation_translation()
                .1
                .normalize();
            let angle = crate::animation::rotation_distance(lq, rq).to_degrees();
            if angle > peak.angle_degrees {
                peak.angle_degrees = angle;
                peak.angle_seconds = time;
            }
            if distance > peak.distance_m {
                peak.distance_m = distance;
                peak.seconds = time;
            }
        }
    }
    Ok(peaks
        .into_iter()
        .map(|(n, _, _, p)| (n.clone(), p))
        .collect())
}
pub fn sample(
    a: &Asset,
    clip: &str,
    request: &Request,
    include_frames: bool,
) -> Result<Measurement> {
    let end = animation::clip_duration(a, clip)?;
    let intervals = frame_count(end, request.fps)?;
    let count = if end == 0. { 1 } else { intervals + 1 };
    let mut selection = request.morphs.clone();
    if request.joints.is_empty() && selection.is_empty() {
        if let Some(tracks) = a.morph_tracks.get(clip) {
            selection.extend(
                tracks
                    .iter()
                    .map(|(mesh, track)| (mesh.clone(), track.targets.clone())),
            );
        }
    }
    if request.joints.iter().collect::<BTreeSet<_>>().len() != request.joints.len()
        || (request.joints.is_empty() && selection.is_empty())
    {
        return Err("specify distinct joints or morph targets to sample".into());
    }
    let mut morph_weight_ranges = BTreeMap::new();
    for (mesh_name, targets) in selection {
        let mesh = crate::mesh(a, &mesh_name)?;
        if targets.is_empty() || targets.iter().collect::<BTreeSet<_>>().len() != targets.len() {
            return Err(format!("specify distinct morph targets for '{mesh_name}'"));
        }
        let mut ranges = BTreeMap::new();
        for name in targets {
            if !mesh.morphs.contains_key(&name) {
                return Err(format!("unknown morph '{name}' on '{mesh_name}'"));
            }
            ranges.insert(
                name,
                WeightRange {
                    min: f32::INFINITY,
                    max: f32::NEG_INFINITY,
                },
            );
        }
        morph_weight_ranges.insert(mesh_name, ranges);
    }
    let selected = request.joints.len()
        + morph_weight_ranges
            .values()
            .map(BTreeMap::len)
            .sum::<usize>();
    if include_frames && u64::from(count) * selected as u64 > 1_000_000 {
        return Err("batch exceeds one million samples; reduce the rate or selection".into());
    }
    let joints = request
        .joints
        .iter()
        .map(|j| animation::joint_index(a, j))
        .collect::<Result<Vec<_>>>()?;
    let relative = request
        .relative_to
        .as_ref()
        .map(|n| animation::joint_index(a, n))
        .transpose()?;
    let mut crossings = Vec::new();
    for pair in &request.crossings {
        if pair.axis.index() >= 3 || pair.first == pair.second {
            return Err("a crossing requires two different joints and an x, y or z axis".into());
        }
        crossings.push((
            animation::joint_index(a, &pair.first)?,
            animation::joint_index(a, &pair.second)?,
            Crossings::default(),
        ));
    }
    let mut bounds =
        vec![(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)); joints.len()];
    let mut frames = include_frames.then(Vec::new);
    for frame in 0..count {
        let t = if frame + 1 == count {
            end
        } else {
            frame as f32 / f32::from(request.fps)
        };
        let (m, basis) = pose(a, clip, t, relative)?;
        let mut positions = Vec::new();
        let mut matrices = Vec::new();
        for (&i, (min, max)) in joints.iter().zip(&mut bounds) {
            let matrix = basis * m[i];
            if !matrix.is_finite() {
                return Err(format!("nonfinite joint transform at {t}s"));
            }
            let p = matrix.w_axis.truncate();
            *min = min.min(p);
            *max = max.max(p);
            if include_frames {
                positions.push(p);
                if request.transforms {
                    matrices.push(matrix.to_cols_array());
                }
            }
        }
        for (pair, (i, j, state)) in request.crossings.iter().zip(&mut crossings) {
            let delta = basis.transform_vector3((m[*i].w_axis - m[*j].w_axis).truncate());
            if !delta.is_finite() {
                return Err(format!("nonfinite separation at {t}s"));
            }
            state.push(t, delta[pair.axis.index()]);
        }
        let mut frame_weights = BTreeMap::new();
        for (mesh, ranges) in &mut morph_weight_ranges {
            let values = animation::sample_weights(a, mesh, clip, t, false)?;
            let mut selected = BTreeMap::new();
            for (target, range) in ranges {
                let value = values[target];
                range.min = range.min.min(value);
                range.max = range.max.max(value);
                if include_frames {
                    selected.insert(target, value);
                }
            }
            if include_frames {
                frame_weights.insert(mesh, selected);
            }
        }
        if let Some(frames) = &mut frames {
            let mut row = json!({"seconds":t,"positions":positions});
            if !frame_weights.is_empty() {
                row["morph_weights"] = json!(frame_weights);
            }
            if request.transforms {
                row["matrices"] = json!(matrices);
            }
            if !a.sockets.is_empty() {
                row["sockets"] = json!(crate::attributes::socket_matrices(a, &m, basis)?);
            }
            frames.push(row);
        }
    }
    let positions = request
        .joints
        .iter()
        .cloned()
        .zip(bounds.into_iter().map(|(min, max)| Range {
            min,
            max,
            range: max - min,
        }))
        .collect();
    let crossings = crossings
        .into_iter()
        .zip(&request.crossings)
        .map(|((_, _, state), pair)| state.finish(pair, a.looping.contains(clip), end))
        .collect();
    Ok(Measurement {
        contacts: request
            .contacts
            .iter()
            .map(|c| {
                Ok((
                    c.joint.clone(),
                    crate::solve::contacts(a, clip, c, request.fps)?,
                ))
            })
            .collect::<Result<_>>()?,
        clip: clip.into(),
        duration_seconds: end,
        fps: request.fps,
        sample_count: count,
        coordinate_system: "right-handed, Y-up, metres, ordered XYZ",
        space: if relative.is_some() { "joint" } else { "model" },
        relative_to: request.relative_to.clone(),
        joint_order: request.joints.clone(),
        positions,
        morph_weight_ranges,
        crossings,
        frames,
    })
}
