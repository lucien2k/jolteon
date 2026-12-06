use crate::{
    animation::{self, Curve, Point, Property, Track},
    model::*,
    playback::frame_count,
};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn fps() -> u16 {
    24
}
fn one() -> f32 {
    1.
}
fn default_axis() -> Vec3 {
    Vec3::Y
}
fn limit() -> f32 {
    180.
}
fn positive(n: f32) -> bool {
    n.is_finite() && n >= 0.
}
#[derive(Clone, Deserialize)]
#[serde(untagged)]
pub enum Target {
    Point(Vec3),
    Joint {
        joint: String,
        #[serde(default)]
        offset: Vec3,
    },
    Socket {
        socket: String,
        #[serde(default)]
        offset: Vec3,
    },
}
impl Target {
    fn position(&self, a: &Asset, world: &[Mat4]) -> Result<Vec3> {
        Ok(match self {
            Self::Point(p) => *p,
            Self::Joint { joint, offset } => {
                world[animation::joint_index(a, joint)?].transform_point3(*offset)
            }
            Self::Socket { socket, offset } => {
                let s = a
                    .sockets
                    .get(socket)
                    .ok_or_else(|| format!("missing socket '{socket}'"))?;
                let parent = s
                    .parent
                    .as_ref()
                    .map(|n| animation::joint_index(a, n).map(|i| world[i]))
                    .transpose()?
                    .unwrap_or(Mat4::IDENTITY);
                (parent * Mat4::from_scale_rotation_translation(s.scale, s.rotation, s.translation))
                    .transform_point3(*offset)
            }
        })
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reach {
    pub chain: [String; 3],
    pub target: Target,
    pub pole: Vec3,
    #[serde(default = "one")]
    weight: f32,
    #[serde(default)]
    effector_offset: Vec3,
    start: Option<f32>,
    end: Option<f32>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contact {
    pub joint: String,
    #[serde(default = "default_axis")]
    pub up: Vec3,
    pub ground: f32,
    pub height: f32,
    pub speed: f32,
    #[serde(default)]
    pub surface_velocity: Vec3,
    #[serde(default)]
    pub offset: Vec3,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Passing {
    joint: String,
    axis: Vec3,
}
#[derive(Clone, Serialize)]
pub struct Interval {
    pub start: f32,
    pub end: f32,
    pub slide_m: f32,
    pub anchor: Vec3,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    Ik {
        clip: String,
        #[serde(flatten)]
        reach: Reach,
        #[serde(default = "fps")]
        fps: u16,
    },
    LookAt {
        clip: String,
        joint: String,
        axis: Vec3,
        target: Target,
        #[serde(default = "limit")]
        limit_degrees: f32,
        #[serde(default = "one")]
        weight: f32,
        start: Option<f32>,
        end: Option<f32>,
        #[serde(default = "fps")]
        fps: u16,
    },
    FootLock {
        clip: String,
        chain: [String; 3],
        pelvis: String,
        pole: Vec3,
        contact: Contact,
        preserve_passing: Option<Passing>,
        #[serde(default = "fps")]
        fps: u16,
    },
    RootMotion {
        clip: String,
        hips: String,
        root: String,
        #[serde(default)]
        create_root: bool,
        #[serde(default)]
        offset: Vec3,
        in_place: bool,
        #[serde(default = "default_axis")]
        up: Vec3,
        #[serde(default = "fps")]
        fps: u16,
    },
    MirrorClip {
        clip: String,
        name: String,
        pairs: BTreeMap<String, String>,
        plane: Vec3,
        #[serde(default = "fps")]
        fps: u16,
    },
    BlendClips {
        clip: String,
        other: String,
        name: String,
        mode: Blend,
        #[serde(default = "one")]
        weight: f32,
        start: Option<f32>,
        end: Option<f32>,
        #[serde(default = "fps")]
        fps: u16,
    },
    LoopFix {
        clip: String,
        window: f32,
        #[serde(default = "fps")]
        fps: u16,
    },
    ReduceKeys {
        clip: String,
        position_m: f32,
        angle_degrees: f32,
    },
    TimeWarp {
        clip: String,
        points: Vec<[f32; 2]>,
    },
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    Crossfade,
    Additive,
}
fn duration(a: &Asset, clip: &str) -> Result<f32> {
    animation::clip_duration(a, clip)
}
fn timeline(a: &Asset, clip: &str, fps: u16) -> Result<Vec<f32>> {
    let end = duration(a, clip)?;
    let frames = frame_count(end, fps)?;
    let mut times = (0..frames)
        .map(|i| i as f32 / fps as f32)
        .collect::<Vec<_>>();
    times.push(end);
    for track in &a.clips[clip] {
        for curve in track.curves.values() {
            for (i, k) in curve.keys.iter().enumerate() {
                times.push(k.time);
                if i > 0 && curve.interpolation == animation::Interpolation::Step {
                    times.push(k.time.next_down());
                }
            }
        }
    }
    for track in a.morph_tracks.get(clip).into_iter().flat_map(|meshes| meshes.values()) {
        for (i, key) in track.keys.iter().enumerate() {
            times.push(key.time);
            if i > 0 && track.interpolation == animation::Interpolation::Step {
                times.push(key.time.next_down());
            }
        }
    }
    times.sort_by(f32::total_cmp);
    times.dedup();
    Ok(times)
}
fn interval(start: Option<f32>, end: Option<f32>, duration: f32) -> Result<(f32, f32)> {
    let (s, e) = (start.unwrap_or(0.), end.unwrap_or(duration));
    if !positive(s) || !positive(e) || s > e || e > duration {
        return Err("time range outside clip".into());
    }
    Ok((s, e))
}
fn ids(a: &Asset, names: &[String; 3]) -> Result<[usize; 3]> {
    let [a0, a1, a2] = names.each_ref().map(|s| animation::joint_index(a, s));
    let (a0, a1, a2) = (a0?, a1?, a2?);
    if a.bones[a1].parent != Some(a0) || a.bones[a2].parent != Some(a1) {
        return Err("IK chain must name three successive joints".into());
    }
    Ok([a0, a1, a2])
}
fn quat(m: Mat4) -> Quat {
    m.to_scale_rotation_translation().1.normalize()
}
fn set_world_rotation(pose: &mut [Bone], w: &[Mat4], i: usize, q: Quat, weight: f32) {
    let parent = pose[i].parent.map_or(Quat::IDENTITY, |p| quat(w[p]));
    pose[i].rotation = pose[i]
        .rotation
        .slerp((parent.inverse() * q).normalize(), weight)
        .normalize();
}
fn align(
    pose: &mut [Bone],
    world: &[Mat4],
    i: usize,
    from: Vec3,
    to: Vec3,
    weight: f32,
) -> Result<()> {
    let from = from.try_normalize().ok_or("zero length aim axis")?;
    let to = to
        .try_normalize()
        .ok_or("aim target coincides with joint")?;
    set_world_rotation(
        pose,
        world,
        i,
        Quat::from_rotation_arc(from, to) * quat(world[i]),
        weight,
    );
    Ok(())
}
fn ik(
    pose: &mut [Bone],
    chain: [usize; 3],
    target: Vec3,
    pole: Vec3,
    weight: f32,
    offset: Vec3,
) -> Result<()> {
    if !(0.0..=1.).contains(&weight) || !target.is_finite() || !pole.is_finite() {
        return Err("invalid IK target, pole or weight".into());
    }
    let [a, b, c] = chain;
    let w = world_matrices(pose);
    let pos = |i: usize| w[i].w_axis.truncate();
    let orientation = quat(w[c]);
    let end = target - w[c].transform_vector3(offset);
    let (ab, bc) = (pos(a).distance(pos(b)), pos(b).distance(pos(c)));
    if ab < 1e-7 || bc < 1e-7 {
        return Err("IK chain has zero-length segment".into());
    }
    let line = (end - pos(a))
        .try_normalize()
        .unwrap_or((pos(c) - pos(a)).try_normalize().unwrap_or(Vec3::X));
    let perpendicular = |v: Vec3| (v - line * line.dot(v)).try_normalize();
    let bend = perpendicular(pole)
        .or_else(|| perpendicular(pos(b) - pos(a)))
        .unwrap_or_else(|| line.any_orthonormal_vector());
    let d = end
        .distance(pos(a))
        .clamp((ab - bc).abs().max(1e-7), ab + bc);
    let x = (ab * ab + d * d - bc * bc) / (2. * d);
    let bgoal = pos(a) + line * x + bend * (ab * ab - x * x).max(0.).sqrt();
    align(pose, &w, a, pos(b) - pos(a), bgoal - pos(a), weight)?;
    let w = world_matrices(pose);
    let bp = w[b].w_axis.truncate();
    align(
        pose,
        &w,
        b,
        w[c].w_axis.truncate() - bp,
        pos(a) + line * d - bp,
        weight,
    )?;
    let w = world_matrices(pose);
    set_world_rotation(pose, &w, c, orientation, weight);
    Ok(())
}
type Paths = BTreeSet<(usize, Property)>;
fn rotations(ids: &[usize]) -> Paths {
    ids.iter().map(|&i| (i, Property::Rotation)).collect()
}
fn all(a: &Asset) -> Paths {
    (0..a.bones.len())
        .flat_map(|i| [Property::Translation, Property::Rotation, Property::Scale].map(|p| (i, p)))
        .collect()
}
fn bake(
    a: &mut Asset,
    clip: &str,
    name: &str,
    times: &[f32],
    paths: &Paths,
    mut edit: impl FnMut(&Asset, f32, &mut [Bone]) -> Result<()>,
) -> Result<()> {
    if name != clip && (name.is_empty() || a.clips.contains_key(name)) {
        return Err("choose a new clip name".into());
    }
    if times.len().saturating_mul(paths.len()) > 8_000_000 {
        return Err("clip bake exceeds eight million channel samples".into());
    }
    let mut curves = BTreeMap::<(usize, Property), Curve>::new();
    for &time in times {
        let mut posed = animation::sample_bones(a, clip, time, false)?;
        edit(a, time, &mut posed)?;
        for &(i, p) in paths {
            let b = &posed[i];
            let curve = curves.entry((i, p)).or_default();
            let value = match p {
                Property::Translation => b.translation.to_array().to_vec(),
                Property::Scale => b.scale.to_array().to_vec(),
                Property::Rotation => {
                    let mut q = b.rotation;
                    if curve.keys.last().is_some_and(|k| {
                        animation::vector(&k.value).dot(glam::Vec4::from_array(q.to_array())) < 0.
                    }) {
                        q = -q;
                    }
                    q.to_array().to_vec()
                }
            };
            curve.keys.push(Point::new(time, value));
        }
    }
    if name != clip {
        a.clips.insert(name.into(), a.clips[clip].clone());
        if let Some(weights) = a.morph_tracks.get(clip).cloned() {
            a.morph_tracks.insert(name.into(), weights);
        }
        if a.looping.contains(clip) {
            a.looping.insert(name.into());
        }
        if let Some(meta) = a.clip_extras.get(clip).cloned() {
            a.clip_extras.insert(name.into(), meta);
        }
    }
    for ((i, p), curve) in curves {
        animation::track_mut(a, name.into(), i)?
            .curves
            .insert(p, curve);
    }
    Ok(())
}
pub fn reach(a: &mut Asset, clip: &str, r: &Reach, fps: u16) -> Result<()> {
    let chain = ids(a, &r.chain)?;
    let (s, e) = interval(r.start, r.end, duration(a, clip)?)?;
    let mut times = timeline(a, clip, fps)?;
    times.extend([s, e]);
    times.sort_by(f32::total_cmp);
    times.dedup();
    bake(a, clip, clip, &times, &rotations(&chain), |a, t, p| {
        if t >= s && t <= e {
            let w = world_matrices(p);
            ik(
                p,
                chain,
                r.target.position(a, &w)?,
                r.pole,
                r.weight,
                r.effector_offset,
            )?
        }
        Ok(())
    })
}
pub fn contacts(a: &Asset, clip: &str, c: &Contact, fps: u16) -> Result<Vec<Interval>> {
    let i = animation::joint_index(a, &c.joint)?;
    let up = c.up.try_normalize().ok_or("zero up axis")?;
    if !positive(c.height) || !positive(c.speed) || !c.ground.is_finite() {
        return Err("invalid contact thresholds".into());
    }
    let end = duration(a, clip)?;
    let n = frame_count(end, fps)?;
    let mut samples = Vec::new();
    for i_frame in 0..=n {
        let t = (i_frame as f32 / fps as f32).min(end);
        let pose = animation::sample_bones(a, clip, t, false)?;
        samples.push((t, world_matrices(&pose)[i].transform_point3(c.offset)));
    }
    let mut out = Vec::<Interval>::new();
    let mut active = false;
    for (i, &(t, p)) in samples.iter().enumerate() {
        let (t0, p0) = samples[i.saturating_sub(1)];
        let (t1, p1) = samples[(i + 1).min(samples.len() - 1)];
        let speed = ((p1 - p0) / (t1 - t0).max(1e-8) - c.surface_velocity).length();
        if p.dot(up) > c.ground + c.height || speed > c.speed {
            active = false;
            continue;
        }
        if !active {
            out.push(Interval {
                start: t,
                end: t,
                slide_m: 0.,
                anchor: p,
            });
            active = true;
        }
        let hit = out.last_mut().unwrap();
        let delta = p - hit.anchor - (t - hit.start) * c.surface_velocity;
        hit.slide_m = hit.slide_m.max((delta - up * delta.dot(up)).length());
        hit.end = t;
    }
    Ok(out)
}
// Translate a planted trajectory along the gait axis so it still passes the
// other foot at the original time. This keeps contact stationary in surface space.
fn anchor_at_passing(
    asset: &Asset,
    clip: &str,
    contact: &Contact,
    passing: &Passing,
    fps: u16,
    intervals: &mut [Interval],
) -> Result<()> {
    let axis = passing.axis.try_normalize().ok_or("zero passing axis")?;
    let foot = animation::joint_index(asset, &contact.joint)?;
    let other = animation::joint_index(asset, &passing.joint)?;
    if foot == other {
        return Err("passing requires a second joint".into());
    }
    for lock in intervals {
        let start = (lock.start * fps as f32).round() as usize;
        let end = (lock.end * fps as f32).round() as usize;
        let mut previous: Option<(f32, f32, f32)> = None;
        for frame in start..=end {
            let time = (frame as f32 / fps as f32).min(lock.end);
            let pose = world_matrices(&animation::sample_bones(asset, clip, time, false)?);
            let foot_pos = pose[foot].transform_point3(contact.offset).dot(axis);
            let separation = foot_pos - pose[other].w_axis.truncate().dot(axis);
            if let Some((t0, f0, s0)) = previous {
                if separation != s0 && separation * s0 <= 0. {
                    let u = s0 / (s0 - separation);
                    let crossing = t0 + (time - t0) * u;
                    let desired = f0 + (foot_pos - f0) * u;
                    let planted = lock.anchor + (crossing - lock.start) * contact.surface_velocity;
                    lock.anchor += axis * (desired - planted.dot(axis));
                    break;
                }
            }
            previous = Some((time, foot_pos, separation));
        }
    }
    Ok(())
}
fn move_world(p: &mut [Bone], w: &[Mat4], i: usize, delta: Vec3) {
    p[i].translation += p[i]
        .parent
        .map_or(delta, |j| w[j].inverse().transform_vector3(delta));
}

impl Operation {
    pub fn apply(self, a: &mut Asset) -> Result<Value> {
        match self {
            Self::Ik {
                clip,
                reach: r,
                fps,
            } => reach(a, &clip, &r, fps)?,
            Self::LookAt {
                clip,
                joint,
                axis,
                target,
                limit_degrees,
                weight,
                start,
                end,
                fps,
            } => {
                if !positive(limit_degrees) || !(0.0..=1.).contains(&weight) {
                    return Err("invalid look-at limit or weight".into());
                }
                let joint = animation::joint_index(a, &joint)?;
                let (s, e) = interval(start, end, duration(a, &clip)?)?;
                bake(
                    a,
                    &clip,
                    &clip,
                    &timeline(a, &clip, fps)?,
                    &rotations(&[joint]),
                    |a, t, p| {
                        if t < s || t > e {
                            return Ok(());
                        }
                        let w = world_matrices(p);
                        let from = w[joint].transform_vector3(axis);
                        let to = target.position(a, &w)? - w[joint].w_axis.truncate();
                        let angle = from.angle_between(to);
                        let blend = weight * (limit_degrees.to_radians() / angle.max(1e-7)).min(1.);
                        align(p, &w, joint, from, to, blend)
                    },
                )?;
            }
            Self::FootLock {
                clip,
                chain,
                pelvis,
                pole,
                contact,
                preserve_passing,
                fps,
            } => {
                if chain[2] != contact.joint {
                    return Err("contact must use chain end".into());
                }
                let chain = ids(a, &chain)?;
                let pelvis = animation::joint_index(a, &pelvis)?;
                let mut ancestor = a.bones[chain[0]].parent;
                while ancestor.is_some() && ancestor != Some(pelvis) {
                    ancestor = a.bones[ancestor.unwrap()].parent;
                }
                if ancestor.is_none() {
                    return Err("pelvis must be an ancestor of the leg".into());
                }
                let mut intervals = contacts(a, &clip, &contact, fps)?;
                if let Some(passing) = preserve_passing {
                    anchor_at_passing(a, &clip, &contact, &passing, fps, &mut intervals)?;
                }
                let mut paths = rotations(&chain);
                paths.insert((pelvis, Property::Translation));
                bake(
                    a,
                    &clip,
                    &clip,
                    &timeline(a, &clip, fps)?,
                    &paths,
                    |_, t, p| {
                        let Some(lock) = intervals.iter().find(|i| t >= i.start && t <= i.end)
                        else {
                            return Ok(());
                        };
                        let w = world_matrices(p);
                        let [a, b, c] = chain.map(|i| w[i].w_axis.truncate());
                        let anchor = lock.anchor + (t - lock.start) * contact.surface_velocity;
                        let delta = anchor - w[chain[2]].transform_vector3(contact.offset) - a;
                        let excess = delta.length() - a.distance(b) - b.distance(c);
                        if excess > 0. {
                            move_world(p, &w, pelvis, delta.normalize_or_zero() * excess);
                        }
                        ik(p, chain, anchor, pole, 1., contact.offset)
                    },
                )?;
                return Ok(json!({"contact_intervals":intervals}));
            }
            Self::RootMotion {
                clip,
                hips,
                root,
                create_root,
                offset,
                in_place,
                up,
                fps,
            } => {
                if create_root {
                    if root.is_empty() || a.bones.iter().any(|b| b.name == root) {
                        return Err("create_root requires a new joint name".into());
                    }
                    for bone in &mut a.bones {
                        bone.parent = Some(bone.parent.map_or(0, |p| p + 1));
                    }
                    a.bones.insert(
                        0,
                        Bone {
                            name: root.clone(),
                            parent: None,
                            translation: Vec3::ZERO,
                            rotation: Quat::IDENTITY,
                            scale: Vec3::ONE,
                        },
                    );
                    for mesh in &mut a.meshes {
                        for weights in &mut mesh.weights {
                            *weights = std::mem::take(weights)
                                .into_iter()
                                .map(|(i, w)| (i + 1, w))
                                .collect();
                        }
                        if !mesh.inverse_binds.is_empty() {
                            mesh.inverse_binds.insert(0, Mat4::IDENTITY);
                        }
                    }
                    for tracks in a.clips.values_mut() {
                        for t in tracks {
                            t.bone += 1;
                        }
                    }
                }
                let hips = animation::joint_index(a, &hips)?;
                let root = animation::joint_index(a, &root)?;
                if a.bones[root].parent.is_some() {
                    return Err("root_motion needs a root joint".into());
                }
                let mut parent = Some(hips);
                while parent.is_some() && parent != Some(root) {
                    parent = a.bones[parent.unwrap()].parent;
                }
                if parent.is_none() {
                    return Err("hip is outside root hierarchy".into());
                }
                let up = up.try_normalize().ok_or("zero up axis")?;
                let horizontal = |p: Vec3| p - up * p.dot(up);
                let initial = world_matrices(&animation::sample_bones(a, &clip, 0., false)?);
                let h = initial[hips].transform_point3(offset);
                let r0 = initial[root].w_axis.truncate();
                let times = timeline(a, &clip, fps)?;
                let mut travel = 0.;
                let mut last = Vec3::ZERO;
                bake(
                    a,
                    &clip,
                    &clip,
                    &times,
                    &[(root, Property::Translation), (hips, Property::Translation)].into(),
                    |_, _, p| {
                        let w = world_matrices(p);
                        let displacement = horizontal(w[hips].transform_point3(offset) - h);
                        let original = horizontal(w[root].w_axis.truncate() - r0);
                        let root_delta = if in_place {
                            -original
                        } else {
                            displacement - original
                        };
                        move_world(p, &w, root, root_delta);
                        let moved = world_matrices(p);
                        let hip_delta = if in_place {
                            -displacement - root_delta
                        } else {
                            -root_delta
                        };
                        if hips != root {
                            move_world(p, &moved, hips, hip_delta);
                        }
                        let delta = if in_place { Vec3::ZERO } else { displacement };
                        travel += (delta - last).length();
                        last = delta;
                        Ok(())
                    },
                )?;
                let end = duration(a, &clip)?;
                let extras = a
                    .clip_extras
                    .entry(clip)
                    .or_insert(json!({}))
                    .as_object_mut()
                    .ok_or("root motion extras must be an object")?;
                extras.insert("actorTravelMeters".into(), json!(last));
                extras.insert("travelDistanceMeters".into(), json!(travel));
                extras.insert(
                    "groundSpeedMetersPerSecond".into(),
                    json!(if end > 0. { travel / end } else { 0. }),
                );
            }
            Self::LoopFix { clip, window, fps } => {
                let end = duration(a, &clip)?;
                if !positive(window) || window <= 0. || window > end {
                    return Err("loop window outside clip".into());
                }
                let mut times = timeline(a, &clip, fps)?;
                times.push(end - window);
                times.sort_by(f32::total_cmp);
                times.dedup();
                let first = animation::sample_bones(a, &clip, 0., false)?;
                let last = animation::sample_bones(a, &clip, end, false)?;
                bake(
                    a,
                    &clip,
                    &clip,
                    &times,
                    &all(a),
                    |_, t, p| {
                        let w = ((t - (end - window)) / window).clamp(0., 1.);
                        for ((b, f), l) in p.iter_mut().zip(&first).zip(&last) {
                            b.translation += (f.translation - l.translation) * w;
                            b.rotation = (Quat::IDENTITY
                                .slerp(f.rotation * l.rotation.inverse(), w)
                                * b.rotation)
                                .normalize();
                            b.scale += (f.scale - l.scale) * w;
                        }
                        Ok(())
                    },
                )?;
                morphs::close_loop(a, &clip, end, window, &times);
                a.looping.insert(clip);
            }
            Self::MirrorClip {
                clip,
                name,
                pairs,
                plane,
                fps,
            } => {
                let n = plane.try_normalize().ok_or("zero mirror plane normal")?;
                let reflect = |v: Vec3| v - 2. * n * n.dot(v);
                let mut map: Vec<_> = (0..a.bones.len()).collect();
                let mut assigned = BTreeSet::new();
                for (from, to) in pairs {
                    let i = animation::joint_index(a, &from)?;
                    let j = animation::joint_index(a, &to)?;
                    if !assigned.insert(i) || !assigned.insert(j) {
                        return Err("mirror pairs must be disjoint".into());
                    }
                    map[i] = j;
                    map[j] = i;
                }
                let rest = a.bind_matrices();
                bake(
                    a,
                    &clip,
                    &name,
                    &timeline(a, &clip, fps)?,
                    &all(a),
                    |_, _, p| {
                        let w = world_matrices(p);
                        let mut global = Vec::new();
                        for (i, b) in p.iter_mut().enumerate() {
                            let j = map[i];
                            let delta = quat(w[j]) * quat(rest[j]).inverse();
                            let q = Quat::from_xyzw(
                                -reflect(delta.xyz()).x,
                                -reflect(delta.xyz()).y,
                                -reflect(delta.xyz()).z,
                                delta.w,
                            )
                            .normalize()
                                * quat(rest[i]);
                            let pos = rest[i].w_axis.truncate()
                                + reflect(w[j].w_axis.truncate() - rest[j].w_axis.truncate());
                            let scale = w[j].to_scale_rotation_translation().0
                                / rest[j].to_scale_rotation_translation().0
                                * rest[i].to_scale_rotation_translation().0;
                            let transform = Mat4::from_scale_rotation_translation(scale, q, pos);
                            let local = b.parent.map_or(transform, |k: usize| {
                                let parent: Mat4 = global[k];
                                parent.inverse() * transform
                            });
                            (b.scale, b.rotation, b.translation) =
                                local.to_scale_rotation_translation();
                            b.rotation = b.rotation.normalize();
                            global.push(transform);
                        }
                        Ok(())
                    },
                )?;
            }
            Self::BlendClips {
                clip,
                other,
                name,
                mode,
                weight,
                start,
                end,
                fps,
            } => {
                if !(0.0..=1.).contains(&weight) {
                    return Err("blend weight outside 0..1".into());
                }
                let (s, e) = interval(start, end, duration(a, &clip)?)?;
                let other_end = duration(a, &other)?;
                let mut times = timeline(a, &clip, fps)?;
                if a.morph_tracks.contains_key(&clip) || a.morph_tracks.contains_key(&other) {
                    let base_end = duration(a, &clip)?;
                    times.extend(timeline(a, &other, fps)?.into_iter().filter(|t| *t <= base_end));
                    times.extend([s, e]);
                    if s > 0. { times.push(s.next_down()); }
                    if e < base_end { times.push(e.next_up()); }
                    times.sort_by(f32::total_cmp);
                    times.dedup();
                }
                let weights = morphs::blend(a, &clip, &other, &mode, weight, s, e, &times)?;
                bake(
                    a,
                    &clip,
                    &name,
                    &times,
                    &all(a),
                    |a, t, p| {
                        let f = if e == s {
                            if t >= e {
                                1.
                            } else {
                                0.
                            }
                        } else {
                            ((t - s) / (e - s)).clamp(0., 1.)
                        };
                        let layer = animation::sample_bones(a, &other, t.min(other_end), false)?;
                        for ((b, v), rest) in p.iter_mut().zip(layer).zip(&a.bones) {
                            match mode {
                                Blend::Crossfade => {
                                    let f = f * weight;
                                    b.translation = b.translation.lerp(v.translation, f);
                                    b.rotation = b.rotation.slerp(v.rotation, f);
                                    b.scale = b.scale.lerp(v.scale, f);
                                }
                                Blend::Additive => {
                                    if (s..=e).contains(&t) {
                                        b.translation +=
                                            (v.translation - rest.translation) * weight;
                                        b.rotation = (b.rotation
                                            * Quat::IDENTITY.slerp(
                                                rest.rotation.inverse() * v.rotation,
                                                weight,
                                            ))
                                        .normalize();
                                        b.scale *= Vec3::ONE.lerp(v.scale / rest.scale, weight);
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                if !weights.is_empty() { a.morph_tracks.insert(name, weights); }
            }
            Self::ReduceKeys {
                clip,
                position_m,
                angle_degrees,
            } => return reduce(a, &clip, position_m, angle_degrees),
            Self::TimeWarp { clip, points } => warp(a, &clip, &points)?,
        }
        Ok(json!({"updated":true}))
    }
}

fn reduce(a: &mut Asset, clip: &str, position: f32, angle: f32) -> Result<Value> {
    if !positive(position) || !positive(angle) {
        return Err("invalid key reduction tolerance".into());
    }
    let original = a.clips.get(clip).ok_or("unknown clip")?.clone();
    let count = |ts: &[Track]| {
        ts.iter()
            .flat_map(|t| t.curves.values())
            .map(|c| c.keys.len())
            .sum::<usize>()
    };
    let before = count(&original);
    let mut times = timeline(a, clip, 60)?;
    times.extend(
        times
            .windows(2)
            .map(|t| (t[0] + t[1]) * 0.5)
            .collect::<Vec<_>>(),
    );
    times.sort_by(f32::total_cmp);
    times.dedup();
    let reference: Vec<_> = times
        .iter()
        .map(|&t| animation::sample_bones(a, clip, t, false).map(|p| world_matrices(&p)))
        .collect::<Result<_>>()?;
    // Simplify against the original curve, then check world-space errors including descendants.
    for (track_i, track) in original.iter().enumerate() {
        for (&path, curve) in &track.curves {
            if curve.interpolation != animation::Interpolation::Linear || curve.keys.len() < 3 {
                continue;
            }
            let mut keep = vec![false; curve.keys.len()];
            keep[0] = true;
            keep[curve.keys.len() - 1] = true;
            let mut pending = vec![(0, curve.keys.len() - 1)];
            let tolerance = if path == Property::Rotation {
                angle.to_radians()
            } else {
                position
            };
            while let Some((start, end)) = pending.pop() {
                if start + 1 >= end {
                    continue;
                }
                let segment = Curve {
                    interpolation: curve.interpolation,
                    keys: vec![curve.keys[start].clone(), curve.keys[end].clone()],
                };
                let mut peak = 0.;
                let mut index = start;
                for (i, k) in curve.keys[start + 1..end].iter().enumerate() {
                    let approx = segment.sample(path, k.time)?.0;
                    let actual = animation::vector(&k.value);
                    let error = if path == Property::Rotation {
                        animation::rotation_distance(
                            Quat::from_vec4(actual),
                            Quat::from_vec4(approx),
                        )
                    } else {
                        actual.distance(approx)
                    };
                    if error > peak {
                        peak = error;
                        index = start + 1 + i;
                    }
                }
                if peak > tolerance {
                    keep[index] = true;
                    pending.extend([(start, index), (index, end)]);
                }
            }
            let keys = curve
                .keys
                .iter()
                .zip(keep)
                .filter(|(_, keep)| *keep)
                .map(|(k, _)| k.clone())
                .collect::<Vec<_>>();
            if keys.len() == curve.keys.len() {
                continue;
            }
            a.clips.get_mut(clip).unwrap()[track_i]
                .curves
                .get_mut(&path)
                .unwrap()
                .keys = keys;
            let mut valid = true;
            for (&t, expected) in times.iter().zip(&reference) {
                let actual = world_matrices(&animation::sample_bones(a, clip, t, false)?);
                if actual.iter().zip(expected).any(|(a, b)| {
                    a.w_axis.truncate().distance(b.w_axis.truncate()) > position
                        || animation::rotation_distance(quat(*a), quat(*b)).to_degrees() > angle
                }) {
                    valid = false;
                    break;
                }
            }
            if !valid {
                a.clips.get_mut(clip).unwrap()[track_i]
                    .curves
                    .insert(path, curve.clone());
            }
        }
    }
    Ok(
        json!({"original_keys":before,"reduced_keys":count(&a.clips[clip]),"checked_poses":times.len()}),
    )
}

fn warp(a: &mut Asset, clip: &str, points: &[[f32; 2]]) -> Result<()> {
    let end = duration(a, clip)?;
    if points.len() < 2
        || points[0] != [0., 0.]
        || points.last().unwrap()[0] != end
        || points.iter().any(|p| p.iter().any(|n| !positive(*n)))
        || points
            .windows(2)
            .any(|p| p[0][0] >= p[1][0] || p[0][1] >= p[1][1])
    {
        return Err("time warp needs strictly increasing [source,destination] knots from zero through the source duration".into());
    }
    let slope = |i: usize| (points[i + 1][1] - points[i][1]) / (points[i + 1][0] - points[i][0]);
    let retime = |k: &mut Point| {
        let left = points
            .partition_point(|p| p[0] < k.time)
            .saturating_sub(1)
            .min(points.len() - 2);
        let right = points
            .partition_point(|p| p[0] <= k.time)
            .saturating_sub(1)
            .min(points.len() - 2);
        for d in &mut k.incoming {
            *d /= slope(left)
        }
        for d in &mut k.outgoing {
            *d /= slope(right)
        }
        k.time = points[right][1] + (k.time - points[right][0]) * slope(right);
    };
    for t in a.clips.get_mut(clip).unwrap() {
        for (&path, c) in &mut t.curves {
            let original = c.clone();
            for knot in &points[1..points.len() - 1] {
                let time = knot[0];
                if time > original.keys[0].time
                    && time < original.keys.last().unwrap().time
                    && !c.keys.iter().any(|k| k.time == time)
                {
                    let (v, d) = original.sample(path, time)?;
                    let mut k = Point::new(time, path.components(v));
                    if c.interpolation == animation::Interpolation::Cubic {
                        k.incoming = path.components(d);
                        k.outgoing = k.incoming.clone();
                    }
                    c.put(k);
                }
            }
            if c.interpolation == animation::Interpolation::Cubic
                && path == Property::Rotation
                && c.keys.len() != original.keys.len()
            {
                let mut refined = vec![c.keys[0].clone()];
                for pair in c.keys.windows(2) {
                    original.refine_rotation_cut(&pair[0], &pair[1], 0, &mut refined)?;
                }
                c.keys = refined;
            }
            c.keys.iter_mut().for_each(&retime);
        }
    }
    if let Some(tracks) = a.morph_tracks.get_mut(clip) {
        for track in tracks.values_mut() {
            let mut keys = track.keys.clone();
            for &[time, _] in &points[1..points.len()-1] {
                if time > track.keys[0].time && time < track.keys.last().unwrap().time {
                    if let Err(index) = keys.binary_search_by(|key| key.time.total_cmp(&time)) {
                        keys.insert(index, track.point_at(time));
                    }
                }
            }
            keys.iter_mut().for_each(&retime);
            track.keys = keys;
        }
    }
    if let Some(extra) = a.clip_extras.get_mut(clip).and_then(Value::as_object_mut) {
        if let Some(travel) = extra.get("travelDistanceMeters").and_then(Value::as_f64) {
            extra.insert(
                "groundSpeedMetersPerSecond".into(),
                json!(travel / points.last().unwrap()[1] as f64),
            );
        }
    }
    Ok(())
}

mod morphs;

#[cfg(test)]
mod tests;
