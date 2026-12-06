use super::{animation, Blend, MorphWeightTrack, Point};
use crate::model::{Asset, Result};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn close_loop(asset: &mut Asset, clip: &str, end: f32, window: f32, times: &[f32]) {
    let Some(tracks) = asset.morph_tracks.get_mut(clip) else {
        return;
    };
    for track in tracks.values_mut() {
        let start_weights = track.point_at(0.).value;
        let end_weights = track.point_at(end).value;
        let keys = times
            .iter()
            .map(|&time| {
                let mut point = track.point_at(time);
                let blend = ((time - (end - window)) / window).clamp(0., 1.);
                for (i, weight) in point.value.iter_mut().enumerate() {
                    *weight += blend * (start_weights[i] - end_weights[i]);
                }
                Point::new(time, point.value)
            })
            .collect();
        track.keys = keys;
        track.interpolation = animation::Interpolation::Linear;
    }
}

pub(super) fn blend(
    asset: &Asset,
    clip: &str,
    other: &str,
    mode: &Blend,
    weight: f32,
    start: f32,
    end: f32,
    times: &[f32],
) -> Result<BTreeMap<String, MorphWeightTrack>> {
    let mut meshes = BTreeMap::<&str, BTreeSet<&String>>::new();
    for source in [clip, other] {
        for (name, track) in asset.morph_tracks.get(source).into_iter().flatten() {
            meshes.entry(name).or_default().extend(&track.targets);
        }
    }
    let mut result = BTreeMap::new();
    for (mesh_name, names) in meshes {
        let mesh = crate::mesh(asset, mesh_name)?;
        let targets: Vec<_> = names.into_iter().cloned().collect();
        if times.len().saturating_mul(targets.len()) > 8_000_000 {
            return Err("morph blend exceeds eight million channel samples".into());
        }
        let mut keys = Vec::with_capacity(times.len());
        for &time in times {
            let base = animation::sample_weights(asset, mesh_name, clip, time, false)?;
            let layer = animation::sample_weights(asset, mesh_name, other, time, false)?;
            let factor = if end == start {
                f32::from(time >= end)
            } else {
                ((time - start) / (end - start)).clamp(0., 1.)
            };
            let values = targets
                .iter()
                .map(|target| {
                    let initial = base[target];
                    match mode {
                        Blend::Crossfade => initial + factor * weight * (layer[target] - initial),
                        Blend::Additive if (start..=end).contains(&time) => {
                            initial
                                + weight
                                    * (layer[target]
                                        - mesh
                                            .morph_defaults
                                            .get(target)
                                            .copied()
                                            .unwrap_or_default())
                        }
                        Blend::Additive => initial,
                    }
                })
                .collect();
            keys.push(Point::new(time, values));
        }
        result.insert(
            mesh_name.into(),
            MorphWeightTrack {
                targets,
                keys,
                interpolation: animation::Interpolation::Linear,
            },
        );
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit;
    use serde_json::{json, Value};

    fn perform(a: &mut Asset, job: Value) -> Result<()> {
        edit::apply(a, "Face", serde_json::from_value(job).unwrap()).map(|_| ())
    }

    #[test]
    fn edit_and_retime_a_facial_performance() {
        let mut a: Asset = serde_json::from_value(json!({
            "name":"Person","version":3,"materials":[{"name":"Skin"}],
            "meshes":[{"name":"Face","positions":[[0,0,0],[0,1,0],[1,0,0]],
                "faces":{"f":{"vertices":[0,1,2],"material":0,"uv":[]}},
                "morphs":{"Blink":{"positions":{"1":[0,-0.1,0]}}}}]
        }))
        .unwrap();
        perform(
            &mut a,
            json!([{"op":"set_morph_curve","clip":"Take","curve":{
            "targets":["Blink"],"interpolation":"CUBICSPLINE","keys":[
                {"time":0,"value":[0],"incoming":[0],"outgoing":[2]},
                {"time":1,"value":[0],"incoming":[-2],"outgoing":[0]}]}}]),
        )
        .unwrap();
        let weight = |a: &Asset, clip, time| {
            animation::sample_weights(a, "Face", clip, time, false).unwrap()["Blink"]
        };
        let original = a.clone();
        perform(
            &mut a,
            json!([{"op":"duplicate_clip","source":"Take","clip":"Copy"},
            {"op":"time_warp","clip":"Copy","points":[[0,0],[0.5,1],[1,3]]}]),
        )
        .unwrap();
        for (t, u) in [(0.25, 0.5), (0.5, 1.), (0.75, 2.)] {
            assert!((weight(&a, "Copy", u) - weight(&original, "Take", t)).abs() < 1e-6);
        }
        perform(&mut a,json!([{"op":"blend_clips","clip":"Copy","other":"Take","name":"Mixed","mode":"crossfade","weight":1,"fps":4}])).unwrap();
        assert!(weight(&a, "Mixed", 1.) < weight(&a, "Copy", 1.));
        perform(
            &mut a,
            json!([{"op":"trim_clip","clip":"Mixed","start":0.5,"end":1.5}]),
        )
        .unwrap();
        perform(
            &mut a,
            json!([{"op":"loop_fix","clip":"Mixed","window":0.25,"fps":4}]),
        )
        .unwrap();
        assert!((weight(&a, "Mixed", 0.) - weight(&a, "Mixed", 1.)).abs() < 1e-6);
        perform(
            &mut a,
            json!([{"op":"rename_morph","name":"Blink","to":"BlinkClosed"}]),
        )
        .unwrap();
        assert!(a
            .morph_tracks
            .values()
            .all(|t| t["Face"].targets == ["BlinkClosed"]));
        assert!(perform(&mut a, json!([{"op":"delete_morph","name":"BlinkClosed"}])).is_err());
        perform(
            &mut a,
            json!([{"op":"delete_morph_curve","clip":"Take"},{"op":"delete_clip","clip":"Copy"}]),
        )
        .unwrap();
        assert_eq!(a.clips.keys().collect::<Vec<_>>(), ["Mixed"]);
        a.validate().unwrap();
    }
}
