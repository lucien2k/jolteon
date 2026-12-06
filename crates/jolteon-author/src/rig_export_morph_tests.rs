use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::path::Path;

fn fixture(skinned: bool) -> Vec<u8> {
    let mut buf = glb::Buffer::default();
    let pos = buf.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3", 3, true);
    let delta = buf.floats(&[0., 0.1, 0., 0., 0., 0., 0., 0., 0.], "VEC3", 3, true);
    let times = buf.floats(&[0., 1.], "SCALAR", 1, true);
    let mut attributes = json!({"POSITION":pos});
    let mut nodes = json!([{"name":"Root"},{"name":"Face","mesh":0}]);
    if skinned {
        nodes[1]["skin"] = json!(0);
        attributes["JOINTS_0"] = json!(buf.joints(&[0; 12]));
        attributes["WEIGHTS_0"] = json!(buf.floats(
            &[1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.],
            "VEC4",
            4,
            false
        ));
    } else {
        nodes
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"Twin","mesh":0}));
    }
    let mut animations = Vec::new();
    for mode in ["LINEAR", "STEP", "CUBICSPLINE"] {
        let values = if mode == "CUBICSPLINE" {
            vec![
                0.1, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9, 1., -1.1, 1.2,
            ]
        } else {
            vec![0.3, 0.4, 0.9, 1.]
        };
        let weights = buf.floats(&values, "SCALAR", 1, false);
        let mut samplers = vec![json!({"input":times,"output":weights,"interpolation":mode})];
        let mut channels = vec![json!({"sampler":0,"target":{"node":1,"path":"weights"}})];
        if skinned {
            let translation = buf.floats(&[0., 0., 0., 0., 1., 0.], "VEC3", 3, false);
            samplers.push(json!({"input":times,"output":translation,"interpolation":"LINEAR"}));
            channels.push(json!({"sampler":1,"target":{"node":0,"path":"translation"}}));
        } else {
            channels.push(json!({"sampler":0,"target":{"node":2,"path":"weights"}}));
        }
        animations.push(json!({"name":mode,"samplers":samplers,"channels":channels,"extras":{"jolteonLoop":true}}));
    }
    let roots: Vec<_> = (0..nodes.as_array().unwrap().len()).collect();
    let mut d = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":roots}],"nodes":nodes,"meshes":[{"name":"Head","extras":{"targetNames":["Smile","Blink"]},"weights":[0.15,0.25],"primitives":[{"attributes":attributes,"targets":[{"POSITION":delta},{"POSITION":delta}]}]}],"animations":animations,"buffers":[{"byteLength":buf.bytes.len()}],"bufferViews":buf.views,"accessors":buf.accessors});
    if skinned {
        d["skins"] = json!([{"joints":[0]}]);
    }
    glb::encode(&d, buf.bytes).unwrap()
}

fn check(skinned: bool) {
    let source = fixture(skinned);
    let dir = ResourceDir::ambient(Path::new("face.glb"));
    let read = |data: &[u8]| {
        let mut diagnostics = Vec::new();
        let a = import::import(data, &dir, "Face", &mut diagnostics).unwrap();
        assert!(!diagnostics.iter().any(|w| w["code"]
            .as_str()
            .is_some_and(|s| s.contains("animation") || s == "dropped_clip")));
        a
    };
    let mut original = read(&source);
    assert_eq!(original.morph_tracks.len(), 3);
    assert_eq!(original.clips["CUBICSPLINE"].is_empty(), !skinned);
    for clip in ["LINEAR", "STEP", "CUBICSPLINE"] {
        let t = original
            .morph_tracks
            .get_mut(clip)
            .unwrap()
            .get_mut("Face")
            .unwrap();
        assert_eq!(t.targets, ["Smile", "Blink"]);
        assert_eq!(t.keys[0].value, [0.3, 0.4]);
        if clip == "CUBICSPLINE" {
            assert_eq!(t.keys[0].incoming, [0.1, -0.2]);
            assert_eq!(t.keys[1].outgoing, [-1.1, 1.2]);
        }
        t.keys[1].value[0] = 0.72;
    }
    let raw = gltf::binary::Glb::from_slice(&source).unwrap();
    let mut text: Value = serde_json::from_slice(&raw.json).unwrap();
    text["buffers"][0]["uri"] = json!(format!(
        "data:application/octet-stream;base64,{}",
        STANDARD.encode(raw.bin.unwrap())
    ));
    assert_eq!(
        read(&serde_json::to_vec(&text).unwrap()).morph_tracks.len(),
        3
    );
    for (rig, bytes) in [
        (false, glb::export(&original, &dir, &mut vec![]).unwrap()),
        (true, export(&original, &source, &dir, "Face").unwrap()),
    ] {
        let roundtrip = read(&bytes);
        for (clip, tracks) in &original.morph_tracks {
            assert!(roundtrip.looping.contains(clip));
            assert_eq!(tracks.len(), roundtrip.morph_tracks[clip].len());
            for (name, t) in tracks {
                let again = &roundtrip.morph_tracks[clip][name];
                let expected_order = if rig {
                    ["Smile", "Blink"]
                } else {
                    ["Blink", "Smile"]
                };
                assert_eq!(again.targets, expected_order);
                assert_eq!(again.interpolation, t.interpolation);
                assert_eq!(again.keys.len(), t.keys.len());
                for (k, q) in t.keys.iter().zip(&again.keys) {
                    assert_eq!(k.time, q.time);
                    for (i, target) in t.targets.iter().enumerate() {
                        let j = again.targets.iter().position(|n| n == target).unwrap();
                        assert_eq!(k.value[i], q.value[j]);
                        if !k.incoming.is_empty() {
                            assert_eq!(k.incoming[i], q.incoming[j]);
                            assert_eq!(k.outgoing[i], q.outgoing[j]);
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn morph_animation_unskinned_instances_and_all_interpolation_modes() {
    check(false);
}
#[test]
fn morph_animation_mixed_with_joint_channels_and_original_draw_data() {
    check(true);
}

#[test]
fn morph_animation_fills_unanimated_targets_with_defaults_and_zero_tangents() {
    let source = fixture(false);
    let dir = ResourceDir::ambient(Path::new("face.glb"));
    let mut a = import::import(&source, &dir, "Face", &mut vec![]).unwrap();
    let track = a
        .morph_tracks
        .get_mut("CUBICSPLINE")
        .unwrap()
        .get_mut("Face")
        .unwrap();
    track.targets.truncate(1);
    for k in &mut track.keys {
        k.value.truncate(1);
        k.incoming.truncate(1);
        k.outgoing.truncate(1);
    }
    for bytes in [
        glb::export(&a, &dir, &mut vec![]).unwrap(),
        export(&a, &source, &dir, "Face").unwrap(),
    ] {
        let b = import::import(&bytes, &dir, "Face", &mut vec![]).unwrap();
        let t = &b.morph_tracks["CUBICSPLINE"]["Face"];
        let j = t.targets.iter().position(|n| n == "Blink").unwrap();
        for key in &t.keys {
            assert_eq!(
                (key.incoming[j], key.value[j], key.outgoing[j]),
                (0., 0.25, 0.)
            );
        }
    }
}

#[test]
fn morph_animation_rejects_partial_source_weight_block() {
    let source = fixture(false);
    let raw = gltf::binary::Glb::from_slice(&source).unwrap();
    let mut d: Value = serde_json::from_slice(&raw.json).unwrap();
    let out = d["animations"][0]["samplers"][0]["output"]
        .as_u64()
        .unwrap() as usize;
    d["accessors"][out]["count"] = json!(3);
    let malformed = glb::encode(&d, raw.bin.unwrap().into()).unwrap();
    let dir = ResourceDir::ambient(Path::new("face.glb"));
    assert!(import::import(&malformed, &dir, "Face", &mut vec![])
        .err()
        .unwrap()
        .contains("morph weight key/value count mismatch"));
}
