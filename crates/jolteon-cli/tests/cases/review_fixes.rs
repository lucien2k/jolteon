use super::{animated_source, call, fixture, ok, source, write};
use serde_json::json;
use std::fs;

#[test]
fn emissive_texture_without_its_uv_channel_is_left_out_of_the_fallback_material() {
    let tmp = fixture();
    let d = tmp.path();
    let mut a = source(d, "asset.jasset");
    a["materials"][1]["textures"]["emissive"] = json!({"path":"marker.png","channel":4});
    write(d, "emissive.jasset", a);
    let r = ok(d, &["export", "emissive.jasset", "out.glb"]);
    assert_eq!(r["warnings"][0]["code"], "missing_uv_channel");
    let file = gltf::Gltf::open(d.join("out.glb")).unwrap();
    for prim in file.meshes().flat_map(|m| m.primitives()) {
        let sets = prim
            .attributes()
            .filter(|(s, _)| matches!(s, gltf::Semantic::TexCoords(_)))
            .count() as u32;
        let material = prim.material();
        for coord in [
            material.emissive_texture().map(|t| t.tex_coord()),
            material.occlusion_texture().map(|t| t.tex_coord()),
            material.pbr_metallic_roughness().base_color_texture().map(|t| t.tex_coord()),
        ]
        .into_iter()
        .flatten()
        {
            assert!(coord < sets, "texCoord {coord} with {sets} UV sets");
        }
    }
}

#[test]
fn replacing_a_face_prunes_seams_on_edges_it_no_longer_has() {
    let tmp = fixture();
    let d = tmp.path();
    let uv = json!([[0, 0], [1, 0], [1, 1]]);
    write(
        d,
        "face.json",
        json!([
            {"op":"seam","edge":[4,5],"marked":true},
            {"op":"face","id":"branch","face":{"vertices":[3,2,4],"material":1,"uv":[uv, uv]}}
        ]),
    );
    ok(d, &["edit", "asset.jasset", "Canopy", "face.json", "triangle.jasset"]);
    let m = &source(d, "triangle.jasset")["meshes"][0];
    assert_eq!(m["faces"]["branch"]["vertices"], json!([3, 2, 4]));
    assert_eq!(m["seams"], json!([]));
}

#[test]
fn compare_assets_works_with_renamed_rigs_and_joint_maps() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let mut renamed = source(d, "sway.jasset");
    renamed["bones"][0]["name"] = json!("Stem_target");
    write(d, "renamed.jasset", renamed);
    write(d, "plain.json", json!({"fps":4,"size":32,"view":"side"}));
    write(
        d,
        "mapped.json",
        json!({"fps":4,"size":32,"view":"side","joint_map":{"stem":"Stem_target"}}),
    );
    let args = |options: &'static str, out: &'static str| {
        [
            "compare-assets",
            "sway.jasset",
            "Canopy",
            "sway",
            "renamed.jasset",
            "Canopy",
            "sway",
            options,
            out,
        ]
    };
    let plain = ok(d, &args("plain.json", "plain.png"));
    assert_eq!(plain["warnings"][0]["code"], "no_shared_joints");
    assert_eq!(plain["asset"]["peak_position_difference"], json!({}));
    assert!(d.join("plain.png").is_file());
    let mapped = ok(d, &args("mapped.json", "mapped.png"));
    assert_eq!(
        mapped["asset"]["peak_position_difference"]["stem"]["distance_m"],
        0.0
    );
    assert_eq!(mapped["asset"]["after"]["joint_order"], json!(["Stem_target"]));
    write(
        d,
        "bad.json",
        json!({"fps":4,"size":32,"view":"side","joint_map":{"stem":"missing"}}),
    );
    assert!(!call(d, &args("bad.json", "bad.png")).status.success());
}

/// A skinned glTF with repeated joint and clip names, an unweighted vertex and a
/// percent-encoded image URI.
fn awkward_rig(d: &std::path::Path) {
    let mut bin = Vec::new();
    let f32s = |bin: &mut Vec<u8>, values: &[f32]| {
        for v in values {
            bin.extend(v.to_le_bytes());
        }
    };
    f32s(&mut bin, &[0., 0., 0., 1., 0., 0., 0., 1., 0.]); // 0..36 positions
    for j in [0u16, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0] {
        bin.extend(j.to_le_bytes()); // 36..60 joints
    }
    f32s(&mut bin, &[1., 0., 0., 0., 0.5, 0.5, 0., 0., 0., 0., 0., 0.]); // 60..108 weights
    f32s(&mut bin, &[0., 1.]); // 108..116 key times
    f32s(&mut bin, &[0., 0., 0., 1., 0., 0., 0.70710677, 0.70710677]); // 116..148 rotations
    fs::write(d.join("rig.bin"), &bin).unwrap();
    fs::write(
        d.join("bark diffuse.png"),
        jolteon_cpu::encode::encode_png_rgba(1, 1, &[90, 60, 30, 255]),
    )
    .unwrap();
    let channel = json!({"channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}}],
        "samplers":[{"input":3,"output":4}],"name":"take"});
    let gltf = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
        "nodes":[{"mesh":0,"skin":0},{"name":"Bone","children":[2]},{"name":"Bone","translation":[0,1,0]}],
        "skins":[{"joints":[1,2]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"material":0}]}],
        "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
        "textures":[{"source":0}],"images":[{"uri":"bark%20diffuse.png"}],
        "animations":[channel, channel],
        "buffers":[{"byteLength":bin.len(),"uri":"rig.bin"}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":36},
            {"buffer":0,"byteOffset":36,"byteLength":24},
            {"buffer":0,"byteOffset":60,"byteLength":48},
            {"buffer":0,"byteOffset":108,"byteLength":8},
            {"buffer":0,"byteOffset":116,"byteLength":32}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
            {"bufferView":1,"componentType":5123,"count":3,"type":"VEC4"},
            {"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"},
            {"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
            {"bufferView":4,"componentType":5126,"count":2,"type":"VEC4"}
        ]
    });
    write(d, "rig.gltf", gltf);
}

#[test]
fn import_accepts_repeated_names_unweighted_vertices_and_encoded_uris() {
    let tmp = fixture();
    let d = tmp.path();
    awkward_rig(d);
    let r = ok(d, &["import", "rig.gltf", "rig.jasset"]);
    let warnings = r["warnings"].as_array().unwrap();
    let has = |code: &str, kind: Option<&str>| {
        warnings
            .iter()
            .any(|w| w["code"] == code && kind.is_none_or(|k| w["kind"] == k))
    };
    assert!(has("renamed_duplicate", Some("joint")), "{warnings:?}");
    assert!(has("renamed_duplicate", Some("clip")), "{warnings:?}");
    assert!(has("unweighted_vertices_bound", None), "{warnings:?}");
    assert!(!has("unreadable_image", None), "{warnings:?}");
    let a = source(d, "rig.jasset");
    assert_eq!(a["bones"][0]["name"], "Bone");
    assert_eq!(a["bones"][1]["name"], "Bone_2");
    assert_eq!(a["clips"].as_object().unwrap().len(), 2);
    assert_eq!(a["meshes"][0]["weights"][2], json!({"0":1.0}));
    assert_eq!(a["images"].as_object().unwrap().len(), 1);
}

#[test]
fn mcp_explains_refused_paths_and_existing_outputs() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let tmp = fixture();
    let d = tmp.path();
    let mut server = Command::new(env!("CARGO_BIN_EXE_jolteon-mcp"))
        .current_dir(d)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    for (i, (name, args)) in [
        ("eval", json!({"load_path":"/elsewhere/in.glb","code":"","strict":false})),
        ("export", json!({"path":"saved.png"})),
        ("export", json!({"path":"saved.png"})),
    ]
    .iter()
    .enumerate()
    {
        writeln!(input, "{}", json!({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
    }
    drop(input);
    let out = String::from_utf8(server.wait_with_output().unwrap().stdout).unwrap();
    let texts: Vec<String> = out
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["result"]["content"][0]["text"].as_str().unwrap().to_string())
        .collect();
    assert!(texts[0].contains("JOLTEON_INPUT_ROOT"), "{}", texts[0]);
    assert!(texts[1].starts_with("wrote "), "{}", texts[1]);
    assert!(texts[2].contains("already exists"), "{}", texts[2]);
}
