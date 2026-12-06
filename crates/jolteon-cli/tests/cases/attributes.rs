use super::*;

fn source() -> Value {
    json!({"version":2,"name":"Panel","materials":[{"name":"White"}],
        "meshes":[{"name":"Panel","positions":[[0,0,0],[1,0,0],[0,1,0]],
                    "faces":{"face":{"material":0,"vertices":[0,1,2],"uv":[[[0,0],[1,0],[0,1]]],
                    "normals":[[0,0,1],[0,0,1],[0,0,1]]}}}]})
}

#[test]
fn morph_color_socket_roundtrip_and_edge_interpolation() {
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    write(d, "base.jasset", source());
    write(
        d,
        "ops.json",
        json!([
            {"op":"set_morph","name":"Lift","positions":{"1":[0,0,1]},"default":0.5},
            {"op":"add_color_channel","value":[0,0,0,1]},
            {"op":"color_from","channel":0,"source":{"height":{"axis":[1,0,0]}},"component":0},
            {"op":"socket","name":"Mount","translation":[0.5,1,0]},
            {"op":"split_edge","edge":[0,1],"factor":0.5}
        ]),
    );
    ok(
        d,
        &["edit", "base.jasset", "Panel", "ops.json", "edited.jasset"],
    );
    let a: Value = serde_json::from_slice(&fs::read(d.join("edited.jasset")).unwrap()).unwrap();
    assert_eq!(a["version"], 3);
    assert_eq!(
        a["meshes"][0]["morphs"]["Lift"]["positions"]["3"],
        json!([0., 0., 0.5])
    );
    assert_eq!(
        a["meshes"][0]["faces"]["face"]["colors"][0][1],
        json!([0.5, 0., 0., 1.])
    );
    ok(d, &["export", "edited.jasset", "round.glb"]);
    ok(d, &["import", "round.glb", "round.jasset"]);
    let b: Value = serde_json::from_slice(&fs::read(d.join("round.jasset")).unwrap()).unwrap();
    assert_eq!(b["sockets"], a["sockets"]);
    assert_eq!(b["meshes"][0]["morph_defaults"]["Lift"], 0.5);
    assert!(b["meshes"][0]["faces"]
        .as_object()
        .unwrap()
        .values()
        .all(|f| f["colors"].as_array().unwrap().len() == 1));
    ok(
        d,
        &[
            "checker",
            "edited.jasset",
            "Panel",
            "color",
            "0",
            "mask.png",
        ],
    );
    write(
        d,
        "mix.json",
        json!([{"op":"rename_morph","name":"Lift","to":"Extend"},{"op":"apply_morph","morphs":{"Extend":1}},{"op":"delete_morph","name":"Extend"},{"op":"remove_color_channel","channel":0},{"op":"delete_socket","name":"Mount"}]),
    );
    ok(
        d,
        &["edit", "edited.jasset", "Panel", "mix.json", "baked.jasset"],
    );
    let b: Value = serde_json::from_slice(&fs::read(d.join("baked.jasset")).unwrap()).unwrap();
    assert_eq!(b["meshes"][0]["positions"][1], json!([1., 0., 1.]));
    assert!(b["meshes"][0].get("morphs").is_none());
    assert!(b.get("sockets").is_none());
}

#[test]
fn import_repairs_only_zero_length_corner_normals() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path();
    let points = [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let normals = [[1_f32, 0., 0.], [0., 0., 0.], [0., 1., 0.]];
    let bytes: Vec<_> = points
        .into_iter()
        .chain(normals)
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect();
    fs::write(dir.join("triangle.bin"), bytes).unwrap();
    write(
        dir,
        "triangle.gltf",
        json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],
            "buffers":[{"uri":"triangle.bin","byteLength":72}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                         {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}]
        }),
    );
    let report = ok(dir, &["import", "triangle.gltf", "result.jasset"]);
    assert!(report["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["code"] == "invalid_corner_normals_replaced" && w["count"] == 1));
    let asset: Value =
        serde_json::from_slice(&fs::read(dir.join("result.jasset")).unwrap()).unwrap();
    assert_eq!(
        asset["meshes"][0]["faces"]["p0_f0"]["normals"],
        json!([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    );
}
