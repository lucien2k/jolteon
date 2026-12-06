use super::{animated_source, call, fixture, ok, source, write};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn glb(path: &Path) -> (Value, Vec<u8>) {
    let bytes = fs::read(path).unwrap();
    let file = gltf::binary::Glb::from_slice(&bytes).unwrap();
    (
        serde_json::from_slice(&file.json).unwrap(),
        file.bin.unwrap().into_owned(),
    )
}

#[test]
fn rig_export_preserves_original_draw_vertices_and_writes_the_revised_rig() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    ok(d, &["export", "sway.jasset", "reference.glb"]);
    ok(d, &["import", "reference.glb", "reference.jasset"]);
    let (original, bin) = glb(&d.join("reference.glb"));

    write(
        d,
        "revise.json",
        json!([
            {"op":"bone","bone":{"name":"tip","parent":0,"translation":[0,0.2,0]}},
            {"op":"weight","vertex":0,"influences":{"1":1}},
            {"op":"set_curve","clip":"sway","bone":"tip","path":"translation","curve":{
                "interpolation":"LINEAR","keys":[{"time":0,"value":[0,0.2,0]},
                {"time":1,"value":[0,0.45,0]}]}}
        ]),
    );
    ok(
        d,
        &[
            "edit",
            "reference.jasset",
            "Canopy",
            "revise.json",
            "revised.jasset",
        ],
    );
    ok(
        d,
        &["export-rig", "revised.jasset", "reference.glb", "revised.glb"],
    );
    let (updated, new_bin) = glb(&d.join("revised.glb"));
    assert!(new_bin.starts_with(&bin));
    let palette = updated["skins"][0]["joints"].as_array().unwrap();
    assert!(palette.starts_with(original["skins"][0]["joints"].as_array().unwrap()));
    assert_eq!(
        palette.len(),
        original["skins"][0]["joints"].as_array().unwrap().len() + 1
    );
    assert_eq!(original["materials"], updated["materials"]);
    let revised_prims = updated["meshes"][0]["primitives"].as_array().unwrap();
    for (p, q) in original["meshes"][0]["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .zip(revised_prims)
    {
        assert_eq!(p["indices"], q["indices"]);
        assert_eq!(p["material"], q["material"]);
        for (k, a) in p["attributes"].as_object().unwrap() {
            if k != "JOINTS_0" && k != "WEIGHTS_0" {
                assert_eq!(a, &q["attributes"][k]);
            }
        }
    }
    ok(d, &["import", "revised.glb", "reopened.jasset"]);
    let a = source(d, "reopened.jasset");
    let tip = a["bones"]
        .as_array()
        .unwrap()
        .iter()
        .position(|b| b["name"] == "tip")
        .unwrap();
    assert_eq!(a["meshes"][0]["weights"][0][tip.to_string()], 1.0);
    assert!(a["clips"]["sway"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["bone"] == tip));

    let mut wrong = source(d, "revised.jasset");
    wrong["meshes"][0]["positions"][0][0] = json!(21.);
    write(d, "wrong.jasset", wrong);
    let err = call(
        d,
        &["export-rig", "wrong.jasset", "reference.glb", "wrong.glb"],
    );
    assert!(!err.status.success());
    assert!(String::from_utf8_lossy(&err.stderr).contains("unchanged surface"));
    assert!(!d.join("wrong.glb").exists());
}
