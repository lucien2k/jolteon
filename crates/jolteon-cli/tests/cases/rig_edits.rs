use super::{call, fixture, ok, source, write};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn matrix(x: f64, y: f64, z: f64) -> Value {
    json!([1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., x, y, z, 1.])
}

fn xyz(m: &Value) -> [f64; 3] {
    [12, 13, 14].map(|i| m[i].as_f64().unwrap())
}

fn near(a: [f64; 3], b: [f64; 3]) {
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5),
        "{a:?} != {b:?}"
    );
}

fn write_skinned(dir: &Path) {
    let mut asset = source(dir, "asset.jasset");
    asset["bones"] = json!([
        {"name":"body","translation":[0,0,0]},
        {"name":"wing","parent":0,"translation":[1,0,0]},
        {"name":"tip","parent":1,"translation":[1,0,0]},
        {"name":"other","parent":0,"translation":[0,1,0]}
    ]);
    let mut meshes = vec![];
    for (slot, offset) in [5., -4., 0.].into_iter().enumerate() {
        let mut mesh = asset["meshes"][0].clone();
        mesh["name"] = json!(format!("mesh{slot}"));
        mesh["weights"] = json!(vec![
            json!({"1":0.5,"2":0.5});
            mesh["positions"].as_array().unwrap().len()
        ]);
        if slot < 2 {
            mesh["inverse_binds"] = json!([
                matrix(0., 0., offset),
                matrix(-1., 0., offset),
                matrix(-2., 0., offset),
                matrix(0., -1., offset)
            ]);
        }
        meshes.push(mesh);
    }
    asset["meshes"] = json!(meshes);
    write(dir, "skin.jasset", asset);
}

#[test]
fn imported_child_and_moved_rest_preserve_each_mesh_bind_space() {
    let d = fixture();
    let d = d.path();
    write_skinned(d);
    let before = source(d, "skin.jasset");
    let angle = std::f64::consts::FRAC_1_SQRT_2;
    write(
        d,
        "edit.json",
        json!([
            {"op":"bone","bone":{"name":"feather","parent":2,"translation":[0,0,1]}},
            {"op":"set_rest","joint":"wing","translation":[3,0,0],"rotation":[0,0,angle,angle]},
            {"op":"weight","vertex":1,"influences":{"2":3,"4":1}}
        ]),
    );
    ok(
        d,
        &["edit", "skin.jasset", "mesh0", "edit.json", "revised.jasset"],
    );
    let after = source(d, "revised.jasset");
    assert_eq!(after["bones"].as_array().unwrap().len(), 5);
    for (slot, z) in [5., -4.].into_iter().enumerate() {
        let old = &before["meshes"][slot];
        let new = &after["meshes"][slot];
        assert_eq!(new["inverse_binds"][0], old["inverse_binds"][0]);
        assert_eq!(new["inverse_binds"][3], old["inverse_binds"][3]);
        // Inverse of the rotated branch times the mesh's original bind offset.
        near(xyz(&new["inverse_binds"][1]), [0., 3., z]);
        near(xyz(&new["inverse_binds"][2]), [-1., 3., z]);
        near(xyz(&new["inverse_binds"][4]), [-1., 3., z - 1.]);
        assert_eq!(new["weights"][0], old["weights"][0]);
    }
    assert_eq!(after["meshes"][0]["weights"][1], json!({"2":0.75,"4":0.25}));
    assert_eq!(
        after["meshes"][1]["weights"],
        before["meshes"][1]["weights"]
    );
    assert!(after["meshes"][2].get("inverse_binds").is_none());
    assert_eq!(
        after["meshes"][2]["weights"],
        before["meshes"][2]["weights"]
    );
}

#[test]
fn inverse_bind_override_changes_only_the_selected_mesh_and_joint() {
    let d = fixture();
    let d = d.path();
    write_skinned(d);
    let before = source(d, "skin.jasset");
    let override_bind = matrix(0., 5., -2.);
    write(
        d,
        "edit.json",
        json!([{"op":"set_inverse_bind","bone":"wing","matrix":override_bind}]),
    );
    for slot in [0, 2] {
        ok(
            d,
            &[
                "--overwrite",
                "edit",
                "skin.jasset",
                &format!("mesh{slot}"),
                "edit.json",
                "revised.jasset",
            ],
        );
        let after = source(d, "revised.jasset");
        let changed = &after["meshes"][slot];
        assert_eq!(changed["inverse_binds"][1], override_bind);
        if slot == 0 {
            assert_eq!(
                changed["inverse_binds"][2],
                before["meshes"][0]["inverse_binds"][2]
            );
            assert!(after["meshes"][2].get("inverse_binds").is_none());
        } else {
            assert_eq!(changed["inverse_binds"].as_array().unwrap().len(), 4);
            near(xyz(&changed["inverse_binds"][2]), [-2., 0., 0.]);
            assert_eq!(
                after["meshes"][0]["inverse_binds"],
                before["meshes"][0]["inverse_binds"]
            );
        }
    }
}

#[test]
fn invalid_rig_jobs_leave_published_output_intact() {
    let d = fixture();
    let d = d.path();
    write_skinned(d);
    fs::write(d.join("existing.jasset"), b"keep").unwrap();
    let valid = json!({"op":"weight","vertex":0,"influences":{"1":1}});
    for bad in [
        json!({"op":"bone","bone":{"name":"tip2","parent":4,"translation":[0,0,0]}}),
        json!({"op":"set_inverse_bind","bone":17,"matrix":matrix(0.,0.,0.)}),
        json!({"op":"set_inverse_bind","bone":1,"matrix":[0,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}),
        json!({"op":"set_inverse_bind","bone":1,"matrix":[1,0,0,0, 0,1,0,0, 0,0,1,0.1, 0,0,0,1]}),
        json!({"op":"set_rest","joint":"missing","translation":[1,2,3]}),
        json!({"op":"set_rest","joint":1,"scale":[1,0,1]}),
        json!({"op":"weight","vertex":0,"influences":{"77":1}}),
        json!({"op":"weight","vertex":0,"influences":{"1":-1}}),
        json!({"op":"set_curve","clip":"probe","bone":1,"path":"rotation","curve":{"interpolation":"LINEAR","keys":[{"time":0,"value":[0,0,0,0]}]}}),
    ] {
        write(d, "edit.json", json!([valid, bad, valid]));
        assert!(!call(
            d,
            &[
                "--overwrite",
                "edit",
                "skin.jasset",
                "mesh0",
                "edit.json",
                "existing.jasset"
            ]
        )
        .status
        .success());
        assert_eq!(fs::read(d.join("existing.jasset")).unwrap(), b"keep");
    }
}
