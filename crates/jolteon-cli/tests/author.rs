use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

fn call(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_jolteon"))
        .current_dir(dir)
        .env_clear()
        .env("PATH", "")
        .arg("asset")
        .args(args)
        .output()
        .unwrap()
}
fn ok(d: &Path, args: &[&str]) -> Value {
    let r = call(d, args);
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    serde_json::from_slice(&r.stdout).unwrap()
}
fn fixture() -> TempDir {
    let d = TempDir::new().unwrap();
    for (name, bytes) in [
        (
            "asset.jasset",
            include_bytes!("../../../examples/authoring/canopy.jasset").as_slice(),
        ),
        (
            "a.json",
            include_bytes!("../../../examples/authoring/rev1.json").as_slice(),
        ),
        (
            "b.json",
            include_bytes!("../../../examples/authoring/rev2.json").as_slice(),
        ),
    ] {
        fs::write(d.path().join(name), bytes).unwrap()
    }
    d
}
fn source(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
fn write(d: &Path, name: &str, v: Value) {
    fs::write(d.join(name), serde_json::to_vec(&v).unwrap()).unwrap()
}

#[test]
fn fresh_process_edits_preserve_topology_pivot_bindings_and_uvs() {
    let tmp = fixture();
    let d = tmp.path();
    ok(d, &["edit", "asset.jasset", "Canopy", "a.json", "one.jasset"]);
    ok(d, &["edit", "one.jasset", "Canopy", "b.json", "two.jasset"]);
    let a = source(d, "two.jasset");
    let m = &a["meshes"][0];
    assert_eq!(m["seams"], json!([[2, 3]]));
    assert_eq!(m["faces"]["branch"]["vertices"], json!([3, 2, 4, 5]));
    assert_eq!(a["pivot"], json!([0., 0.1, 0.]));
    assert_eq!(m["positions"][4], json!([0.8, 1.6, 0.1]));
    assert_eq!(
        m["faces"]["trunk"]["uv"],
        source(d, "one.jasset")["meshes"][0]["faces"]["trunk"]["uv"]
    );
    assert_ne!(
        m["faces"]["branch"]["uv"][0],
        source(d, "one.jasset")["meshes"][0]["faces"]["branch"]["uv"][0]
    );
    assert_eq!(
        ok(d, &["export", "two.jasset", "two.glb"])["warnings"],
        json!([])
    );
    let file = gltf::Gltf::open(d.join("two.glb")).unwrap();
    let mats: Vec<_> = file.materials().collect();
    assert_eq!(mats[0].name(), Some("Bark"));
    assert!(mats[1].double_sided());
    assert_eq!(mats[0].occlusion_texture().unwrap().tex_coord(), 1);
    for p in file.meshes().next().unwrap().primitives() {
        let r = p.reader(|_| file.blob.as_deref());
        let ch0: Vec<_> = r.read_tex_coords(0).unwrap().into_f32().collect();
        let ch1: Vec<_> = r.read_tex_coords(1).unwrap().into_f32().collect();
        assert_ne!(ch0, ch1);
        if p.material().index() == Some(1) {
            assert!(r
                .read_positions()
                .unwrap()
                .any(|p| (p[0] - 0.8).abs() < 1e-6 && (p[1] - 1.5).abs() < 1e-6))
        }
    }
    ok(d, &["import", "two.glb", "reopened.jasset"]);
    let report = ok(d, &["lightmap", "two.jasset", "Canopy", "1", "256", "2"]);
    assert_eq!(report["warnings"], json!([]));
    ok(d, &["layout", "two.jasset", "Canopy", "1", "32", "layout.png"]);
    for mode in ["normal", "ao"] {
        ok(
            d,
            &[
                "bake", "two.jasset", "Canopy", "two.jasset", "Canopy", "1", "32", "1", "0.1", mode, mode,
            ],
        );
        let bytes = fs::read(d.join(mode)).unwrap();
        let (w, h, pixels) = jolteon_cpu::loaders::decode_image_rgba(&bytes).unwrap();
        assert_eq!((w, h), (32, 32));
        assert!(pixels
            .chunks_exact(4)
            .any(|p| p[3] == 255 && if mode == "ao" { p[0] > 150 } else { p[2] > 240 }));
    }
}

#[test]
fn reports_missing_coordinates_textures_and_lightmap_overlaps() {
    let tmp = fixture();
    let d = tmp.path();
    let mut a = source(d, "asset.jasset");
    a["meshes"][0]["faces"]["branch"]["uv"][1] = a["meshes"][0]["faces"]["trunk"]["uv"][1].clone();
    write(d, "overlap.jasset", a.clone());
    let light = ok(d, &["lightmap", "overlap.jasset", "Canopy", "1", "128", "2"]);
    assert!(light["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["message"].as_str().unwrap().contains("overlap")));
    a["images"] = json!({});
    for f in a["meshes"][0]["faces"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        f["uv"].as_array_mut().unwrap().pop();
    }
    write(d, "missing.jasset", a);
    let r = ok(d, &["export", "missing.jasset", "missing.glb"]);
    let warnings = r["warnings"].as_array().unwrap();
    assert!(warnings.iter().any(|w| w["code"] == "missing_uv_channel"
        && w["mesh"] == "Canopy"
        && w["slot"] == "Bark"
        && w["channel"] == 1));
    assert!(warnings.iter().any(|w| w["code"] == "unreadable_texture"
        && w["slot"] == "Leaves"
        && w["texture"] == "marker.png"));
}

#[test]
fn skin_and_animation_revisions_survive_export_and_sampling() {
    let tmp = fixture();
    let d = tmp.path();
    let q = [0, 0, 0, 1];
    let bone =
        |name: &str, parent: Value| json!({"name":name,"parent":parent,"translation":[0,0,0]});
    write(
        d,
        "rig.json",
        json!([
            {"op":"bone","bone":bone("root",Value::Null)},{"op":"bone","bone":bone("foot",json!(0))},
            {"op":"bind","bone":0},{"op":"weight","vertex":4,"influences":{"0":1,"1":3}},
            {"op":"key","clip":"walk","bone":1,"key":{"time":0,"translation":[0,0,0],"rotation":q}},
            {"op":"key","clip":"walk","bone":1,"key":{"time":1,"translation":[0,1,0],"rotation":q}}
        ]),
    );
    ok(d, &["edit", "asset.jasset", "Canopy", "rig.json", "rig.jasset"]);
    write(
        d,
        "key.json",
        json!([{"op":"key","clip":"walk","bone":1,"key":{"time":1,"translation":[0,2,0],"rotation":q}}]),
    );
    ok(d, &["edit", "rig.jasset", "Canopy", "key.json", "rig2.jasset"]);
    ok(d, &["export", "rig2.jasset", "rig.glb"]);
    let f = gltf::Gltf::open(d.join("rig.glb")).unwrap();
    assert_eq!(f.skins().next().unwrap().joints().count(), 2);
    assert_eq!(f.animations().next().unwrap().name(), Some("walk"));
    ok(d, &["import", "rig.glb", "imported.jasset"]);
    ok(
        d,
        &[
            "pose",
            "imported.jasset",
            "Canopy",
            "walk",
            "0.5",
            "sample.glb",
        ],
    );
    let f = gltf::Gltf::open(d.join("sample.glb")).unwrap();
    let p = f.meshes().next().unwrap().primitives().nth(1).unwrap();
    assert!(p
        .reader(|_| f.blob.as_deref())
        .read_positions()
        .unwrap()
        .any(|p| (p[1] - 2.15).abs() < 1e-5));
}

#[test]
fn outputs_are_atomic_and_restricted() {
    let tmp = fixture();
    let d = tmp.path();
    fs::create_dir(d.join("out")).unwrap();
    let args = ["--output-root", "out", "export", "asset.jasset", "saved.glb"];
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| call(d, &args));
        let b = call(d, &args);
        (a.join().unwrap().status.success(), b.status.success())
    });
    assert_ne!(a, b);
    fs::write(d.join("out/saved.glb"), b"previous").unwrap();
    assert!(!call(d, &args).status.success());
    assert_eq!(fs::read(d.join("out/saved.glb")).unwrap(), b"previous");
    assert!(!call(
        d,
        &[
            "--output-root",
            "out",
            "export",
            "asset.jasset",
            "../escaped.glb"
        ]
    )
    .status
    .success());
    assert!(!d.join("escaped.glb").exists());
    assert!(
        !call(d, &["--input-root", "out", "inspect", "../asset.jasset"])
            .status
            .success()
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(d, d.join("out/link")).unwrap();
        assert!(!call(
            d,
            &[
                "--output-root",
                "out",
                "--overwrite",
                "export",
                "asset.jasset",
                "link/escaped.glb"
            ]
        )
        .status
        .success());
    }
    ok(
        d,
        &[
            "--output-root",
            "out",
            "--overwrite",
            "export",
            "asset.jasset",
            "saved.glb",
        ],
    );
}

#[test]
fn bmesh_split_and_extrude_match_pinned_blender() {
    let tmp = fixture();
    let d = tmp.path();
    let reference: Value =
        serde_json::from_str(include_str!("blender-4.5-reference.json")).unwrap();
    write(
        d,
        "split.json",
        json!([{"op":"seam","edge":[2,3],"marked":true},{"op":"split_edge","edge":[2,3],"factor":0.25}]),
    );
    ok(
        d,
        &["edit", "asset.jasset", "Canopy", "split.json", "split.jasset"],
    );
    let a = source(d, "split.jasset");
    let mesh = &a["meshes"][0];
    let near = |a: &Value, b: &Value| {
        let a = a.as_array().unwrap();
        let b = b.as_array().unwrap();
        assert_eq!(a.len(), b.len());
        assert!(a
            .iter()
            .zip(b)
            .all(|(a, b)| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 1e-6));
    };
    near(&mesh["positions"][6], &reference["split_position"]);
    assert_eq!(
        mesh["seams"].as_array().unwrap().len() as u64,
        reference["split_seams"].as_u64().unwrap()
    );
    for name in ["trunk", "branch"] {
        let f = &mesh["faces"][name];
        let i = f["vertices"]
            .as_array()
            .unwrap()
            .iter()
            .position(|v| v == 6)
            .unwrap();
        for ch in 0..2 {
            near(
                &f["uv"][ch][i],
                &reference["incident_faces"][name]["uv"][ch],
            );
        }
    }
    write(
        d,
        "extrude.json",
        json!([{"op":"extrude","face":"branch","offset":[0,0,0.2]}]),
    );
    ok(
        d,
        &[
            "edit",
            "split.jasset",
            "Canopy",
            "extrude.json",
            "extruded.jasset",
        ],
    );
    let a = source(d, "extruded.jasset");
    let m = &a["meshes"][0];
    assert_eq!(
        json!(m["positions"].as_array().unwrap().len()),
        reference["after_extrude"]["vertices"]
    );
    assert_eq!(
        json!(m["faces"].as_object().unwrap().len()),
        reference["after_extrude"]["faces"]
    );
    ok(d, &["export", "extruded.jasset", "extruded.glb"]);
    let f = gltf::Gltf::open(d.join("extruded.glb")).unwrap();
    let p = f.meshes().next().unwrap().primitives().nth(1).unwrap();
    let n = p
        .reader(|_| f.blob.as_deref())
        .read_normals()
        .unwrap()
        .next()
        .unwrap();
    near(&json!(n), &reference["after_extrude"]["cap_normal"]);
}

#[test]
fn pack_keeps_pixel_margins_and_average_scale_equalizes_density() {
    let tmp = fixture();
    let d = tmp.path();
    write(
        d,
        "pack.json",
        json!([{"op":"average_island_scale","channel":1},{"op":"pack","channel":1,"resolution":128,"margin":3}]),
    );
    ok(
        d,
        &["edit", "asset.jasset", "Canopy", "pack.json", "packed.jasset"],
    );
    let v = ok(d, &["lightmap", "packed.jasset", "Canopy", "1", "128", "3"]);
    assert_eq!(v["warnings"], json!([]));
    let a = source(d, "packed.jasset");
    let mesh = &a["meshes"][0];
    let density = |name: &str| {
        let face = &mesh["faces"][name];
        let coords = &face["uv"][1];
        let v = |i: usize| {
            let p = &mesh["positions"][face["vertices"][i].as_u64().unwrap() as usize];
            jolteon_ir::Vec3::from_array(serde_json::from_value(p.clone()).unwrap())
        };
        let u = |i: usize| {
            let p = &coords[i];
            (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())
        };
        let mut world = 0.;
        let mut uv = 0.;
        for i in 1..3 {
            world += (v(i) - v(0)).cross(v(i + 1) - v(0)).len() as f64;
            let (a, b, c) = (u(0), u(i), u(i + 1));
            uv += ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs();
        }
        uv / world
    };
    assert!((density("trunk") - density("branch")).abs() < 1e-5);
    ok(d, &["new", "Block", "block.jasset"]);
    assert_eq!(
        ok(d, &["inspect", "block.jasset"])["asset"]["meshes"][0]["triangles"],
        12
    );
}

#[test]
fn static_fbx_contains_lod_group_geometry_uvs_and_collision() {
    use fbxcel::pull_parser::{any::AnyParser, v7400::Event};
    let tmp = fixture();
    let d = tmp.path();
    ok(d, &["edit", "asset.jasset", "Canopy", "a.json", "one.jasset"]);
    ok(d, &["edit", "one.jasset", "Canopy", "b.json", "two.jasset"]);
    fs::write(
        d.join("lods.json"),
        include_bytes!("../../../examples/authoring/lods.json"),
    )
    .unwrap();
    ok(
        d,
        &["edit", "two.jasset", "Canopy", "lods.json", "assembled.jasset"],
    );
    let r = ok(d, &["export-lods", "assembled.jasset", "Canopy", "group.fbx"]);
    let meshes = r["asset"]["meshes"].as_array().unwrap();
    let counts: Vec<_> = meshes
        .iter()
        .map(|m| m["triangles"].as_u64().unwrap())
        .collect();
    assert_eq!(counts, [4, 3, 2, 12]);
    assert_eq!(meshes[3]["name"], "UBX_Canopy_00");
    let reader = std::io::BufReader::new(fs::File::open(d.join("group.fbx")).unwrap());
    let AnyParser::V7400(mut parser) = AnyParser::from_seekable_reader(reader).unwrap() else {
        panic!("FBX version")
    };
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    loop {
        match parser.next_event().unwrap() {
            Event::StartNode(node) => *counts.entry(node.name().into()).or_default() += 1,
            Event::EndFbx(footer) => {
                footer.unwrap();
                break;
            }
            Event::EndNode => {}
        }
    }
    assert_eq!(counts["Model"], 5);
    assert_eq!(counts["NodeAttribute"], 1);
    assert_eq!(counts["Geometry"], 4);
    assert_eq!(counts["LayerElementUV"], 6);
    assert_eq!(counts["LayerElementNormal"], 4);
}

#[test]
fn rig_reuse_remaps_weights_binds_and_tracks_by_name() {
    let tmp = fixture();
    let d = tmp.path();
    let mut a = source(d, "asset.jasset");
    let bone =
        |name: &str, parent: Value| json!({"name":name,"parent":parent,"translation":[0,0,0]});
    a["bones"] = json!([
        bone("root", Value::Null),
        bone("left", json!(0)),
        bone("right", json!(0))
    ]);
    let mut template = a.clone();
    template["bones"].as_array_mut().unwrap().swap(1, 2);
    let mesh = &mut a["meshes"][0];
    mesh["weights"] = json!(vec![
        json!({"1":1.0});
        mesh["positions"].as_array().unwrap().len()
    ]);
    let mat = |x: f32| {
        [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., x, 0., 0., 1.,
        ]
    };
    mesh["inverse_binds"] = json!([mat(0.), mat(1.), mat(2.)]);
    a["clips"] =
        json!({"walk":[{"bone":1,"keys":[{"time":0,"translation":[0,0,0],"rotation":[0,0,0,1]}]}]});
    write(d, "source.jasset", a);
    write(d, "rig.jasset", template.clone());
    ok(d, &["reuse-rig", "source.jasset", "rig.jasset", "reused.jasset"]);
    let r = source(d, "reused.jasset");
    assert_eq!(r["meshes"][0]["weights"][0], json!({"2":1.0}));
    assert_eq!(r["clips"]["walk"][0]["bone"], 2);
    assert_eq!(r["meshes"][0]["inverse_binds"][2], json!(mat(1.)));
    template["bones"][2]["translation"] = json!([0, 0, 0.5]);
    write(d, "different.jasset", template);
    assert!(
        !call(d, &["reuse-rig", "source.jasset", "different.jasset", "bad.jasset"])
            .status
            .success()
    );
    assert!(!d.join("bad.jasset").exists());
}

#[test]
fn external_material_can_use_a_sibling_inside_the_input_root() {
    let tmp = fixture();
    let d = tmp.path();
    fs::create_dir(d.join("assets")).unwrap();
    fs::create_dir(d.join("textures")).unwrap();
    let mut a = source(d, "asset.jasset");
    let bytes = jolteon_cpu::encode::encode_png_rgba(1, 1, &[120, 100, 80, 255]);
    fs::write(d.join("textures/bark.png"), bytes).unwrap();
    a["materials"][0]["textures"]["color"] = json!({"path":"../textures/bark.png","channel":0});
    write(d, "assets/a.jasset", a);
    let r = ok(d, &["export", "assets/a.jasset", "valid.glb"]);
    assert_eq!(r["warnings"], json!([]));
    assert!(!call(
        d,
        &["--input-root", "assets", "export", "a.jasset", "blocked.glb"]
    )
    .status
    .success());
}

#[test]
fn mcp_keeps_host_roots_across_scene_reset_and_exports() {
    use std::io::Write;
    use std::process::Stdio;
    let tmp = fixture();
    let d = tmp.path();
    fs::create_dir(d.join("out")).unwrap();
    ok(d, &["export", "asset.jasset", "in.glb"]);
    let mut server = Command::new(env!("CARGO_BIN_EXE_jolteon-mcp"))
        .current_dir(d)
        .env_clear()
        .env("JOLTEON_INPUT_ROOT", d)
        .env("JOLTEON_OUTPUT_ROOT", d.join("out"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    let cases = [
        ("tx", json!({"action":"reset"}), false),
        (
            "eval",
            json!({"load_path":"in.glb","code":"","strict":false}),
            false,
        ),
        (
            "eval",
            json!({"load_path":"../in.glb","code":"","strict":false}),
            true,
        ),
        ("export", json!({"path":"saved.png"}), false),
        ("export", json!({"path":"saved.png"}), true),
        ("export", json!({"path":"../elsewhere.png"}), true),
    ];
    for (i, (name, args, _)) in cases.iter().enumerate() {
        writeln!(input,"{}",json!({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
    }
    drop(input);
    let response = server.wait_with_output().unwrap();
    assert!(response.status.success());
    let lines = String::from_utf8(response.stdout).unwrap();
    assert_eq!(lines.lines().count(), cases.len());
    for (line, (_, _, error)) in lines.lines().zip(cases) {
        let r: Value = serde_json::from_str(line).unwrap();
        assert_eq!(r["result"]["isError"], error, "{r}");
    }
    assert!(d.join("out/saved.png").is_file());
    assert!(!d.join("elsewhere.png").exists());
}

fn animated_source(dir: &Path) {
    fs::write(
        dir.join("motion.json"),
        include_bytes!("../../../examples/authoring/animation.json"),
    )
    .unwrap();
    ok(
        dir,
        &["edit", "asset.jasset", "Canopy", "motion.json", "sway.jasset"],
    );
}

#[test]
fn independent_curves_trim_and_loop_survive_exchange() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    ok(d, &["export", "sway.jasset", "anim.glb"]);
    let glb = gltf::Gltf::open(d.join("anim.glb")).unwrap();
    let animation = glb.animations().next().unwrap();
    assert_eq!(animation.channels().count(), 3);
    for ch in animation.channels() {
        use gltf::animation::{Interpolation, Property};
        let r = ch.reader(|_| glb.blob.as_deref());
        let times: Vec<_> = r.read_inputs().unwrap().collect();
        let sampler = ch.sampler();
        match ch.target().property() {
            Property::Translation => {
                assert_eq!(sampler.interpolation(), Interpolation::Step);
                assert_eq!(times, [0., 0.5, 1.]);
            }
            Property::Rotation => {
                assert_eq!(sampler.interpolation(), Interpolation::CubicSpline);
                assert_eq!(sampler.output().count(), 6);
            }
            Property::Scale => {
                assert_eq!(times, [0., 0.25, 1.]);
            }
            _ => panic!("unexpected channel"),
        }
    }
    ok(d, &["import", "anim.glb", "decoded.jasset"]);
    let a = source(d, "decoded.jasset");
    assert_eq!(a["looping"], json!(["sway"]));
    let c = &a["clips"]["sway"][0]["curves"];
    assert_eq!(
        c["rotation"]["keys"][0]["outgoing"],
        json!([0., 0., 1.5, 0.])
    );
    // Pivot moves the root translation values, leaving derivatives and scale unchanged.
    assert!((c["translation"]["keys"][1]["value"][1].as_f64().unwrap() + 0.1).abs() < 1e-6);
    write(
        d,
        "revise.json",
        json!([
            {"op":"move_key","clip":"sway","bone":0,"path":"translation","time":0.5,"to":0.6},
            {"op":"delete_key","clip":"sway","bone":0,"path":"scale","time":0.25},
            {"op":"trim_clip","clip":"sway","start":0.25,"end":0.75},
            {"op":"loop_clip","clip":"sway","enabled":true}
        ]),
    );
    ok(
        d,
        &["edit", "decoded.jasset", "Canopy", "revise.json", "cut.jasset"],
    );
    let cut = source(d, "cut.jasset");
    let c = &cut["clips"]["sway"][0]["curves"];
    assert_eq!(c["rotation"]["keys"][0]["time"], 0.);
    assert!((c["translation"]["keys"][1]["time"].as_f64().unwrap() - 0.35).abs() < 1e-6);
    assert_eq!(c["scale"]["keys"].as_array().unwrap().len(), 2);
    for (time, out) in [("0.125", "one.glb"), ("0.625", "wrapped.glb")] {
        ok(d, &["pose", "cut.jasset", "Canopy", "sway", time, out]);
    }
    assert_eq!(
        fs::read(d.join("one.glb")).unwrap(),
        fs::read(d.join("wrapped.glb")).unwrap()
    );
    write(
        d,
        "bad.json",
        json!([{"op":"move_key","clip":"sway","bone":0,"time":0,"to":0.5}]),
    );
    assert!(!call(
        d,
        &["edit", "cut.jasset", "Canopy", "bad.json", "conflict.jasset"]
    )
    .status
    .success());
    assert!(!d.join("conflict.jasset").exists());
    let info = ok(
        d,
        &["playback", "cut.jasset", "Canopy", "sway", "8", "preview.png"],
    );
    assert_eq!(info["asset"]["frames"], 4);
    let bytes = fs::read(d.join("preview.png")).unwrap();
    let mut pos = 8;
    let mut frames = 0;
    while pos < bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        match &bytes[pos + 4..pos + 8] {
            b"acTL" => assert_eq!(&bytes[pos + 8..pos + 16], &[0, 0, 0, 4, 0, 0, 0, 0]),
            b"fcTL" => frames += 1,
            _ => {}
        }
        pos += len + 12;
    }
    assert_eq!(frames, 4);
    for view in ["front", "side"] {
        ok(
            d,
            &[
                "playback",
                "cut.jasset",
                "Canopy",
                "sway",
                "8",
                view,
                "96",
                &format!("{view}.png"),
            ],
        );
        let bytes = fs::read(d.join(format!("{view}.png"))).unwrap();
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 96);
    }
    assert_ne!(
        fs::read(d.join("front.png")).unwrap(),
        fs::read(d.join("side.png")).unwrap()
    );
    assert!(!call(
        d,
        &["playback", "cut.jasset", "Canopy", "sway", "8", "bad-view", "96", "bad.png"]
    )
    .status
    .success());
    assert!(!d.join("bad.png").exists());
}

#[test]
fn retarget_keeps_destination_rest_pose_and_transfers_motion() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let q = 0.5f32.sqrt();
    write(
        d,
        "target.json",
        json!([
            {"op":"bone","bone":{"name":"helper","translation":[0,2,0],"rotation":[0,0,q,q]}},
            {"op":"bone","bone":{"name":"trunk","parent":0,"translation":[1,0,0]}},
            {"op":"bind","bone":1}
        ]),
    );
    ok(
        d,
        &["edit", "asset.jasset", "Canopy", "target.json", "target.jasset"],
    );
    write(
        d,
        "map.json",
        json!({"joints":{"stem":"trunk"},"translation_scale":2.0}),
    );
    ok(
        d,
        &[
            "retarget",
            "sway.jasset",
            "sway",
            "target.jasset",
            "map.json",
            "wind",
            "8",
            "retargeted.jasset",
        ],
    );
    let dst = source(d, "target.jasset");
    let r = source(d, "retargeted.jasset");
    assert_eq!(dst["bones"], r["bones"]);
    assert_eq!(dst["meshes"], r["meshes"]);
    assert_eq!(r["looping"], json!(["wind"]));
    let t = &r["clips"]["wind"][0];
    assert_eq!(t["bone"], 1);
    let at = |path: &str, time: f64| {
        t["curves"][path]["keys"]
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["time"].as_f64() == Some(time))
            .unwrap()["value"]
            .clone()
    };
    let v = at("translation", 0.5);
    assert!(
        (v[0].as_f64().unwrap() - 1.).abs() < 1e-6 && (v[1].as_f64().unwrap() + 0.4).abs() < 1e-6
    );
    let rot = at("rotation", 0.5);
    // The source Hermite segment is (0,0,0.375,1) at half time, then normalized.
    let z = 0.375 / (1.0f64 + 0.375f64.powi(2)).sqrt();
    assert!((rot[2].as_f64().unwrap() - z).abs() < 1e-5);
    assert_eq!(at("scale", 0.), json!([1., 1., 1.]));
    ok(d, &["export", "retargeted.jasset", "motion.glb"]);
    assert!(gltf::Gltf::open(d.join("motion.glb")).is_ok());
    write(d, "missing.json", json!({"joints":{"absent":"trunk"}}));
    assert!(!call(
        d,
        &[
            "retarget",
            "sway.jasset",
            "sway",
            "target.jasset",
            "missing.json",
            "wind",
            "8",
            "invalid.jasset"
        ]
    )
    .status
    .success());
    assert!(!d.join("invalid.jasset").exists());
}

#[test]
fn scaled_animated_helper_survives_import_as_a_parent_track() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    ok(d, &["export", "sway.jasset", "initial.glb"]);
    let bytes = fs::read(d.join("initial.glb")).unwrap();
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut doc: Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let root = doc["skins"][0]["joints"][0].as_u64().unwrap();
    let helper = doc["nodes"].as_array().unwrap().len();
    doc["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"armature","children":[root],"scale":[2,1,3]}));
    for n in doc["scenes"][0]["nodes"].as_array_mut().unwrap() {
        if *n == root {
            *n = json!(helper)
        }
    }
    let channels = doc["animations"][0]["channels"].as_array_mut().unwrap();
    channels
        .iter_mut()
        .find(|c| c["target"]["path"] == "translation")
        .unwrap()["target"]["node"] = json!(helper);
    doc["buffers"][0]["uri"] = json!("buffer.bin");
    fs::write(d.join("buffer.bin"), &bytes[28 + json_len..]).unwrap();
    write(d, "helper.gltf", doc);
    let result = ok(d, &["import", "helper.gltf", "helper.jasset"]);
    assert_eq!(result["warnings"], json!([]));
    let a = source(d, "helper.jasset");
    assert_eq!(a["bones"][0]["name"], "armature");
    assert_eq!(a["bones"][0]["scale"], json!([2., 1., 3.]));
    assert_eq!(a["bones"][1]["parent"], 0);
    let tracks = a["clips"]["sway"].as_array().unwrap();
    assert!(tracks
        .iter()
        .any(|t| t["bone"] == 0 && t["curves"]["translation"]["interpolation"] == "STEP"));
    assert!(tracks
        .iter()
        .any(|t| t["bone"] == 1 && t["curves"]["rotation"]["interpolation"] == "CUBICSPLINE"));
    ok(d, &["export", "helper.jasset", "helper.glb"]);
    let re = gltf::Gltf::open(d.join("helper.glb")).unwrap();
    assert_eq!(re.skins().next().unwrap().joints().count(), 2);
}

#[test]
fn named_component_revision_is_atomic_and_preserves_other_curves() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let original = source(d, "sway.jasset");
    let copy = json!({"op":"duplicate_clip","source":"sway","clip":"variant"});
    let patch = json!({"op":"patch_component","clip":"variant","joint":"stem","path":"translation","axis":"z","keys":[{"time":0.5,"value":0.75}]});
    write(d, "small.json", json!([copy, patch]));
    let report = ok(
        d,
        &["edit", "sway.jasset", "Canopy", "small.json", "variant.jasset"],
    );
    let updates = &report["asset"]["changes"][1]["changed_keys"];
    assert_eq!(updates.as_array().unwrap().len(), 1);
    assert_eq!(updates[0]["before"]["value"], 0.);
    assert_eq!(updates[0]["after"]["value"], 0.75);
    let revised = source(d, "variant.jasset");
    let mut expected = original["clips"]["sway"].clone();
    expected[0]["curves"]["translation"]["keys"][1]["value"][2] = json!(0.75);
    assert_eq!(revised["clips"]["variant"], expected);
    assert_eq!(revised["clips"]["sway"], original["clips"]["sway"]);
    assert_eq!(revised["looping"], json!(["sway", "variant"]));
    for bad in [
        json!({"joint":"missing"}),
        json!({"axis":"w"}),
        json!({"keys":[{"time":0.2,"value":3}]}),
        json!({"keys":[{"time":0,"value":1},{"time":0,"value":2}]}),
        json!({"keys":[{"time":0,"value":1,"incoming":1}]}),
    ] {
        let mut invalid = patch.clone();
        for (k, v) in bad.as_object().unwrap() {
            invalid[k] = v.clone()
        }
        write(d, "fail.json", json!([copy, invalid]));
        assert!(
            !call(d, &["edit", "sway.jasset", "Canopy", "fail.json", "fail.jasset"])
                .status
                .success()
        );
        assert!(!d.join("fail.jasset").exists());
    }
    write(d, "duplicate.json", json!([copy]));
    assert!(!call(
        d,
        &[
            "edit",
            "variant.jasset",
            "Canopy",
            "duplicate.json",
            "fail.jasset"
        ]
    )
    .status
    .success());
    write(
        d,
        "cubic.json",
        json!([{"op":"patch_component","clip":"variant","joint":"stem","path":"rotation","axis":"z","keys":[{"time":0,"value":0,"outgoing":0.25}]}]),
    );
    ok(
        d,
        &["edit", "variant.jasset", "Canopy", "cubic.json", "cubic.jasset"],
    );
    assert_eq!(
        source(d, "cubic.jasset")["clips"]["variant"][0]["curves"]["rotation"]["keys"][0]["outgoing"],
        json!([0., 0., 0.25, 0.])
    );
}

#[test]
fn samples_model_and_reference_joint_space_and_detects_crossings() {
    let tmp = fixture();
    let d = tmp.path();
    write(
        d,
        "motion.json",
        json!([
            {"op":"bone","bone":{"name":"parent","translation":[2,0,0],"rotation":[0,0,1,0],"scale":[2,1,1]}},
            {"op":"bone","bone":{"name":"foot","parent":0,"translation":[0,0,0]}},
            {"op":"set_curve","clip":"step","bone":"foot","path":"translation","curve":{"keys":[{"time":0,"value":[-1,0,0]},{"time":0.5,"value":[1,0,0]},{"time":1,"value":[-1,0,0]}]}},
            {"op":"loop_clip","clip":"step","enabled":true}
        ]),
    );
    ok(
        d,
        &["edit", "asset.jasset", "Canopy", "motion.json", "step.jasset"],
    );
    let mut options = json!({"fps":4,"joints":["foot","parent"],"crossings":[{"first":"foot","second":"parent","axis":"x"}],"transforms":true});
    write(d, "measure.json", options.clone());
    let a = &ok(d, &["sample", "step.jasset", "step", "measure.json"])["asset"];
    assert_eq!(a["frames"][0]["positions"][0], json!([4., 0., 0.]));
    assert_eq!(a["positions"]["foot"]["range"], json!([4., 0., 0.]));
    assert_eq!(a["frames"][4]["seconds"], 1.);
    assert_eq!(a["crossings"][0]["times_seconds"], json!([0.25, 0.75]));
    assert_eq!(a["crossings"][0]["intervals_seconds"], json!([0.5, 0.5]));
    options["relative_to"] = json!("parent");
    write(d, "measure.json", options);
    let a = &ok(d, &["sample", "step.jasset", "step", "measure.json"])["asset"];
    assert_eq!(a["frames"][0]["positions"][0], json!([-1., 0., 0.]));
    assert_eq!(a["frames"][2]["matrices"][0][12], 1.);
    assert_eq!(a["positions"]["foot"]["range"], json!([2., 0., 0.]));
    write(
        d,
        "zero.json",
        json!([{"op":"set_curve","clip":"step","bone":"parent","path":"scale","curve":{"keys":[{"time":0,"value":[0,1,1]}]}}]),
    );
    ok(d, &["edit", "step.jasset", "Canopy", "zero.json", "zero.jasset"]);
    let failure = call(d, &["sample", "zero.jasset", "step", "measure.json"]);
    assert!(String::from_utf8_lossy(&failure.stderr).contains("singular reference joint"));
}

#[test]
fn comparison_uses_one_camera_labels_and_reports_measurements() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    write(
        d,
        "job.json",
        json!([
            {"op":"duplicate_clip","source":"sway","clip":"variant"},
            {"op":"patch_component","clip":"variant","joint":"stem","path":"translation","axis":"x","keys":[{"time":0.5,"value":1.2}]}
        ]),
    );
    ok(d, &["edit", "sway.jasset", "Canopy", "job.json", "review.jasset"]);
    let opts = json!({"fps":4,"size":96,"view":"front","half_speed":true,"passes":2,"labels":["Before","After"],"measure":{"fps":8,"joints":["stem"]}});
    write(d, "compare.json", opts);
    let args = [
        "compare",
        "review.jasset",
        "Canopy",
        "sway",
        "variant",
        "compare.json",
        "compare.png",
    ];
    let a = &ok(d, &args)["asset"];
    assert_eq!(a["frames"], 8);
    assert_eq!(a["after"]["sample_count"], 9);
    assert!(
        (a["peak_position_difference"]["stem"]["distance_m"]
            .as_f64()
            .unwrap()
            - 1.)
            .abs()
            < 1e-6
    );
    assert!((a["position_range_delta"]["stem"][0].as_f64().unwrap() - 1.).abs() < 1e-6);
    let bytes = fs::read(d.join("compare.png")).unwrap();
    let (w, h, pixels) = jolteon_cpu::loaders::decode_image_rgba(&bytes).unwrap();
    assert_eq!((w, h), (192, 112));
    let mut different_labels = false;
    for (y, row) in pixels.chunks_exact(192 * 4).enumerate() {
        let (left, right) = row.split_at(96 * 4);
        if y < 16 {
            different_labels |= left != right;
        } else {
            assert_eq!(left, right, "first poses must align");
        }
    }
    assert!(different_labels);
    let mut pos = 8;
    let mut count = 0;
    while pos < bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        if &bytes[pos + 4..pos + 8] == b"fcTL" {
            assert_eq!(&bytes[pos + 28..pos + 32], &[0, 2, 0, 4]);
            count += 1;
        }
        pos += 12 + len;
    }
    assert_eq!(count, 8);
    assert!(!call(d, &args).status.success());
    assert_eq!(fs::read(d.join("compare.png")).unwrap(), bytes);
    let mut mp4 = args;
    mp4[6] = "compare.mp4";
    let fail = call(d, &mp4); // This fixture deliberately has an empty PATH.
    assert!(!fail.status.success());
    assert!(String::from_utf8_lossy(&fail.stderr).contains("FFmpeg"));
    assert!(!d.join("compare.mp4").exists());
}

#[test]
fn comparison_holds_short_clips_and_samples_the_authored_loop_endpoint() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let a = source(d, "sway.jasset");
    let mut legacy = a;
    legacy["version"] = json!(1);
    legacy["clips"] = json!({"short":[{"bone":0,"keys":[
        {"time":0,"translation":[0,0,0],"rotation":[0,0,0,1]},
        {"time":0.25,"translation":[1,0,0],"rotation":[0,0,0,1]}
    ]}]});
    legacy["looping"] = json!(["short"]);
    write(d, "legacy.jasset", legacy);
    write(
        d,
        "ops.json",
        json!([
            {"op":"duplicate_clip","source":"short","clip":"long"},
            {"op":"key","clip":"long","bone":"stem","key":{"time":0.6,"translation":[1,0,0],"rotation":[0,0,0,1]}},
            {"op":"loop_clip","clip":"long","enabled":false}
        ]),
    );
    ok(
        d,
        &["edit", "legacy.jasset", "Canopy", "ops.json", "mixed.jasset"],
    );
    write(d, "sample.json", json!({"fps":10,"joints":["stem"]}));
    let s = &ok(d, &["sample", "legacy.jasset", "short", "sample.json"])["asset"];
    assert_eq!(s["sample_count"], 4);
    assert_eq!(s["frames"][3]["positions"][0], json!([1., 0., 0.]));
    write(
        d,
        "options.json",
        json!({"fps":4,"view":"side","size":48,"measure":{"fps":20,"joints":["stem"]}}),
    );
    let c = &ok(
        d,
        &[
            "compare",
            "mixed.jasset",
            "Canopy",
            "short",
            "long",
            "options.json",
            "mixed.png",
        ],
    )["asset"];
    assert_eq!(c["frames"], 4);
    assert_eq!(c["peak_position_difference"]["stem"]["distance_m"], 0.);
    assert_eq!(c["after"]["sample_count"], 13); // 0.6 seconds is inexact in f32.
}

#[path = "cases/rig_edits.rs"]
mod rig_edits;

#[test]
fn clip_metadata_emission_and_surface_sampling_survive_native_edits() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let mut a = source(d, "sway.jasset");
    a["materials"][0]["emissive"] = json!([0.125, 0.25, 0.5]);
    a["materials"][0]["textures"]["emissive"] = json!({"path":"marker.png","channel":1});
    write(d, "source.jasset", a);
    write(
        d,
        "extras.json",
        json!([
            {"op":"set_clip_extras","clip":"sway","extras":{"actorTravelMeters":[0,0,2.5]}},
            {"op":"duplicate_clip","source":"sway","clip":"once"},
            {"op":"loop_clip","clip":"once","enabled":false}
        ]),
    );
    ok(
        d,
        &["edit", "source.jasset", "Canopy", "extras.json", "edited.jasset"],
    );
    ok(d, &["export", "edited.jasset", "out.glb"]);
    ok(d, &["import", "out.glb", "again.jasset"]);
    let again = source(d, "again.jasset");
    assert_eq!(again["materials"][0]["emissive"], json!([0.125, 0.25, 0.5]));
    let emissive = &again["materials"][0]["textures"]["emissive"];
    assert_eq!(emissive["channel"], 1);
    assert_eq!(
        again["images"][emissive["path"].as_str().unwrap()],
        source(d, "asset.jasset")["images"]["marker.png"]
    );
    for name in ["once", "sway"] {
        assert_eq!(
            again["clip_extras"][name]["actorTravelMeters"],
            json!([0, 0, 2.5])
        );
    }
    assert_eq!(again["looping"], json!(["sway"]));
    write(d, "regions.json", json!({"fps":10,"regions":{"first":[0]}}));
    let surface = ok(
        d,
        &[
            "sample-surface",
            "again.jasset",
            "Canopy",
            "sway",
            "regions.json",
        ],
    );
    let frames = surface["asset"]["frames"].as_array().unwrap();
    assert_eq!(frames.first().unwrap()["seconds"], 0.0);
    assert_eq!(frames.last().unwrap()["seconds"], 1.0);
    let bound = &frames[0]["regions"]["first"];
    assert_eq!(bound["min"], bound["max"]);
    assert!(frames[0]["signed_volume_m3"].is_number());
    write(
        d,
        "bad.json",
        json!({"fps":10,"regions":{"missing":[999999]}}),
    );
    assert!(!call(
        d,
        &["sample-surface", "again.jasset", "Canopy", "sway", "bad.json"]
    )
    .status
    .success());
}

#[test]
fn compare_independent_skeletons_matches_joint_names() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    let mut right = source(d, "sway.jasset");
    right["bones"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"name":"unrelated","translation":[0,0,0]}));
    for track in right["clips"]["sway"].as_array_mut().unwrap() {
        track["bone"] = json!(1);
    }
    for w in right["meshes"][0]["weights"].as_array_mut().unwrap() {
        *w = json!({"1":1.0});
    }
    write(d, "right.jasset", right);
    write(d, "review.json", json!({"fps":2,"size":32,"view":"side"}));
    let r = ok(
        d,
        &[
            "compare-assets",
            "sway.jasset",
            "Canopy",
            "sway",
            "right.jasset",
            "Canopy",
            "sway",
            "review.json",
            "two.png",
        ],
    );
    assert_eq!(
        r["asset"]["peak_position_difference"]["stem"]["distance_m"],
        0.0
    );
    assert!(d.join("two.png").is_file());
}

#[path = "cases/rig_export.rs"]
mod rig_export;

#[path = "cases/review_fixes.rs"]
mod review_fixes;

#[test]
fn sequence_composes_travel_on_a_static_stage() {
    let tmp = fixture();
    let d = tmp.path();
    animated_source(d);
    write(
        d,
        "travel.json",
        json!([{"op":"set_clip_extras","clip":"sway","extras":{"actorTravelMeters":[0,0,0.5]}}]),
    );
    ok(
        d,
        &["edit", "sway.jasset", "Canopy", "travel.json", "moving.jasset"],
    );
    write(
        d,
        "sequence.json",
        json!({"fps":3,"size":32,"view":"side","clips":["sway","sway"],
          "stage":"asset.jasset","follow_joint":"stem"}),
    );
    let out = ok(
        d,
        &[
            "sequence",
            "moving.jasset",
            "Canopy",
            "sequence.json",
            "sequence.png",
        ],
    );
    assert_eq!(out["asset"]["duration_seconds"], 2.0);
    assert_eq!(out["asset"]["frames"], 7);
    assert_eq!(out["asset"]["travel_m"], json!([0., 0., 1.]));
    assert!(d.join("sequence.png").is_file());
}

#[test]
fn inventory_icon_frames_lod_zero_with_transparent_edges_for_native_and_glb_inputs() {
    let dir = fixture();
    let d = dir.path();
    let mut item = source(d, "asset.jasset");
    let original = item["meshes"][0].clone();
    for name in ["UCX_Canopy", "Canopy_LOD1"] {
        let mut extra = original.clone();
        extra["name"] = json!(name);
        for p in extra["positions"].as_array_mut().unwrap() {
            p[0] = json!(100. + p[0].as_f64().unwrap());
        }
        item["meshes"].as_array_mut().unwrap().push(extra);
    }
    write(d, "item.jasset", item);
    ok(d, &["export", "item.jasset", "item.glb"]);
    let args = |src| ["icon", src, "three-quarter", "64", "tile.png"];
    ok(d, &args("item.jasset"));
    let native = fs::read(d.join("tile.png")).unwrap();
    assert!(!call(d, &args("item.glb")).status.success());
    assert_eq!(native, fs::read(d.join("tile.png")).unwrap());
    ok(
        d,
        &[
            "--overwrite",
            "icon",
            "item.glb",
            "three-quarter",
            "64",
            "tile.png",
        ],
    );
    assert_eq!(native, fs::read(d.join("tile.png")).unwrap());
    let (w, h, rgba) = jolteon_cpu::loaders::decode_image_rgba(&native).unwrap();
    assert_eq!((w, h), (64, 64));
    let mut bounds = [w, h, 0, 0];
    let mut partial = 0;
    for (i, p) in rgba.chunks_exact(4).enumerate() {
        if p[3] > 0 {
            let (x, y) = (i as u32 % w, i as u32 / w);
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
            partial += usize::from(p[3] < 255);
        }
    }
    assert!(partial > 0);
    let [left, top, right, bottom] = bounds;
    assert!(
        left >= 3 && top >= 3 && right <= 60 && bottom <= 60,
        "{bounds:?}"
    );
    assert!((right - left).max(bottom - top) >= 53, "{bounds:?}");
    assert!(
        (left + right).abs_diff(63) <= 2 && (top + bottom).abs_diff(63) <= 2,
        "{bounds:?}"
    );
    for (view, size) in [("front", "2049"), ("unknown", "64")] {
        assert!(!call(d, &["icon", "item.glb", view, size, "bad.png"])
            .status
            .success());
        assert!(!d.join("bad.png").exists());
    }
}

#[test]
fn inventory_icon_angles_override_the_preset_and_roll_the_silhouette_clockwise() {
    let tmp = fixture();
    let d = tmp.path();
    ok(d, &["icon", "asset.jasset", "three-quarter", "64", "base.png"]);
    ok(
        d,
        &[
            "icon",
            "asset.jasset",
            "front",
            "64",
            "--az",
            "35",
            "--el",
            "16",
            "orbit.png",
        ],
    );
    let base = fs::read(d.join("base.png")).unwrap();
    assert_eq!(base, fs::read(d.join("orbit.png")).unwrap());

    let report = ok(
        d,
        &["icon", "asset.jasset", "--roll", "-270", "64", "rolled.png"],
    );
    assert_eq!(report["asset"]["roll_deg"], -270.);
    let (_, _, upright) = jolteon_cpu::loaders::decode_image_rgba(&base).unwrap();
    let (_, _, rolled) =
        jolteon_cpu::loaders::decode_image_rgba(&fs::read(d.join("rolled.png")).unwrap()).unwrap();
    let mut mismatches = 0;
    let mut changed = 0;
    for y in 0..64 {
        for x in 0..64 {
            let pixel = (y * 64 + x) * 4 + 3;
            let clockwise = (x * 64 + 63 - y) * 4 + 3;
            mismatches += usize::from(upright[pixel] != rolled[clockwise]);
            changed += usize::from(upright[pixel] != rolled[pixel]);
        }
    }
    assert!(mismatches < 10, "{mismatches} alpha samples differed");
    assert!(changed > 100);

    for args in [
        vec!["--roll"],
        vec!["--roll", "NaN"],
        vec!["--az", "inf"],
        vec!["--el", "-91"],
        vec!["--roll", "0", "--roll", "1"],
    ] {
        let mut command = vec!["icon", "asset.jasset"];
        command.extend(args);
        command.push("bad.png");
        assert!(!call(d, &command).status.success(), "{command:?}");
        assert!(!d.join("bad.png").exists());
    }
}

#[test]
fn mcp_asset_calls_match_cli_reports_and_artifacts_in_host_roots() {
    use std::io::Write;
    use std::process::Stdio;

    let tmp = fixture();
    let d = tmp.path();
    let output = TempDir::new().unwrap();
    animated_source(d);
    fs::copy(d.join("asset.jasset"), d.join("Écorce test.jasset")).unwrap();
    let operations: &[(&[&str], Option<&str>)] = &[
        (&["inspect", "Écorce test.jasset"], None),
        (
            &[
                "icon",
                "Écorce test.jasset",
                "64",
                "--roll",
                "-25",
                "nested/icons/icône.png",
            ],
            Some("nested/icons/icône.png"),
        ),
        (
            &["edit", "asset.jasset", "Canopy", "motion.json", "edited.jasset"],
            Some("edited.jasset"),
        ),
        (
            &[
                "playback", "sway.jasset", "Canopy", "sway", "4", "front", "32", "clip.png",
            ],
            Some("clip.png"),
        ),
        (&["export", "sway.jasset", "rig.glb"], Some("rig.glb")),
        (&["lightmap", "asset.jasset", "Canopy", "1", "32", "1"], None),
    ];
    let mut server = Command::new(env!("CARGO_BIN_EXE_jolteon-mcp"))
        .current_dir(output.path())
        .env_clear()
        .env("JOLTEON_INPUT_ROOT", d)
        .env("JOLTEON_OUTPUT_ROOT", output.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = server.stdin.take().unwrap();
    let mut calls: Vec<_> = operations
        .iter()
        .map(|(op, _)| json!({"command":op[0],"args":op[1..]}))
        .collect();
    let edit = calls.iter_mut().find(|call| call["command"] == "edit").unwrap();
    edit["args"][2] = json!("inline-only.json");
    edit["jobs"] = json!({"inline-only.json":source(d, "motion.json")});
    calls.extend([
        json!({"command":"wear-regions","args":["asset.jasset","Canopy","slots.json","slots-out.json"],"jobs":{"slots.json":{"head":["stem"]}}}),
        json!({"command":"new","args":["Another","rig.glb"]}),
        json!({"command":"new","args":["Outside","../outside.jasset"]}),
        json!({"command":"inspect","args":[d.join("asset.jasset")]}),
        json!({"command":"--output-root","args":["..","new","Outside","outside.jasset"]}),
        json!({"command":"new","args":["Bad",4]}),
        json!({"command":"new","args":["Bad","bad.jasset"],"overwrite":true}),
    ]);
    for (id, args) in calls.iter().enumerate() {
        writeln!(stdin,"{}",json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"asset","arguments":args}})).unwrap();
    }
    drop(stdin);
    let response = server.wait_with_output().unwrap();
    assert!(response.status.success());
    let replies: Vec<Value> = String::from_utf8(response.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), calls.len());
    for (index, (op, artifact)) in operations.iter().enumerate() {
        let reply = &replies[index]["result"];
        assert_eq!(reply["isError"], false, "{reply}");
        let report: Value =
            serde_json::from_str(reply["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(report, ok(d, op));
        if let Some(file) = artifact {
            assert_eq!(
                fs::read(output.path().join(file)).unwrap(),
                fs::read(d.join(file)).unwrap(),
                "{file}"
            );
        }
    }
    for reply in &replies[operations.len()..] {
        assert_eq!(reply["result"]["isError"], true, "{reply}");
    }
    assert!(!output.path().join("bad.jasset").exists());
}

#[test]
fn v2_empty_job_preserves_data_and_invalid_operation_identifies_index() {
    let tmp = fixture();
    let d = tmp.path();
    let mut input = source(d, "asset.jasset");
    input["version"] = json!(2);
    fs::write(d.join("v2.jasset"), serde_json::to_vec(&input).unwrap()).unwrap();
    fs::write(d.join("empty.json"), "[]").unwrap();
    ok(d, &["edit", "v2.jasset", "Canopy", "empty.json", "copy.jasset"]);
    let roundtrip = source(d, "copy.jasset");
    ok(d, &["edit", "copy.jasset", "Canopy", "empty.json", "again.jasset"]);
    assert_eq!(roundtrip, source(d, "again.jasset"));
    assert_eq!(roundtrip["version"], 2);
    fs::write(d.join("invalid.json"), r#"[{"op":"vertex","position":[0,0,0]},{"op":"face","id":"bad","face":{"vertices":[0,0,0],"material":0,"uv":[]}}]"#).unwrap();
    let result = call(d, &["edit", "v2.jasset", "Canopy", "invalid.json", "invalid.jasset"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("index 1"), "{:?}", result);
    assert!(!d.join("invalid.jasset").exists());
}

#[path = "cases/attributes.rs"]
mod attributes;
