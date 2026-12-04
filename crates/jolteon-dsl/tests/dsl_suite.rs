use jolteon_dsl::{gbnf_grammar, spec_text, Session};

#[test]
fn test_dsl_pipe_session_and_cow_tx() {
    assert!(spec_text().contains("Jolteon-Pipe"));
    assert!(gbnf_grammar().contains("root ::="));

    let mut sess = Session::new();
    let script = r#"
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        hero = torus(0.65, 0.22, z0=0.05) | mat("brushed_steel", base=(0.70, 0.74, 0.80), metallic=0.95, rough=0.22, aniso=0.5)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5, 1.5), ev=4.0, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0, 3.0), ev=3.2, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=42) | frame(hero, fill=0.68, az=32, el=24)
        render(engine="fast", res=(128, 128), tone="agx", strict=true)
    "#;
    let out = sess.eval(script, true);
    assert!(out.ok, "DSL eval failed:\n{}", out.summary);
    assert!(out.summary.contains("strict=PASS"));

    // Checkpoint, mutate into broken camera (strict rollback), then restore
    sess.checkpoint("good");
    let bad = sess.eval(r#"camera(pos=(0, 0, 100), target=(0, 0, 200))"#, true);
    assert!(!bad.ok, "off-screen camera should fail strict");
    // Auto-rollback preserved the working scene!
    let check = sess.inspect(Some((0.5, 0.5)));
    assert!(check.contains("probe(0.500,0.500):"));

    sess.rollback("good").expect("rollback ok");
    let png = sess.export_png();
    assert_eq!(&png[0..4], &[137, 80, 78, 71]);
    let sheet = sess.export_contact_sheet("4view").expect("4view sheet");
    assert_eq!(&sheet[0..4], &[137, 80, 78, 71]);
}
