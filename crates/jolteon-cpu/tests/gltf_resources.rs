//! External glTF resources and quantized texture coordinates through `load_scene_path`.
#![cfg(not(target_arch = "wasm32"))]
use jolteon_cpu::encode::encode_png_rgba;
use jolteon_cpu::loaders::load_scene_path;
use jolteon_ir::Scene;
use std::fs;

#[test]
fn gltf_loads_sibling_encoded_textures_and_quantized_uvs() {
    let root = std::env::temp_dir().join(format!("jolteon-gltf-resources-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("scene")).unwrap();
    fs::create_dir_all(root.join("tex")).unwrap();
    fs::write(root.join("tex/bark diffuse.png"), encode_png_rgba(2, 2, &[200; 16])).unwrap();

    let mut bin = Vec::new();
    for v in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
        bin.extend(v.to_le_bytes());
    }
    for v in [0f32, 0., 1., 0., 0., 1.] {
        bin.extend(v.to_le_bytes());
    }
    // Normalized unsigned short TEXCOORD_1 (core glTF / KHR_mesh_quantization).
    for v in [65535u16, 0, 0, 65535, 32768, 32768] {
        bin.extend(v.to_le_bytes());
    }
    fs::write(root.join("scene/mesh.bin"), &bin).unwrap();
    let gltf = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2}},"material":0}}]}}],
        "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0,"texCoord":1}}}}}}],
        "textures":[{{"source":0}}],"images":[{{"uri":"../tex/bark%20diffuse.png"}}],
        "buffers":[{{"byteLength":{},"uri":"mesh.bin"}}],
        "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":24}},
                       {{"buffer":0,"byteOffset":60,"byteLength":12}}],
        "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
                     {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}},
                     {{"bufferView":2,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"}}]}}"#,
        bin.len()
    );
    fs::write(root.join("scene/x.gltf"), gltf).unwrap();

    let mut scene = Scene::default();
    load_scene_path(&mut scene, &root.join("scene/x.gltf"), "x").unwrap();
    let uv1 = &scene.meshes[0].extra_uvs[&1];
    let expected = [(1., 0.), (0., 1.), (0.5, 0.5)];
    for (uv, (x, y)) in uv1.iter().zip(expected) {
        assert!((uv.x - x).abs() < 1e-4 && (uv.y - y).abs() < 1e-4, "{uv:?}");
    }
    let material = scene.materials.iter().find(|m| m.textures.base_color.is_some()).unwrap();
    assert_eq!(material.textures.channels[0], 1);
    assert!(scene.textures.iter().any(|t| t.width == 2 && t.height == 2));
    fs::remove_dir_all(&root).unwrap();
}
