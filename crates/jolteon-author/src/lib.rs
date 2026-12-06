//! Rust authoring commands for editable assets.
mod animation;
mod lint;
mod diff;
mod audit_geometry;
mod attributes;
mod projection;
mod bake;
mod texture;
mod atlas;
mod material_sample;
mod blender;
mod compare;
mod edit;
mod exchange;
mod fbx;
pub(crate) mod geometry;
mod glb;
mod icon;
mod import;
mod measure;
mod model;
mod playback;
mod retarget;
mod solve;
mod review;
mod rig;
mod rig_export;
mod sequence;
mod surface;
mod tangent;
mod uv;
mod wear;
use glam::{Mat4, Vec3};
use jolteon_io::{open_root, publish, Dir, ResourceDir};
use model::*;
use review::sheet;
use serde_json::{json, Value};
use std::path::Path;

pub const USAGE: &str =
    "jolteon asset [--input-root DIR] [--output-root DIR] [--overwrite] COMMAND ARGS
  version
  lint SOURCE PROFILE.json [OUT.json]
  diff LEFT RIGHT [OUT.json]
  new NAME OUT.jasset
  exchange-preview SOURCE.blend OUT.glb
  import SOURCE.glb|SOURCE.gltf|SOURCE.fbx|SOURCE.obj|SOURCE.stl OUT.jasset
  inspect SOURCE.jasset
  mesh SOURCE.jasset MESH
  face SOURCE.jasset MESH FACE
  vertex SOURCE.jasset MESH INDEX
  rig SOURCE.jasset
  reuse-rig SOURCE.jasset TEMPLATE.jasset OUT.jasset
  fit-wear BODY.jasset BODY_MESH PIECE.jasset SPEC.json OUT.jasset
  wear-regions BODY.jasset BODY_MESH SPEC.json OUT.json
  coverage BODY.jasset BODY_MESH SPEC.json OUT.json
  sample SOURCE.jasset CLIP REQUEST.json
  sequence SOURCE.jasset MESH OPTIONS.json OUT.png
  sample-surface SOURCE.jasset MESH CLIP REQUEST.json
  compare-assets LEFT.jasset LEFT_MESH LEFT_CLIP RIGHT.jasset RIGHT_MESH RIGHT_CLIP OPTIONS.json OUT.png|OUT.mp4
  compare SOURCE.jasset MESH BEFORE AFTER OPTIONS.json OUT.png|OUT.mp4
  playback SOURCE.jasset MESH CLIP FPS [VIEW SIZE] [--morphs JSON] [--attach JSON] OUT.png
  retarget SOURCE.jasset CLIP TARGET.jasset MAP.json NEW_CLIP FPS OUT.jasset
  Solving operations in edit jobs: ik, look_at, foot_lock, root_motion, mirror_clip, blend_clips, loop_fix, reduce_keys, time_warp
  clip SOURCE.jasset NAME
  edit SOURCE.jasset MESH OPERATIONS.json OUT.jasset
    Morphs: set_morph, morph_from_mesh, transfer_morph, rename_morph, delete_morph, apply_morph
    Sockets and vertex colors: socket, delete_socket, set_color, color_from, add_color_channel, remove_color_channel
    Geometry: select, primitive, weighted_normals, transform, mirror, weld, join, separate, flip, triangulate, recalculate_normals, bevel, bisect, fill_holes, solidify, smooth, shrinkwrap, boolean, remesh
    Curves: sweep, pipe, lathe, array, cable
    Collision: collision_hull, collision_decompose, collision_box, collision_capsule, collision_sphere
  export SOURCE.jasset OUT.glb
  export-rig SOURCE.jasset REFERENCE.glb OUT.glb
  export-lods SOURCE.jasset BASE_MESH OUT.fbx
  export-mesh SOURCE.jasset MESH OUT.glb
  lightmap SOURCE.jasset MESH CHANNEL RESOLUTION MARGIN
  layout SOURCE.jasset MESH CHANNEL RESOLUTION OUT.png
  checker SOURCE.jasset MESH [color] CHANNEL OUT.png
  icon SOURCE.jasset|SOURCE.glb|SOURCE.gltf [[VIEW] SIZE] [--az DEG] [--el DEG] [--roll DEG] [--morphs JSON] OUT.png
  review SOURCE.jasset LOD INCLUDE_HULLS OUT.png
  atlas SOURCE MESH SPEC.json OUT.jasset|NEW_PACKAGE_DIRECTORY
  texture pack|resize|dilate|normal_from_height SPEC.json OUT.png
  texture tile_check SPEC.json
  mask COLOR.png OPACITY.png OUT.png
  bake LOW.jasset LOW_MESH HIGH.jasset HIGH_MESH CHANNEL RESOLUTION PADDING DISTANCE normal|ao|color|emissive|metallic_roughness|curvature|thickness|height|position|bent_normal|id [--samples N] OUT.png
  pose SOURCE.jasset MESH CLIP TIME [--morphs JSON] OUT.glb";

fn mesh<'a>(asset: &'a Asset, name: &str) -> Result<&'a Mesh> {
    asset
        .meshes
        .iter()
        .find(|m| m.name == name)
        .ok_or_else(|| format!("unknown mesh '{name}'"))
}
fn number<T: std::str::FromStr>(s: &str) -> Result<T> {
    s.parse().map_err(|_| format!("invalid value '{s}'"))
}
/// Roots confine file access; explain why an absolute or escaping path was refused.
fn root_hint(path: &str, flag: &str) -> String {
    let path = Path::new(path);
    if path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
        format!(" (paths must be relative and stay inside {flag}, default: the current directory)")
    } else {
        String::new()
    }
}
fn read(root: &Dir, path: &str) -> Result<Vec<u8>> {
    root.read(path)
        .map_err(|e| format!("{path}: {e}{}", root_hint(path, "--input-root")))
}
fn source(root: &Dir, path: &str) -> Result<Asset> {
    let mut asset: Asset =
        serde_json::from_slice(&read(root, path)?).map_err(|e| format!("{path}: {e}"))?;
    asset.validate()?;
    asset.version = asset.version.max(2);
    Ok(asset)
}
fn audit_source(root: &Dir, path: &str, validate: bool) -> Result<Asset> {
    let bytes = read(root, path)?;
    let resources = folder(root, path)?;
    if matches!(Path::new(path).extension().and_then(|s| s.to_str()).map(str::to_lowercase).as_deref(), Some("glb" | "gltf")) {
        import::import(&bytes, &resources, path, &mut Vec::new())
    } else {
        let asset: Asset = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
        if validate { asset.validate()?; }
        Ok(asset)
    }
}
fn folder(root: &Dir, path: &str) -> Result<ResourceDir> {
    ResourceDir::for_asset(root, Path::new(path)).map_err(|e| e.to_string())
}
fn info(asset: &Asset) -> Value {
    json!({"name":asset.name,"pivot":asset.pivot,"materials":asset.materials.iter().map(|m|&m.name).collect::<Vec<_>>(),"meshes":asset.meshes.iter().map(|m|json!({"name":m.name,"vertices":m.positions.len(),"triangles":m.tri_count(),"uv_channels":m.channels(),"seams":m.seams.len(),"color_channels":m.faces.values().next().map_or(0,|f|f.colors.len()),"morphs":m.morphs.keys().collect::<Vec<_>>(),"skinned":!m.weights.is_empty()})).collect::<Vec<_>>(),"bones":asset.bones.len(),"sockets":asset.sockets,"clips":asset.clips.keys().collect::<Vec<_>>()})
}
fn skin_matrices(
    asset: &Asset,
    mesh: &Mesh,
    clip: &str,
    time: f32,
    wrap: bool,
) -> Result<Vec<Mat4>> {
    if !time.is_finite() {
        return Err("invalid pose time".into());
    }
    if mesh.weights.is_empty() {
        return Err("unbound mesh".into());
    }
    let posed = world_matrices(&animation::sample_bones(asset, clip, time, wrap)?);
    let inv = if mesh.inverse_binds.is_empty() {
        asset
            .bind_matrices()
            .into_iter()
            .map(|m| m.inverse())
            .collect()
    } else {
        mesh.inverse_binds.clone()
    };
    Ok(posed
        .into_iter()
        .zip(inv)
        .map(|(pose, inv)| pose * inv)
        .collect())
}
fn skinned_position(
    p: Vec3,
    w: &std::collections::BTreeMap<usize, f32>,
    matrices: &[Mat4],
) -> Vec3 {
    w.iter()
        .map(|(&i, &v)| matrices[i].transform_point3(p) * v)
        .sum()
}
fn posed(asset: &Asset, name: &str, clip: &str, time: f32, wrap: bool) -> Result<Asset> {
    let mut mesh = mesh(asset, name)?.clone();
    let matrices = skin_matrices(asset, &mesh, clip, time, wrap)?;
    for (p, w) in mesh.positions.iter_mut().zip(&mesh.weights) {
        *p = skinned_position(*p, w, &matrices);
    }
    for face in mesh.faces.values_mut() {
        for (n, &v) in face.normals.iter_mut().zip(&face.vertices) {
            let deform = mesh.weights[v]
                .iter()
                .fold(Mat4::ZERO, |acc, (&i, &w)| acc + matrices[i] * w);
            if deform.determinant().abs() < 1e-12 {
                continue;
            }
            *n = deform
                .inverse()
                .transpose()
                .transform_vector3(*n)
                .normalize_or_zero()
        }
    }
    mesh.weights.clear();
    mesh.inverse_binds.clear();
    Ok(Asset {
        sockets: Default::default(),
        version: 2,
        name: asset.name.clone(),
        pivot: asset.pivot,
        materials: asset.materials.clone(),
        images: asset.images.clone(),
        meshes: vec![mesh],
        bones: vec![],
        clips: Default::default(),
        clip_extras: Default::default(),
        looping: Default::default(),
    })
}

pub fn version() -> Value {
    json!({"version":env!("CARGO_PKG_VERSION"), "commit":env!("JOLTEON_COMMIT"),
           "dirty":env!("JOLTEON_DIRTY").parse::<bool>().ok()})
}

pub fn run(args: &[String]) -> Result<Value> {
    let mut args = args.iter().map(String::as_str).peekable();
    let (mut input, mut output, mut overwrite) = (".", ".", false);
    while let Some(&arg) = args.peek() {
        match arg {
            "--input-root" | "--output-root" => {
                args.next();
                let dir = args.next().ok_or("missing root directory")?;
                if arg == "--input-root" {
                    input = dir
                } else {
                    output = dir
                }
            }
            "--overwrite" => {
                args.next();
                overwrite = true
            }
            _ => break,
        }
    }
    let input = open_root(Path::new(input)).map_err(|e| e.to_string())?;
    let output = open_root(Path::new(output)).map_err(|e| e.to_string())?;
    let command: Vec<_> = args.collect();
    run_scoped(&input, &output, overwrite, &command, None)
}

/// Dispatch native authoring with directory capabilities already opened by the host.
pub fn run_scoped(
    input: &Dir,
    output: &Dir,
    overwrite: bool,
    args: &[&str],
    jobs: Option<&serde_json::Map<String, Value>>,
) -> Result<Value> {
    // Inline documents can supply job/spec arguments. Models and their resources always use the input root.
    let job = |path: &str| match jobs.and_then(|documents| documents.get(path)) {
        Some(document) => serde_json::to_vec(document).map_err(|e| e.to_string()),
        None => read(input, path),
    };
    let write = |path: &str, b: &[u8]| {
        publish(output, Path::new(path), b, overwrite).map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => format!("{path}: already exists; pass --overwrite to replace it"),
            _ => format!("{path}: {e}{}", root_hint(path, "--output-root")),
        })
    };
    let save = |path: &str, a: &Asset| -> Result<()> {
        if a.uses_v3_features() && a.version < 3 {
            let mut asset=a.clone();
            asset.version=3;
            return write(path,&serde_json::to_vec(&asset).map_err(|e|e.to_string())?);
        }
        write(path, &serde_json::to_vec(a).map_err(|e| e.to_string())?)
    };
    let mut warnings = vec![];
    let result = match args {
        ["version"] => version(),
        ["lint", src, profile, rest @ ..] if rest.len() <= 1 => {
            let a = audit_source(input, src, false)?;
            let profile = serde_json::from_slice(&job(profile)?).map_err(|e| e.to_string())?;
            let report = lint::lint(&a, &folder(input,src)?, profile, |path|audit_source(input,path,true))?;
            if let [out] = rest {write(out, &serde_json::to_vec(&json!({"tool":version(),"asset":report})).map_err(|e|e.to_string())?)?;}
            report
        }
        ["diff", left, right, rest @ ..] if rest.len() <= 1 => {
            let report=diff::diff(&audit_source(input,left,true)?,&folder(input,left)?,&audit_source(input,right,true)?,&folder(input,right)?)?;
            if let [out] = rest {write(out, &serde_json::to_vec(&json!({"tool":version(),"asset":report})).map_err(|e|e.to_string())?)?;}
            report
        }
        ["help"] => json!({"usage":USAGE}),
        ["new", name, out] => {
            let mut asset: Asset = serde_json::from_str(include_str!("../blockout.json"))
                .map_err(|e| e.to_string())?;
            asset.name = name.to_string();
            asset.meshes[0].name = name.to_string();
            asset.validate()?;
            save(out, &asset)?;
            info(&asset)
        }
        ["mesh", src, name] => {
            let a = source(input, src)?;
            let m = mesh(&a, name)?;
            json!({"name":m.name,"faces":m.faces.keys().collect::<Vec<_>>(),"vertices":m.positions.len(),"seams":m.seams})
        }
        ["face", src, name, id] => {
            let a = source(input, src)?;
            json!(mesh(&a, name)?.faces.get(*id).ok_or("unknown face")?)
        }
        ["vertex", src, name, i] => {
            let a = source(input, src)?;
            let m = mesh(&a, name)?;
            let i: usize = number(i)?;
            json!({"position":m.positions.get(i).ok_or("unknown vertex")?,"weights":m.weights.get(i)})
        }
        ["reuse-rig", src, template, out] => {
            let mut a = source(input, src)?;
            a.reuse_rig(&source(input, template)?)?;
            save(out, &a)?;
            info(&a)
        }
        ["retarget", src, clip, dst, mapping, name, fps, out] => {
            let a = source(input, src)?;
            let mut target = source(input, dst)?;
            let map = serde_json::from_slice(&job(mapping)?).map_err(|e| e.to_string())?;
            retarget::transfer(
                &a,
                clip,
                &mut target,
                map,
                name,
                number(fps)?,
                &mut warnings,
            )?;
            save(out, &target)?;
            info(&target)
        }
        ["compare", src, mesh, before, after, options, out] => {
            let (eval,options)=attributes::Evaluation::from_options(&job(options)?,true)?;
            let asset=eval.asset(input,src,mesh)?;
            let dir=folder(input,src)?;
            compare::compare(
                [&asset, &asset],
                [mesh, mesh],
                [before, after],
                options,
                [&dir, &dir],
                (output, Path::new(out), overwrite),
                &mut warnings,
            )?
        }
        ["compare-assets", left, lm, lc, right, rm, rc, options, out] => {
            let (eval,options)=attributes::Evaluation::from_options(&job(options)?,true)?;
            let assets = [eval.asset(input, left,lm)?, eval.asset(input, right,rm)?];
            let dirs = [folder(input, left)?, folder(input, right)?];
            compare::compare(
                [&assets[0], &assets[1]],
                [lm, rm],
                [lc, rc],
                options,
                [&dirs[0], &dirs[1]],
                (output, Path::new(out), overwrite),
                &mut warnings,
            )?
        }
        ["sequence", src, mesh, options, out] => {
            let (eval,options)=attributes::Evaluation::from_options::<sequence::Options>(&job(options)?,true)?;
            let stage = options
                .stage
                .as_deref()
                .map(|path| {
                    let a = source(input, path)?;
                    if a.meshes.iter().any(|m| !m.weights.is_empty()) {
                        return Err("sequence stage must be static".into());
                    }
                    glb::export(&a, &folder(input, path)?, &mut warnings)
                })
                .transpose()?;
            let a = eval.asset(input,src,mesh)?;
            let dir = folder(input, src)?;
            jolteon_io::publish_with(output, Path::new(out), overwrite, |file| {
                sequence::render(
                    &a,
                    mesh,
                    &options,
                    &dir,
                    stage.as_deref(),
                    file,
                    &mut warnings,
                )
                .map_err(std::io::Error::other)
            })
            .map_err(|e| e.to_string())?
        }
        ["sample-surface", src, mesh, clip, request] => {
            let (eval,request)=attributes::Evaluation::from_options(&job(request)?,false)?;
            surface::sample(&eval.asset(input,src,mesh)?, mesh, clip, request)?
        }
        ["sample", src, clip, request] => {
            let options =
                serde_json::from_slice(&job(request)?).map_err(|e| e.to_string())?;
            json!(measure::sample(
                &source(input, src)?,
                clip,
                &options,
                true
            )?)
        }
        ["playback", src, mesh, clip, fps, options @ .., out] => {
            let (eval,options)=attributes::Evaluation::flags(options,true)?;
            let a=eval.asset(input,src,mesh)?;
            let fps = number(fps)?;
            let (view, size) = match options.as_slice() {
                [] => ("three-quarter", 256),
                [view, pixels] => (*view, number(pixels)?),
                _ => {
                    return Err("expected playback SOURCE MESH CLIP FPS [VIEW SIZE] [--morphs JSON] [--attach JSON] OUT.png".into())
                }
            };
            let preview = playback::Preview::new(fps, view, size)?;
            let dir = folder(input, src)?;
            let frames = jolteon_io::publish_with(output, Path::new(out), overwrite, |file| {
                playback::render(&a, mesh, clip, preview, &dir, file, &mut warnings)
                    .map_err(std::io::Error::other)
            })
            .map_err(|e| e.to_string())?;
            json!({"clip":clip,"frames":frames,"fps":fps,"looping":a.looping.contains(*clip)})
        }
        ["rig", src] => json!(source(input, src)?.bones),
        ["clip", src, name] => json!(source(input, src)?
            .clips
            .get(*name)
            .ok_or("unknown clip")?),
        ["exchange-preview",src,out] => {
            let data=exchange::preview(input,Path::new(src),&mut warnings)?;
            write(out,&data)?;
            json!({"output":out,"bytes":data.len()})
        }
        ["import", src, out] => {
            let name = Path::new(src)
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or("invalid filename")?;
            let a = exchange::import(
                &read(input, src)?,
                &folder(input, src)?,
                name,
                Path::new(src).extension().and_then(|v|v.to_str()).unwrap_or(""),
                &mut warnings,
            )?;
            if Path::new(src).extension().is_some_and(|e|e.eq_ignore_ascii_case("fbx")) {
                use base64::{Engine,engine::general_purpose::STANDARD};
                for (key,b64) in &a.images {
                    if !key.starts_with("fbx_media_"){continue;}
                    let data=STANDARD.decode(b64).map_err(|e|e.to_string())?;
                    let digest=data.iter().fold(14695981039346656037u64,|h,b|(h^u64::from(*b)).wrapping_mul(1099511628211));
                    let suffix=Path::new(key).extension().and_then(|v|v.to_str()).unwrap_or("bin");
                    let file=Path::new(out).with_file_name(format!("media_{digest:016x}.{suffix}"));
                    match publish(output,&file,&data,false) {
                        Ok(())=>{},
                        Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists && output.read(&file).is_ok_and(|v|v==data)=>{},
                        Err(e)=>return Err(format!("{}: {e}",file.display())),
                    }
                    warnings.push(json!({"code":"extracted_embedded_media","binding":key,"output":file}));
                }
            }
            save(out, &a)?;
            info(&a)
        }
        ["inspect", src] => info(&source(input, src)?),
        ["edit", src, name, ops, out] => {
            let mut a = source(input, src)?;
            let ops = serde_json::from_slice(&job(ops)?).map_err(|e| e.to_string())?;
            let changes = edit::apply_scoped(&mut a,name,ops,Some(input))?;
            let dir = folder(input, src)?;
            for mat in &a.materials {
                for binding in mat.textures.values() {
                    if a.images.contains_key(&binding.path) {
                        continue;
                    }
                    match dir.read(&binding.path) {
                        Ok(bytes) => {
                            use base64::{engine::general_purpose::STANDARD, Engine};
                            a.images
                                .insert(binding.path.clone(), STANDARD.encode(bytes));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            warnings.push(json!({"code":"unreadable_texture","slot":mat.name,"texture":binding.path}));
                        }
                        Err(e) => return Err(format!("{} / {}: {e}", mat.name, binding.path)),
                    }
                }
            }
            save(out, &a)?;
            let mut report = info(&a);
            if !changes.is_empty() {
                report["changes"] = json!(changes);
            }
            report
        }
        ["export-lods", src, base, out] => {
            let a = source(input, src)?;
            write(out, &fbx::export(&a, base).map_err(|e| e.to_string())?)?;
            for m in &a.materials {
                if !m.textures.is_empty() {
                    warnings.push(json!({"code":"pbr_bindings_in_glb","slot":m.name}));
                }
            }
            info(&a)
        }
        ["export-mesh", src, name, out] => {
            let mut a = source(input, src)?;
            a.meshes = vec![mesh(&a, name)?.clone()];
            write(out, &glb::export(&a, &folder(input, src)?, &mut warnings)?)?;
            info(&a)
        }
        ["export-rig", src, reference, out] => {
            let asset = source(input, src)?;
            let bytes = rig_export::export(
                &asset,
                &read(input, reference)?,
                &folder(input, reference)?,
                Path::new(reference)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or("invalid reference filename")?,
            )?;
            write(out, &bytes)?;
            info(&asset)
        }
        ["export", src, out] => {
            let a = source(input, src)?;
            write(out, &glb::export(&a, &folder(input, src)?, &mut warnings)?)?;
            info(&a)
        }
        ["pose", src, name, clip, time, flags @ .., out] => {
            let (eval,rest)=attributes::Evaluation::flags(flags,false)?;
            if !rest.is_empty(){return Err("unknown pose options".into());}
            let a = posed(&eval.asset(input,src,name)?, name, clip, number(time)?, true)?;
            write(out, &glb::export(&a, &folder(input, src)?, &mut warnings)?)?;
            info(&a)
        }
        ["lightmap", src, name, ch, res, margin] => {
            let a = source(input, src)?;
            for issue in uv::lightmap(mesh(&a, name)?, number(ch)?, number(res)?, number(margin)?)?
            {
                warnings.push(json!({"code":"lightmap","mesh":name,"channel":number::<usize>(ch)?,"message":issue}));
            }
            info(&a)
        }
        ["layout", src, name, ch, res, out] => {
            let a = source(input, src)?;
            write(
                out,
                &bake::layout(mesh(&a, name)?, number(ch)?, number(res)?)?,
            )?;
            info(&a)
        }
        ["atlas", src, name, spec, out] => {
            let mut asset = audit_source(input, src, true)?;
            let options = serde_json::from_slice(&job(spec)?).map_err(|e| e.to_string())?;
            let resources = folder(input, src)?;
            let images = atlas::apply(&mut asset, name, &resources, options)?;
            if Path::new(out).extension().is_some() {
                save(out, &asset)?;
            } else {
                atlas::package(&mut asset, &images, &resources, output, Path::new(out))?;
            }
            json!({"material_slots":asset.materials.len(),"images":images})
        }
        ["texture", operation, spec, tail @ ..] => {
            let needs_output = *operation != "tile_check";
            if tail.len() != usize::from(needs_output) {
                return Err("texture operation has wrong output arguments".into());
            }
            let options = serde_json::from_slice(&job(spec)?).map_err(|e| e.to_string())?;
            let (report, bytes) = texture::command(input, operation, options)?;
            if let Some(bytes) = bytes {
                write(tail[0], &bytes)?;
            }
            report
        }
        ["mask", color, mask, out] => {
            let (w, h, mut pixels) =
                jolteon_cpu::loaders::decode_image_rgba(&read(input, color)?)?;
            let (mw, mh, alpha) = jolteon_cpu::loaders::decode_image_rgba(&read(input, mask)?)?;
            if (mw, mh) != (w, h) {
                return Err("mask and color dimensions differ".into());
            }
            for (p, m) in pixels
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(alpha.as_chunks::<4>().0.iter())
            {
                p[3] = m[0]
            }
            write(out, &jolteon_cpu::encode::encode_png_rgba(w, h, &pixels))?;
            json!({"width":w,"height":h})
        }
        ["bake", src, low, detail, high, ch, res, pad, dist, mode, tail @ ..] => {
            let (samples,out) = match tail {
                [out] => (1,*out),
                ["--samples",n,out] => (number(n)?,*out),
                _ => return Err("expected [--samples N] OUT.png".into()),
            };
            let a = audit_source(input, src, true)?;
            let b = audit_source(input, detail, true)?;
            let (pixels, misses, hits) = bake::bake(
                mesh(&a, low)?,
                mesh(&b, high)?,
                &b, &folder(input,detail)?, samples,
                number(ch)?,
                number(res)?,
                number(pad)?,
                number(dist)?,
                mode,
            )?;
            if misses > 0 {
                warnings.push(json!({"code":"projection_misses","samples":misses}));
            }
            write(out, &pixels)?;
            let mut report=info(&a);
            report["projection"]=json!({"samples_hit":hits,"samples_missed":misses});
            report
        }
        ["checker",src,name,"color",ch,out] => {
            let a=source(input,src)?;
            write(out,&projection::color_checker(mesh(&a,name)?,number(ch)?)?)?;
            info(&a)
        }
        ["checker", src, name, ch, out] => {
            use base64::{engine::general_purpose::STANDARD, Engine};
            let mut a = source(input, src)?;
            let mut m = mesh(&a, name)?.clone();
            let ch: usize = number(ch)?;
            if ch >= m.channels() {
                return Err("unknown checker channel".into());
            }
            for f in m.faces.values_mut() {
                f.uv = vec![f.uv[ch].clone()];
            }
            let data: Vec<u8> = (0..64)
                .flat_map(|i| {
                    if (i / 8 + i % 8) % 2 == 0 {
                        [240, 240, 240, 255]
                    } else {
                        [40, 70, 100, 255]
                    }
                })
                .collect();
            a.images.insert(
                "checker".into(),
                STANDARD.encode(jolteon_cpu::encode::encode_png_rgba(8, 8, &data)),
            );
            for mat in &mut a.materials {
                mat.textures.clear();
                mat.color = [1.; 4];
                mat.textures.insert(
                    "color".into(),
                    Binding {
                        path: "checker".into(),
                        channel: 0,
                    },
                );
            }
            a.meshes = vec![m];
            write(
                out,
                &sheet(&a, &folder(input, src)?, 0, false, &mut warnings)?,
            )?;
            info(&a)
        }
        ["icon", src, options @ .., out] => {
            let (eval,rest)=attributes::Evaluation::flags(options,false)?;
            let options = icon::Options::parse(&rest)?;
            if !out.to_ascii_lowercase().ends_with(".png") {
                return Err("icon output must be a PNG".into());
            }
            let png = icon::render(input, src, &options, &eval.morphs, &mut warnings)?;
            write(out, &png)?;
            json!({"source":src,"output":out,"view":options.view,"size":options.size,
                   "azimuth_deg":options.azimuth,"elevation_deg":options.elevation,"roll_deg":options.roll})
        }
        ["review", src, lod, hulls, out] => {
            let a = source(input, src)?;
            write(
                out,
                &sheet(
                    &a,
                    &folder(input, src)?,
                    number(lod)?,
                    number(hulls)?,
                    &mut warnings,
                )?,
            )?;
            info(&a)
        }
        ["fit-wear", body, body_mesh, piece, spec, out] => {
            let (eval,spec)=attributes::Evaluation::from_options::<wear::FitSpec>(&job(spec)?,false)?;
            let mut guides = std::collections::BTreeMap::new();
            for copy in &spec.copies {
                if let wear::Placement::Guide { mesh, .. } = copy {
                    guides.insert(mesh.clone(), source(input, mesh)?);
                }
            }
            let (asset, report) =
                wear::fit(&eval.asset(input,body,body_mesh)?, body_mesh, &attributes::evaluated_piece(source(input,piece)?, &eval.morphs)?, &guides, &spec)?;
            save(out, &asset)?;
            json!({"info":info(&asset),"fit":report})
        }
        ["wear-regions", body, body_mesh, spec, out] => {
            let spec: std::collections::BTreeMap<String, Vec<String>> =
                serde_json::from_slice(&job(spec)?).map_err(|e| e.to_string())?;
            let regions = wear::regions(&source(input, body)?, body_mesh, &spec)?;
            write(out, &serde_json::to_vec(&regions).map_err(|e| e.to_string())?)?;
            json!(regions.as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_array().map_or(0, Vec::len))).collect::<std::collections::BTreeMap<_, _>>()))
        }
        ["coverage", body, body_mesh, spec, out] => {
            let (eval,spec)=attributes::Evaluation::from_options::<wear::CoverageSpec>(&job(spec)?,true)?;
            let mut pieces = spec.pieces.iter().map(|p| attributes::evaluated_piece(source(input,p)?,&eval.morphs)).collect::<Result<Vec<_>>>()?;
            let mut subject=eval.asset(input,body,body_mesh)?;
            if !eval.attach.is_empty(){
                let original=source(input,body)?;
                let ids=&mesh(&original,body_mesh)?.faces;
                let mut mounted=subject.clone();
                mounted.meshes.retain(|m|m.name==*body_mesh);
                mounted.meshes[0].faces.retain(|id,_|!ids.contains_key(id));
                subject.meshes.iter_mut().find(|m|m.name==*body_mesh).unwrap().faces.retain(|id,_|ids.contains_key(id));
                pieces.push(mounted);
            }
            let report = wear::coverage(&subject, body_mesh, &pieces, &spec)?;
            write(out, &serde_json::to_vec(&report).map_err(|e| e.to_string())?)?;
            json!(report["poses"])
        }
        _ => return Err(USAGE.into()),
    };
    Ok(json!({"tool":version(),"asset":result,"warnings":warnings}))
}
