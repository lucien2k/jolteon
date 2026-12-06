//! Jolteon scene and native asset authoring over stdio MCP.

use serde_json::Value;
use jolteon_dsl::Session;
use std::path::Path;
use std::io::{self, BufRead, Write};

/// Keep the full asset command reference behind on-demand help.
const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Run Jolteon-Pipe v0.1 scene/lighting/render script (Z-up meters; strict rolls back failed 9-invariant oracle checks). Sources: import(path relative to the input root,as=), box/sphere/cyl/torus/plane, studio_cyclorama. Pipe(|): mat(name,base=,metallic=,rough=,aniso=,ior=,trans=,coat=,fuzz=,irid=,emission=), place/ground/move/rot/scale, shadow_catcher, hero. Lights/Env: env(studio_soft|studio_3point|product_dark_rim|arch_overcast|clear_day_sky|golden_hour_sky|sky,ev=,rot=), area_light/sun_light/point_light|aim(target,az=,el=,dist=), clear_lights. Cam/Render: camera(fov=,lens=,fstop=,focus=,shift=)|frame(hero,fill=,az=,el=), render(engine=realtime|fast|pt,res=,spp=,taa=,csm=,fxaa=,rt_scale=,sharpen=,tone=agx|agx_punchy|pbr_neutral|aces,denoise=atrous|fast|off,ev=,bloom=,ssr=,ssilvb=,transparent=,include_hulls=,lod=,strict=).","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"load_path":{"type":"string","description":"Optional .glb/.obj/.stl/.usda/.blend to load first, relative to the server input root (auto-hides Hullyeah UCX_* hulls)."},"strict":{"type":"boolean","default":true}},"required":["code"]}},{"name":"inspect","description":"Return ~95-token photometric & spatial summary (exposure, visibility, occluders, light shares, FPS, 9-invariant status) + optional (u,v) ray probe.","inputSchema":{"type":"object","properties":{"probe_u":{"type":"number"},"probe_v":{"type":"number"}}}},{"name":"tx","description":"O(1) CoW scene state control: checkpoint, rollback, undo, or reset.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export rendered .png, linear multi-AOV+Cryptomatte .exr, or 1-call contact sheet (turn6|4view).","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Relative to the server output root. An existing file is kept unless the host enables overwrite."},"sheet":{"type":"string","enum":["none","turn6","4view"],"default":"none"}},"required":["path"]}},{"name":"asset","description":"Native icons, animation, rigs, wearables, meshes, UVs, baking and export. Use command \"help\" for signatures. Pass CLI arguments as separate strings relative to host roots.","inputSchema":{"type":"object","properties":{"command":{"type":"string"},"args":{"type":"array","items":{"type":"string"}},"jobs":{"type":"object","description":"Optional inline JSON documents keyed by job or spec filename."}},"required":["command"],"additionalProperties":false}}]}"#;

fn main() -> io::Result<()> {
    let root = |key| {
        let path = std::env::var_os(key).unwrap_or_else(|| ".".into());
        jolteon_io::open_root(Path::new(&path))
    };
    let output = root("JOLTEON_OUTPUT_ROOT")?;
    let overwrite = std::env::var_os("JOLTEON_OVERWRITE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = Session::new();
    session.input_root = Some(std::sync::Arc::new(root("JOLTEON_INPUT_ROOT")?));

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else { continue };
        let Some(id) = req.get("id") else { continue };
        let id_str = id;
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => format!(
                r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"jolteon-mcp","version":"0.1.0"}}}}}}"#
            ),
            "tools/list" => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"result":{TOOLS_LIST_JSON}}}"#),
            "tools/call" => {
                let params = req.get("params");
                let name = params.and_then(|p| p.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                let (text, is_err) = handle_tool(&mut session, name, args, &output, overwrite);
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"content":[{{"type":"text","text":{}}}],"isError":{is_err}}}}}"#,
                    Value::String(text)
                )
            }
            _ => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"error":{{"code":-32601,"message":"method not found"}}}}"#),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
    Ok(())
}

fn handle_tool(session: &mut Session, name: &str, args: Option<&Value>, output: &jolteon_io::Dir, overwrite: bool) -> (String, bool) {
    match name {
        "asset" => match asset_call(session, args, output, overwrite) {
            Ok(report) => (report, false),
            Err(error) => (error, true),
        },
        "eval" => {
            if let Some(lp) = args.and_then(|a| a.get("load_path")).and_then(|v| v.as_str()) {
                let p = std::path::Path::new(lp);
                let alias = p.file_stem().and_then(|s| s.to_str()).unwrap_or("hero");
                if let Err(e) = session.load_path(alias, p) {
                    return (format!("load_path failed: {e}{}", outside_root_hint(p, "JOLTEON_INPUT_ROOT")), true);
                }
            }
            let code = args.and_then(|a| a.get("code")).and_then(|v| v.as_str()).unwrap_or("");
            let strict = args.and_then(|a| a.get("strict")).and_then(|v| v.as_bool()).unwrap_or(true);
            let out = session.eval_probe(code, strict);
            (out.summary, !out.ok && strict)
        }
        "inspect" => {
            let probe = match (
                args.and_then(|a| a.get("probe_u")).and_then(|v| v.as_f64().map(|n| n as f32)),
                args.and_then(|a| a.get("probe_v")).and_then(|v| v.as_f64().map(|n| n as f32)),
            ) {
                (Some(u), Some(v)) => Some((u, v)),
                _ => None,
            };
            (session.inspect(probe), false)
        }
        "tx" => {
            let action = args.and_then(|a| a.get("action")).and_then(|v| v.as_str()).unwrap_or("");
            let tag = args.and_then(|a| a.get("tag")).and_then(|v| v.as_str()).unwrap_or("default");
            match action {
                "checkpoint" => { session.checkpoint(tag); (format!("checkpoint '{tag}' saved"), false) }
                "rollback" => match session.rollback(tag) { Ok(()) => (format!("rolled back to '{tag}'"), false), Err(e) => (e, true) },
                "undo" => match session.undo() { Ok(()) => ("undid last op".into(), false), Err(e) => (e, true) },
                "reset" => { session.reset(); ("scene reset".into(), false) }
                _ => (format!("unknown tx action '{action}'"), true),
            }
        }
        "export" => {
            let Some(path) = args.and_then(|a| a.get("path")).and_then(|v| v.as_str()) else {
                return ("missing 'path'".into(), true);
            };
            let sheet = args.and_then(|a| a.get("sheet")).and_then(|v| v.as_str()).unwrap_or("none");
            let lower = path.to_ascii_lowercase();
            let res = jolteon_io::publish_with(output, Path::new(path), overwrite, |file| {
                if !lower.ends_with(".exr") && sheet == "none" {
                    return session.write_png(file).map_err(io::Error::other);
                }
                let bytes = if lower.ends_with(".exr") { session.export_exr() }
                    else { session.export_contact_sheet(sheet).map_err(io::Error::other)? };
                file.write_all(&bytes)?;
                Ok(bytes.len())
            });
            match res {
                Ok(n) => (format!("wrote {n} bytes to {path}"), false),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (
                    format!("export failed: '{path}' already exists; choose a new name (the host can set JOLTEON_OVERWRITE=1 to allow replacement)"),
                    true,
                ),
                Err(e) => (format!("export failed: {e}{}", outside_root_hint(Path::new(path), "JOLTEON_OUTPUT_ROOT")), true),
            }
        }
        other => (format!("unknown tool '{other}'"), true),
    }
}

/// Host roots confine MCP file access; explain refusals of absolute or escaping paths.
fn outside_root_hint(path: &Path, variable: &str) -> String {
    if path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
        format!(" (paths must be relative and stay inside the server root set by {variable}, default: its working directory)")
    } else {
        String::new()
    }
}

fn asset_call(
    session: &Session,
    args: Option<&Value>,
    output: &jolteon_io::Dir,
    overwrite: bool,
) -> Result<String, String> {
    let fields = args.and_then(Value::as_object).ok_or("expected asset arguments")?;
    if fields.keys().any(|key| !matches!(key.as_str(), "command" | "args" | "jobs")) {
        return Err("asset accepts only 'command', 'args' and 'jobs'".into());
    }
    let command = fields.get("command").and_then(Value::as_str).ok_or("expected string 'command'")?;
    let mut argv = vec![command];
    if let Some(values) = fields.get("args") {
        for value in values.as_array().ok_or("expected 'args' to be an array of strings")? {
            argv.push(value.as_str().ok_or("expected each asset argument to be a string")?);
        }
    }
    let jobs = fields.get("jobs")
        .map(|value| value.as_object().ok_or("expected 'jobs' to be an object of JSON documents"))
        .transpose()?;
    if argv.as_slice() == ["help"] {
        return Ok(jolteon_author::USAGE.split_once('\n').unwrap_or_default().1.to_owned());
    }
    let input = session.input_root.as_deref().ok_or("missing server input root")?;
    jolteon_author::run_scoped(input, output, overwrite, &argv, jobs)
        .and_then(|report| if report["asset"]["passed"] == false {Err(report.to_string())} else {Ok(report.to_string())})
        .map_err(|error| {
            if error == jolteon_author::USAGE {
                return "Unknown asset command or wrong arguments. Use command 'help' for signatures.".into();
            }
            error.replace("pass --overwrite to replace it", "the host can set JOLTEON_OVERWRITE=1 to replace it")
        })
}
