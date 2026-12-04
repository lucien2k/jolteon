//! `jolteon-mcp` — `<800`-token 4-tool Model Context Protocol (JSON-RPC 2.0 over stdio) server
//! matching `forma-mcp` and `hullyeah-mcp` conventions: `eval`, `inspect`, `tx`, `export`.

use jolteon_cpu::loaders::{parse_json, JVal};
use jolteon_dsl::Session;
use std::fs;
use std::io::{self, BufRead, Write};

/// Compact 4-tool MCP schema strictly < 800 o200k tokens total.
const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Run Jolteon-Pipe v0.1 scene/lighting/render script (Z-up meters; strict rolls back failed 9-invariant oracle checks). Sources: import(path,as=), box/sphere/cyl/torus/plane, studio_cyclorama. Pipe(|): mat(name,base=,metallic=,rough=,aniso=,ior=,trans=,coat=,fuzz=,irid=,emission=), place/ground/move/rot/scale, shadow_catcher, hero. Lights/Env: env(studio_soft|studio_3point|product_dark_rim|arch_overcast|clear_day_sky|golden_hour_sky|sky,ev=,rot=), area_light/sun_light/point_light|aim(target,az=,el=,dist=), clear_lights. Cam/Render: camera(fov=,lens=,fstop=,focus=,shift=)|frame(hero,fill=,az=,el=), render(engine=realtime|fast|pt,res=,spp=,taa=,csm=,fxaa=,rt_scale=,sharpen=,tone=agx|agx_punchy|pbr_neutral|aces,denoise=atrous|fast|off,ev=,bloom=,ssr=,ssilvb=,transparent=,include_hulls=,lod=,strict=).","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"load_path":{"type":"string","description":"Optional .glb/.obj/.stl/.usda/.blend to load first (auto-hides Hullyeah UCX_* hulls)."},"strict":{"type":"boolean","default":true}},"required":["code"]}},{"name":"inspect","description":"Return ~95-token photometric & spatial summary (exposure, visibility, occluders, light shares, FPS, 9-invariant status) + optional (u,v) ray probe.","inputSchema":{"type":"object","properties":{"probe_u":{"type":"number"},"probe_v":{"type":"number"}}}},{"name":"tx","description":"O(1) CoW scene state control: checkpoint, rollback, undo, or reset.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export rendered .png, linear multi-AOV+Cryptomatte .exr, or 1-call contact sheet (turn6|4view).","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"sheet":{"type":"string","enum":["none","turn6","4view"],"default":"none"}},"required":["path"]}}]}"#;

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = Session::new();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(req) = parse_json(trimmed) else { continue };
        let Some(id) = req.get("id") else { continue };
        let id_str = json_encode_id(id);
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
                let (text, is_err) = handle_tool(&mut session, name, args);
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"content":[{{"type":"text","text":{}}}],"isError":{is_err}}}}}"#,
                    json_escape(&text)
                )
            }
            _ => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"error":{{"code":-32601,"message":"method not found"}}}}"#),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

fn handle_tool(session: &mut Session, name: &str, args: Option<&JVal>) -> (String, bool) {
    match name {
        "eval" => {
            if let Some(lp) = args.and_then(|a| a.get("load_path")).and_then(|v| v.as_str()) {
                let p = std::path::Path::new(lp);
                let alias = p.file_stem().and_then(|s| s.to_str()).unwrap_or("hero");
                if let Err(e) = session.load_path(alias, p) {
                    return (format!("load_path failed: {e}"), true);
                }
            }
            let code = args.and_then(|a| a.get("code")).and_then(|v| v.as_str()).unwrap_or("");
            let strict = args.and_then(|a| a.get("strict")).and_then(|v| v.as_bool()).unwrap_or(true);
            let out = session.eval(code, strict);
            (out.summary, !out.ok && strict)
        }
        "inspect" => {
            let probe = match (
                args.and_then(|a| a.get("probe_u")).and_then(|v| v.as_f32()),
                args.and_then(|a| a.get("probe_v")).and_then(|v| v.as_f32()),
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
            let res: Result<usize, String> = if lower.ends_with(".exr") {
                let b = session.export_exr();
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if sheet != "none" {
                session.export_contact_sheet(sheet).and_then(|b| {
                    let n = b.len();
                    fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
                })
            } else {
                let b = session.export_png();
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            };
            match res {
                Ok(n) => (format!("wrote {n} bytes to {path}"), false),
                Err(e) => (format!("export failed: {e}"), true),
            }
        }
        other => (format!("unknown tool '{other}'"), true),
    }
}

fn json_encode_id(v: &JVal) -> String {
    match v {
        JVal::Num(n) => format!("{}", *n as i64),
        JVal::Str(s) => json_escape(s),
        _ => "null".into(),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
