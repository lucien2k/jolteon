#!/usr/bin/env python3
"""Download strictly CC0-1.0 3D models & scenes discovered via Exa search into bench/cc0_assets/."""
import json
import os
import sys
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "cc0_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UA = "JolteonBench/0.1 (CC0 benchmark suite)"

# Strictly CC0-1.0 Universal direct assets found via Exa
DIRECT_ASSETS = [
    (
        "WaterBottle.glb",
        "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/WaterBottle/glTF-Binary/WaterBottle.glb",
        "CC0-1.0 (Microsoft / Khronos glTF-Sample-Assets)",
    ),
    (
        "Lantern.glb",
        "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Lantern/glTF-Binary/Lantern.glb",
        "CC0-1.0 (Microsoft / Khronos glTF-Sample-Assets)",
    ),
    (
        "SheenChair.glb",
        "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/SheenChair/glTF-Binary/SheenChair.glb",
        "CC0-1.0 (Wayfair / Khronos glTF-Sample-Assets)",
    ),
    (
        "ToyCar.glb",
        "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/ToyCar/glTF-Binary/ToyCar.glb",
        "CC0-1.0 (Guido Odendahl & Eric Chadwick / Khronos)",
    ),
    (
        "AntiqueCamera.glb",
        "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/AntiqueCamera/glTF-Binary/AntiqueCamera.glb",
        "CC0-1.0 (UX3D / Khronos glTF-Sample-Assets)",
    ),
    (
        "cube_diorama.blend",
        "https://cdn.extensions.blender.org/asset-libraries/cube-diorama/cube_diorama.blend",
        "CC0-1.0 (Blender Studio)",
    ),
    (
        "BMW27_2.blend.zip",
        "https://download.blender.org/demo/test/BMW27_2.blend.zip",
        "CC0-1.0 (Mike Pan / Blender Foundation Cycles Benchmark)",
    ),
]


def download(url: str, dst: Path) -> int:
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"  [cached] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst.stat().st_size
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dst.write_bytes(data)
    print(f"  [ok]     {dst.name} ({len(data) / 1e6:.2f} MB)")
    return len(data)


def fetch_research_scenes():
    """Fetch CC0 research scene .glb releases from ErfanMo77/gltf-research-scenes (CC0-1.0 scenes only)."""
    api_url = "https://api.github.com/repos/ErfanMo77/gltf-research-scenes/releases/latest"
    req = urllib.request.Request(api_url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            rel = json.loads(resp.read())
    except Exception as e:
        print(f"  [warn] research scenes release check failed: {e}")
        return []

    wanted = {
        "cornell-box_core.glb": "CC0-1.0 (Cornell Box / gltf-research-scenes)",
        "cornell-box_extended.glb": "CC0-1.0 (Cornell Box / gltf-research-scenes)",
        "cornell-box.glb": "CC0-1.0 (Cornell Box / gltf-research-scenes)",
        "teapot_core.glb": "CC0-1.0 (Utah Teapot / gltf-research-scenes)",
        "teapot.glb": "CC0-1.0 (Utah Teapot / gltf-research-scenes)",
        "lamp_core.glb": "CC0-1.0 (Desk Lamp / gltf-research-scenes)",
        "bmw-m6_core.glb": "CC0-1.0 (BMW M6 / gltf-research-scenes)",
        "classroom2.glb": "CC0-1.0 (Blender Classroom / Christophe Seux)",
    }
    found = []
    assets = rel.get("assets", [])
    print(f"  [info] gltf-research-scenes latest release has {len(assets)} assets")
    for a in assets:
        name = a.get("name", "")
        size = a.get("size", 0)
        url = a.get("browser_download_url", "")
        if name in wanted and size < 35_000_000:
            try:
                download(url, OUT_DIR / name)
                found.append((name, wanted[name]))
            except Exception as e:
                print(f"  [warn] failed {name}: {e}")
    return found


def fetch_polyhaven_model(slug: str, label: str):
    """Fetch 1k GLTF/GLB or check available GLB from Poly Haven CC0 API."""
    url = f"https://api.polyhaven.com/files/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        # Poly Haven models expose gltf -> 1k -> gltf (with include files) or blend
        gltf_1k = data.get("gltf", {}).get("1k", {}).get("gltf")
        if gltf_1k and gltf_1k.get("url"):
            sub = OUT_DIR / f"ph_{slug}"
            sub.mkdir(exist_ok=True)
            main_url = gltf_1k["url"]
            main_name = main_url.rsplit("/", 1)[-1]
            download(main_url, sub / main_name)
            for rel_path, info in gltf_1k.get("include", {}).items():
                dst = sub / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                download(info["url"], dst)
            return (f"ph_{slug}/{main_name}", f"CC0-1.0 (Poly Haven: {label})")
    except Exception as e:
        print(f"  [warn] polyhaven {slug}: {e}")
    return None


def main():
    manifest = []
    print("=== Downloading CC0-1.0 Benchmark Assets ===")
    for name, url, lic in DIRECT_ASSETS:
        try:
            dst = OUT_DIR / name
            download(url, dst)
            if name.endswith(".zip"):
                import zipfile
                with zipfile.ZipFile(dst) as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".blend") and not member.startswith("__MACOSX"):
                            out_b = OUT_DIR / Path(member).name
                            if not out_b.exists():
                                out_b.write_bytes(zf.read(member))
                            print(f"  [unzip]  {out_b.name} ({out_b.stat().st_size / 1e6:.2f} MB)")
                            manifest.append({"file": out_b.name, "license": lic, "url": url})
            else:
                manifest.append({"file": name, "license": lic, "url": url})
        except Exception as e:
            print(f"  [err]  {name}: {e}")

    for name, lic in fetch_research_scenes():
        manifest.append({"file": name, "license": lic, "url": "https://github.com/ErfanMo77/gltf-research-scenes"})

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Done: {len(manifest)} CC0 assets ready in {OUT_DIR} ===")


if __name__ == "__main__":
    main()
