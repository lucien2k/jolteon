#!/usr/bin/env python3
"""Download Khronos glTF-Sample-Assets Sponza (.gltf + .bin + textures) and pack into a clean PNG-embedded Sponza.glb."""
import concurrent.futures
import json
import os
import struct
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "cc0_assets"
RAW = ROOT / "sponza_raw"
RAW.mkdir(parents=True, exist_ok=True)
BASE = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF"
UA = "JolteonBench/0.1"


def fetch(rel: str) -> Path:
    dst = RAW / rel
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{BASE}/{rel}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())
    return dst


def main():
    print("Downloading Sponza.gltf & Sponza.bin...")
    gltf_path = fetch("Sponza.gltf")
    gltf = json.loads(gltf_path.read_text())
    uris = [b["uri"] for b in gltf.get("buffers", []) if "uri" in b]
    uris += [img["uri"] for img in gltf.get("images", []) if "uri" in img]
    uris = list(dict.fromkeys(uris))
    print(f"Downloading {len(uris)} Sponza resources in parallel...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(fetch, uris))

    # Convert any .jpg textures to compact 512px PNG using macOS `sips` so Jolteon (pure-Rust PNG) & Blender load identical maps!
    png_dir = RAW / "png_512"
    png_dir.mkdir(exist_ok=True)
    bin_bytes = bytearray((RAW / gltf["buffers"][0]["uri"]).read_bytes())

    # Pad to 4-byte boundary
    while len(bin_bytes) % 4 != 0:
        bin_bytes.append(0)

    bvs = gltf.setdefault("bufferViews", [])
    for img in gltf.get("images", []):
        uri = img.pop("uri", None)
        if not uri:
            continue
        src = RAW / uri
        out_png = png_dir / (Path(uri).stem + ".png")
        if not out_png.exists():
            # Resize to max 512px PNG via macOS sips (fast, built-in, zero deps)
            subprocess.run(
                ["sips", "-s", "format", "png", "-Z", "512", str(src), "--out", str(out_png)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        pdata = out_png.read_bytes()
        offset = len(bin_bytes)
        bin_bytes.extend(pdata)
        while len(bin_bytes) % 4 != 0:
            bin_bytes.append(0)
        bv_idx = len(bvs)
        bvs.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(pdata),
        })
        img["bufferView"] = bv_idx
        img["mimeType"] = "image/png"

    gltf["buffers"] = [{"byteLength": len(bin_bytes)}]

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out_glb = ROOT / "Sponza.glb"
    with out_glb.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        f.write(bin_bytes)

    print(f"Packed {out_glb} ({out_glb.stat().st_size / 1e6:.2f} MB) with {len(gltf.get('images', []))} embedded 512px PNG textures!")


if __name__ == "__main__":
    main()
