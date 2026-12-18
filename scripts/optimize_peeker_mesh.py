#!/usr/bin/env python3
"""
Optimizes the 82.1 MB (4.99M triangles) Tripo3D peeking character from GitHub tag v1.0
into a compact, smooth-shaded, 3-part mesh (~22k triangles, ~140 KB compressed) saved as
assets/peeker_optimized.npz so build_web_bundle.py embeds it cleanly into single-file index.html.
"""
from __future__ import annotations

import argparse
import gzip
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np


def compile_simplifier(cpp_path: Path, bin_path: Path) -> None:
    if bin_path.exists() and bin_path.stat().st_mtime >= cpp_path.stat().st_mtime:
        return
    print(f"Compiling {cpp_path.name} -> {bin_path.name}...")
    subprocess.run(["g++", "-O3", "-march=native", str(cpp_path), "-o", str(bin_path)], check=True)


def load_group_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    nv, nt = struct.unpack_from("<II", raw, 0)
    verts = np.frombuffer(raw, dtype=np.float32, count=nv * 3, offset=8).reshape(nv, 3).copy()
    tris = np.frombuffer(raw, dtype=np.uint32, count=nt * 3, offset=8 + nv * 12).reshape(nt, 3).copy()
    return verts, tris


def render_shaded_preview(groups: dict[str, tuple[np.ndarray, np.ndarray]], out_jpg: Path) -> None:
    """Fast software raster preview of the optimized 3-group peeker mesh with smooth vertex normals."""
    W, H = 700, 640
    zbuf = np.full((H, W), -1e30, dtype=np.float32)
    img = np.full((H, W, 3), (26, 20, 14), dtype=np.uint8)  # dark navy BG (BGR)

    colors_bgr = {
        "body": np.array([220, 230, 237], dtype=np.float32),    # warm matte cream (#ede6dc)
        "qmarks": np.array([24, 197, 245], dtype=np.float32),   # vibrant gold (#f5c518)
        "sweat": np.array([248, 189, 56], dtype=np.float32),    # bright cyan (#38bdf8)
    }

    # Combine bbox
    all_v = np.vstack([v for v, _ in groups.values()])
    mn, mx = all_v.min(axis=0), all_v.max(axis=0)
    cx = (mn[0] + mx[0]) * 0.5
    cy = (mn[1] + mx[1]) * 0.5
    scale = min(W, H) * 0.82 / max(mx[0] - mn[0], mx[1] - mn[1])

    L1 = np.array([-0.38, 0.52, 0.76], dtype=np.float32)
    L1 /= np.linalg.norm(L1)
    L2 = np.array([0.55, -0.25, 0.79], dtype=np.float32)
    L2 /= np.linalg.norm(L2)

    for gname, (verts, tris) in groups.items():
        # Smooth vertex normals
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts)
        for k in range(3):
            np.add.at(vn, tris[:, k], fn)
        nlen = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(nlen, 1e-8))
        # Per-triangle average normal for crisp fast preview
        tn = vn[tris[:, 0]] + vn[tris[:, 1]] + vn[tris[:, 2]]
        tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-8)

        # Backface cull slightly
        vis = tn[:, 2] > -0.25
        t_vis = tris[vis]
        tn_vis = tn[vis]
        # Painter's sort back-to-front by centroid Z
        cz = verts[t_vis, 2].mean(axis=1)
        order = np.argsort(cz)
        t_vis = t_vis[order]
        tn_vis = tn_vis[order]

        px = ((verts[:, 0] - cx) * scale + W * 0.5).astype(np.int32)
        py = (H * 0.5 - (verts[:, 1] - cy) * scale).astype(np.int32)

        base_c = colors_bgr[gname]
        diff = np.clip(0.24 + 0.62 * np.maximum(0.0, tn_vis @ L1) + 0.24 * np.maximum(0.0, tn_vis @ L2), 0.15, 1.08)
        for i in range(len(t_vis)):
            a, b, c = t_vis[i]
            pts = np.array([[px[a], py[a]], [px[b], py[b]], [px[c], py[c]]], dtype=np.int32)
            col = tuple(int(np.clip(v, 0, 255)) for v in (base_c * diff[i]))
            cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA)

    # Draw Y=0 screen bottom grip line in bright orange!
    y0_px = int(round(H * 0.5 - (0.0 - cy) * scale))
    if 0 <= y0_px < H:
        cv2.line(img, (0, y0_px), (W, y0_px), (22, 115, 249), 2)
        cv2.putText(img, "Y = 0 (borda inferior da tela)", (14, y0_px - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 180, 255), 1, cv2.LINE_AA)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"Saved preview {out_jpg}")


def compute_vertex_cavity_ao(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Computes multi-scale per-vertex cavity/crevice ambient occlusion (uint8 in [70..255])
    using signed Laplacian curvature along vertex normals so sculpted eyes, eyebrows,
    forehead wrinkles, beard hair, shirt collar, and curled fingers stay ultra-crisp!
    """
    nv = len(verts)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    # Build symmetric adjacency sums for fast multi-ring smoothing
    e0 = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    e1 = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    src = np.concatenate([e0, e1])
    dst = np.concatenate([e1, e0])
    deg = np.zeros(nv, dtype=np.float64)
    np.add.at(deg, src, 1.0)
    inv_deg = 1.0 / np.maximum(deg, 1.0)

    def smooth_pos(p: np.ndarray, iters: int) -> np.ndarray:
        cur = p.astype(np.float64).copy()
        for _ in range(iters):
            acc = np.zeros_like(cur)
            np.add.at(acc, src, cur[dst])
            cur = acc * inv_deg[:, None]
        return cur

    # Fine crease cavities (eyes, pupils, fingers, beard lines) + medium relief cavities (collar, nose, cheeks)
    s_fine = smooth_pos(verts, 2)
    s_med = smooth_pos(verts, 7)
    # Positive = ridge/convex, Negative = groove/concave cavity!
    c_fine = np.einsum("ij,ij->i", verts - s_fine, vn)
    c_med = np.einsum("ij,ij->i", verts - s_med, vn)

    # Map concave grooves strongly dark, gentle brightening on ridges
    ao = 0.88 + np.clip(c_fine * 0.42, -0.52, 0.12) + np.clip(c_med * 0.16, -0.28, 0.10)
    # Slight smooth vertical shading gradient (subtle anchor shadow right along bottom edge)
    y_norm = np.clip((verts[:, 1] + 5.0) / 135.0, 0.0, 1.0)
    ao *= (0.90 + 0.10 * y_norm)
    ao = np.clip(ao, 0.24, 1.0)
    return np.round(ao * 255.0).astype(np.uint8)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Optimize peeking 3D character mesh for web embedding.")
    parser.add_argument("--input", type=Path, default=repo / "assets" / "peeker_raw.3mf")
    parser.add_argument("--output", type=Path, default=repo / "assets" / "peeker_optimized.npz")
    parser.add_argument("--body-tris", type=int, default=20000)
    parser.add_argument("--qmarks-tris", type=int, default=2200)
    parser.add_argument("--sweat-tris", type=int, default=360)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    cpp_path = repo / "scripts" / "qem_simplify.cpp"
    bin_path = repo / "scripts" / "qem_simplify"
    compile_simplifier(cpp_path, bin_path)

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        xml_path = tmp / "3dmodel.model"
        print(f"Extracting 3D/3dmodel.model from {args.input}...")
        with zipfile.ZipFile(args.input) as zf:
            with zf.open("3D/3dmodel.model") as src, open(xml_path, "wb") as dst:
                while chunk := src.read(4 * 1024 * 1024):
                    dst.write(chunk)

        print("Running C++ QEM simplification...")
        subprocess.run(
            [str(bin_path), str(xml_path), str(tmp),
             str(args.body_tris), str(args.qmarks_tris), str(args.sweat_tris)],
            check=True,
        )

        groups = {}
        payload_dict = {}
        total_v = 0
        total_t = 0
        for gname in ("body", "qmarks", "sweat"):
            v, t = load_group_bin(tmp / f"peeker_{gname}.bin")
            assert len(v) < 65535, f"{gname} has {len(v)} verts (>65535)"
            t16 = t.astype(np.uint16)
            groups[gname] = (v, t16)
            payload_dict[f"{gname}_verts"] = v
            payload_dict[f"{gname}_tris"] = t16
            if gname == "body":
                ao_u8 = compute_vertex_cavity_ao(v, t16)
                payload_dict["body_ao"] = ao_u8
                print(f"  body AO: min={ao_u8.min()} med={int(np.median(ao_u8))} max={ao_u8.max()}")
            total_v += len(v)
            total_t += len(t16)
            mn, mx = v.min(axis=0), v.max(axis=0)
            print(f"  {gname:7s}: {len(v):6,d} verts, {len(t16):6,d} tris | "
                  f"X=[{mn[0]:6.1f},{mx[0]:6.1f}] Y=[{mn[1]:5.1f},{mx[1]:5.1f}] Z=[{mn[2]:5.1f},{mx[2]:5.1f}]")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **payload_dict)

        qbuf = bytearray()
        for gname in ("body", "qmarks", "sweat"):
            v, t16 = groups[gname]
            qbuf.extend(np.round(v * 64.0).astype(np.int16).tobytes())
            qbuf.extend(t16.tobytes())
        qbuf.extend(payload_dict["body_ao"].tobytes())
        gz_len = len(gzip.compress(bytes(qbuf), compresslevel=9))
        print(f"\nSaved {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")
        print(f"Total: {total_v:,} verts | {total_t:,} tris | Estimated web gzip payload: {gz_len / 1024:.1f} KB (Base64: {gz_len * 4 / 3 / 1024:.1f} KB)")
        print(f"Done in {time.time() - t0:.1f}s!")

        if args.preview:
            render_shaded_preview(groups, args.preview)


if __name__ == "__main__":
    main()
