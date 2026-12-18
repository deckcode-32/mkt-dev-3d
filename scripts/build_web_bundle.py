#!/usr/bin/env python3
"""
Builds a compact, gzip-compressed modular 3D geometry bundle from the validated
"QUEREMOS TOKEN!" plaque segmentation and injects it directly into a single
self-contained index.html file (zero external 3D asset fetches, works offline
and on mobile via CDNs for Three.js + fonts).

Modular groups exported:
- frame_base:       Analytical flat-backed royal blue base + beveled rounded rim
- inner_mask_mesh:  Exact rounded inner recess (144.8 x 194.8 mm, R=8.5 mm) used
                    as a WebGL Stencil Mask so characters NEVER poke outside the
                    frame or reveal a dry cut edge during entrance/parallax/rage.
- letter_0..13:     All 14 individual letters (Q,U,E,R,E,M,O,S + T,O,K,E,N,!)
                    each paired with its Voronoi-assigned black 3D backing.
- coin_0..4:        Each of the 5 AI coins on the plaque individually.
- coin_prefab:      Centered double-sided 3D AI coin mesh for gravity token rain.
- cloud_0, cloud_1: Both 3D cartoon anger steam clouds between Chars 1-2 & 2-3.
- dashes_top, dashes_char: Motion & anger dashes around text/coins/characters.
- char_1..char_4:   All 4 characters cleanly separated along natural shoulder &
                    hair contours, with +16 mm downward skirt extension and
                    +10 mm side extensions (clipped cleanly by the blue rim!),
                    +4 mm hidden overlap behind front neighbors so parallax
                    never opens seams, and separate skin tags so ONLY char_1..3
                    flush slightly red on shake while char_4 stays 100% calm.
"""

from __future__ import annotations

import base64
import gzip
import json
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import manifold3d as m3d
import numpy as np

# Reuse exact perspective rectification, segmentation, and vectorization from build_plaque_3mf.py
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_plaque_3mf as bp  # noqa: E402

# Compact quantization grid: coordinates in [-130, +130] mm mapped to Int16 (precision ~0.004 mm!)
QUANT_SCALE = 250.0  # 1/250 mm = 0.004 mm precision; range +-131.068 mm fits entire plaque + skirts!

# Web-optimized contour simplification (0.11 mm is silky smooth on retina mobile & keeps bundle < 350 KB)
WEB_SIMPLIFY_MM = 0.11

# Base colors matching build_plaque_3mf.py + distinct skin tag for calm Char 4
PART_HEX = {pid: hex_col for pid, _, hex_col, _ in bp.PARTS}


def _seam_x_at_y(poly: List[Tuple[int, int]], h: int) -> np.ndarray:
    """Interpolates a piecewise-linear vertical seam polyline (x, y) for every row y in 0..h-1."""
    pts = sorted(poly, key=lambda p: p[1])
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    return np.interp(np.arange(h, dtype=np.float32), ys, xs)


def _manifold_to_indexed_buffers(solid: m3d.Manifold) -> Tuple[np.ndarray, np.ndarray]:
    """Returns quantized Int16 (N,3) positions and Uint16/Uint32 (M,3) triangle indices."""
    mesh = solid.to_mesh()
    verts = mesh.vert_properties[:, :3].astype(np.float64)
    tris = mesh.tri_verts.astype(np.uint32)
    qverts = np.clip(np.round(verts * QUANT_SCALE), -32767, 32767).astype(np.int16)
    return qverts, tris


def _build_zone_part_solids(
    zone_mask: np.ndarray,
    cls: np.ndarray,
    z_mm: np.ndarray,
    clip_cs: m3d.CrossSection,
    tier_specs: List[Tuple[int, float, int, float]],
    z_offset: float = 0.0,
    z_bottom: float = bp.BASE_Z_MM,
) -> Dict[int, m3d.Manifold]:
    """
    Extrudes strictly disjoint 2D CrossSections for a single modular zone (e.g. one letter,
    one coin, or one character) and returns {part_id: watertight Manifold}.
    """
    z_round = np.round(z_mm, 1)
    fg_sil = (zone_mask > 0).astype(np.uint8)
    if not np.any(fg_sil):
        return {}

    raw_sil_cs = bp.mask_to_cross_section(fg_sil, blur_sigma=0.85, simplify_mm=WEB_SIMPLIFY_MM, min_area_mm2=0.12)
    if raw_sil_cs.is_empty():
        return {}
    fg_sil_cs = m3d.CrossSection.batch_boolean([raw_sil_cs, clip_cs], m3d.OpType.Intersect)
    if fg_sil_cs.is_empty():
        return {}

    occupied = m3d.CrossSection()
    solids_by_pid: Dict[int, List[m3d.Manifold]] = {}

    for (pid, z_val, dil_px, min_area) in tier_specs:
        mask = ((zone_mask > 0) & (cls == pid) & (np.abs(z_round - z_val) < 0.05)).astype(np.uint8)
        if not np.any(mask):
            continue
        if dil_px > 0:
            k = 2 * dil_px + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        cs_raw = bp.mask_to_cross_section(mask, blur_sigma=0.8, simplify_mm=WEB_SIMPLIFY_MM, min_area_mm2=min_area)
        if cs_raw.is_empty():
            continue

        target_clip = fg_sil_cs if dil_px > 0 else clip_cs
        cs_clipped = m3d.CrossSection.batch_boolean([cs_raw, target_clip], m3d.OpType.Intersect)
        cs_final = cs_clipped - occupied if not occupied.is_empty() else cs_clipped
        if cs_final.is_empty() or cs_final.area() < 0.05:
            continue

        occupied = cs_final if occupied.is_empty() else (occupied + cs_final)
        ext_h = max(0.2, round(z_val - z_bottom, 4))
        solid = cs_final.extrude(ext_h).translate([0.0, 0.0, z_bottom + z_offset])
        solids_by_pid.setdefault(pid, []).append(solid)

    out: Dict[int, m3d.Manifold] = {}
    for pid, sols in solids_by_pid.items():
        merged = sols[0] if len(sols) == 1 else m3d.Manifold.batch_boolean(sols, m3d.OpType.Add)
        out[pid] = merged
    return out


def build_double_sided_coin_prefab(coin_solids: Dict[int, m3d.Manifold]) -> Dict[int, m3d.Manifold]:
    """
    Takes one clean plaque AI coin (e.g. top-left coin), centers it at (0, 0, 0),
    and mirrors its raised gold+AI face onto the back so when 3D tokens tumble & spin
    with gravity in the air, BOTH sides show the crisp golden AI coin design!
    """
    # Compute combined XY center of the coin
    all_bbs = [s.bounding_box() for s in coin_solids.values()]
    cx = 0.5 * (min(bb[0] for bb in all_bbs) + max(bb[3] for bb in all_bbs))
    cy = 0.5 * (min(bb[1] for bb in all_bbs) + max(bb[4] for bb in all_bbs))
    # Slightly scale down so flying coins feel punchy (~22 mm diameter)
    sc = 0.85

    out: Dict[int, m3d.Manifold] = {}
    for pid, solid in coin_solids.items():
        # Shift so Z starts at 0.0 (from BASE_Z_MM = 2.4)
        front = solid.translate([-cx, -cy, -bp.BASE_Z_MM]).scale([sc, sc, sc * 0.72])
        # Rotate 180 deg around Y so back face ALSO reads "AI" upright (not mirrored "IA"!)
        back = front.rotate([0.0, 180.0, 0.0])
        merged = m3d.Manifold.batch_boolean([front, back], m3d.OpType.Add)
        out[pid] = merged
    return out


def build_modular_geometry(ref_path: Path, debug_dir: Path | None = None) -> Tuple[dict, bytes]:
    """
    Segments and extrudes all modular 3D scene groups and packs them into
    a compact binary buffer + JSON manifest.
    """
    t0 = time.time()
    print(f"[1/4] Rectifying & segmenting {ref_path}...")
    rect_s = bp.rectify_reference_image(ref_path)
    cls, z_mm, zones = bp.segment_plaque(rect_s)
    H, W = cls.shape

    outer_cs = bp.analytical_rounded_rect_cs(bp.WIDTH_MM, bp.HEIGHT_MM, bp.OUTER_RAD_MM, segs_per_corner=20)
    inner_cs = bp.analytical_rounded_rect_cs(
        bp.WIDTH_MM - 2 * bp.RIM_WIDTH_MM,
        bp.HEIGHT_MM - 2 * bp.RIM_WIDTH_MM,
        bp.INNER_RAD_MM,
        segs_per_corner=20,
    )
    # Generous clip box for extended character skirts (clipped visually at runtime by exact rounded inner stencil!)
    extended_clip_cs = bp.analytical_rounded_rect_cs(bp.WIDTH_MM + 40.0, bp.HEIGHT_MM + 50.0, 2.0, segs_per_corner=4)

    groups_data: List[dict] = []
    bin_chunks: List[bytes] = []
    byte_cursor = 0

    def add_mesh_chunk(qverts: np.ndarray, tris: np.ndarray) -> Tuple[int, int, int, int, int]:
        nonlocal byte_cursor
        n_verts = int(qverts.shape[0])
        n_tris = int(tris.shape[0])
        use_u32 = n_verts > 65535
        idx_arr = tris.astype(np.uint32 if use_u32 else np.uint16)

        v_bytes = qverts.tobytes()
        i_bytes = idx_arr.tobytes()
        v_off = byte_cursor
        bin_chunks.append(v_bytes)
        byte_cursor += len(v_bytes)
        # Align to 4 bytes for Uint32Array / Int16Array views
        pad_v = (4 - (byte_cursor % 4)) % 4
        if pad_v:
            bin_chunks.append(b"\x00" * pad_v)
            byte_cursor += pad_v

        i_off = byte_cursor
        bin_chunks.append(i_bytes)
        byte_cursor += len(i_bytes)
        pad_i = (4 - (byte_cursor % 4)) % 4
        if pad_i:
            bin_chunks.append(b"\x00" * pad_i)
            byte_cursor += pad_i

        return v_off, n_verts, i_off, n_tris, (4 if use_u32 else 2)

    def register_group(
        gid: str,
        kind: str,
        solids_by_pid: Dict[int, m3d.Manifold],
        extra_meta: dict | None = None,
        skin_tag: str | None = None,
    ) -> None:
        parts_list = []
        all_bbs = []
        for pid, solid in solids_by_pid.items():
            if solid.num_tri() == 0:
                continue
            qverts, tris = _manifold_to_indexed_buffers(solid)
            v_off, n_verts, i_off, n_tris, idx_bytes = add_mesh_chunk(qverts, tris)
            bb = solid.bounding_box()
            all_bbs.append(bb)
            role = "normal"
            if skin_tag and pid in (4, 5):
                role = skin_tag
            parts_list.append({
                "pid": int(pid),
                "color": PART_HEX[pid],
                "role": role,
                "vOff": v_off,
                "nVerts": n_verts,
                "iOff": i_off,
                "nTris": n_tris,
                "iBytes": idx_bytes,
            })
        if not parts_list:
            return
        bb_all = [
            round(min(b[0] for b in all_bbs), 2),
            round(min(b[1] for b in all_bbs), 2),
            round(min(b[2] for b in all_bbs), 2),
            round(max(b[3] for b in all_bbs), 2),
            round(max(b[4] for b in all_bbs), 2),
            round(max(b[5] for b in all_bbs), 2),
        ]
        cx = round(0.5 * (bb_all[0] + bb_all[3]), 2)
        cy = round(0.5 * (bb_all[1] + bb_all[4]), 2)
        entry = {
            "id": gid,
            "kind": kind,
            "cx": cx,
            "cy": cy,
            "bb": bb_all,
            "parts": parts_list,
        }
        if extra_meta:
            entry.update(extra_meta)
        groups_data.append(entry)

    # ------------------------------------------------------------------
    # A. Analytical Blue Base + Beveled Rim + Exact Inner Stencil Mask
    # ------------------------------------------------------------------
    print("[2/4] Building analytical blue base/frame & stencil mask...")
    blue_frame = bp.build_beveled_blue_frame(outer_cs, inner_cs)
    register_group("frame_base", "frame", {0: blue_frame})

    # Stencil mask prism sits just in front of the Z=2.40 blue base (Z=2.43) and behind the Z=6.40 raised rim
    # so depthTest:true writes stencil=1 strictly on the visible inner rounded recess even at 3D tilt angles!
    stencil_solid = inner_cs.extrude(0.06).translate([0.0, 0.0, bp.BASE_Z_MM + 0.03])
    register_group("inner_stencil", "stencil", {0: stencil_solid})

    # ------------------------------------------------------------------
    # B. 14 Individual Letters (QUEREMOS + TOKEN!) with Voronoi black backing
    # ------------------------------------------------------------------
    print("[3/4] Splitting 14 letters, 5 coins (+ prefab), steam clouds, dashes & 4 characters...")
    text_m = (zones["comp_text"] == 1)
    txt_white = (text_m & (cls == 2)).astype(np.uint8)
    txt_yellow = (text_m & (cls == 3)).astype(np.uint8)

    letter_seeds: List[Tuple[str, int, float, np.ndarray]] = []  # (row_name, x_sort, cx, mask)

    nw, lw, sw, cw = cv2.connectedComponentsWithStats(txt_white)
    for i in range(1, nw):
        if sw[i, cv2.CC_STAT_AREA] >= 500:
            letter_seeds.append(("QUEREMOS", int(cw[i][0]), float(cw[i][0]), (lw == i).astype(np.uint8)))

    ny, ly, sy, cy = cv2.connectedComponentsWithStats(txt_yellow)
    # Merge the exclamation dot with the exclamation bar (the two rightmost yellow components!)
    y_comps = [(i, float(cy[i][0]), float(cy[i][1]), int(sy[i, cv2.CC_STAT_AREA])) for i in range(1, ny) if sy[i, cv2.CC_STAT_AREA] >= 500]
    y_comps.sort(key=lambda t: t[1])
    # Last two components by X are '!' bar and '!' dot (both x > 1940)
    excl_mask = np.zeros((H, W), dtype=np.uint8)
    excl_xs = []
    for (ci, cx_i, cy_i, area_i) in y_comps:
        if cx_i > 1930:
            excl_mask[ly == ci] = 1
            excl_xs.append(cx_i)
        else:
            letter_seeds.append(("TOKEN", int(cx_i), cx_i, (ly == ci).astype(np.uint8)))
    if np.any(excl_mask):
        mx = float(np.mean(excl_xs))
        letter_seeds.append(("TOKEN", int(mx), mx, excl_mask))

    # Order: QUEREMOS left-to-right (0..7), then TOKEN! left-to-right (8..13)
    letter_seeds.sort(key=lambda t: (0 if t[0] == "QUEREMOS" else 1, t[1]))
    print(f"  Letters extracted: {len(letter_seeds)} (expected 14)")

    # Voronoi partition of black text backing to nearest letter seed (using cv2.distanceTransformWithLabels)
    seed_img = np.ones((H, W), dtype=np.uint8)
    seed_label_map = np.zeros((H, W), dtype=np.int32)
    for idx_l, (_, _, _, lmask) in enumerate(letter_seeds, start=1):
        seed_img[lmask == 1] = 0
        seed_label_map[lmask == 1] = idx_l

    # Tight ROI around text for super-fast Voronoi distance transform
    tys, txs = np.where(text_m)
    ty0, ty1 = max(0, int(tys.min()) - 4), min(H, int(tys.max()) + 5)
    tx0, tx1 = max(0, int(txs.min()) - 4), min(W, int(txs.max()) + 5)
    _, dt_labels = cv2.distanceTransformWithLabels(
        seed_img[ty0:ty1, tx0:tx1], cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # Map pixel label indices back to letter ID (1..14)
    # Build lookup from zero-pixel coordinates in seed_img ROI
    zy, zx = np.where(seed_img[ty0:ty1, tx0:tx1] == 0)
    lut = np.zeros(len(zy) + 1, dtype=np.int32)
    lut[1:] = seed_label_map[ty0:ty1, tx0:tx1][zy, zx]
    voronoi_roi = lut[dt_labels]

    text_tiers = [
        (2, 6.0, 0, 0.15),
        (3, 6.0, 0, 0.15),
        (1, 4.2, 2, 0.15),
    ]
    for idx_l, (row_name, _, _, _) in enumerate(letter_seeds, start=1):
        lzone = np.zeros((H, W), dtype=np.uint8)
        sub_match = (text_m[ty0:ty1, tx0:tx1]) & (voronoi_roi == idx_l)
        lzone[ty0:ty1, tx0:tx1] = sub_match.astype(np.uint8)
        solids = _build_zone_part_solids(lzone, cls, z_mm, inner_cs, text_tiers)
        register_group(
            f"letter_{idx_l - 1}",
            "letter",
            solids,
            extra_meta={"row": row_name, "order": idx_l - 1},
        )

    # ------------------------------------------------------------------
    # C. 5 AI Coins + 1 Centered Double-Sided 3D Coin Prefab
    # ------------------------------------------------------------------
    coin_tiers = [
        (3,  5.2, 0, 0.12),
        (10, 4.6, 0, 0.10),
        (1,  4.0, 2, 0.12),
    ]
    nc_c, lc_c, sc_c, cc_c = cv2.connectedComponentsWithStats(zones["comp_coins"])
    coin_ids = [i for i in range(1, nc_c) if sc_c[i, cv2.CC_STAT_AREA] >= 1000]
    coin_ids.sort(key=lambda i: (cc_c[i][1], cc_c[i][0]))  # top-to-bottom, left-to-right

    prefab_source_solids = None
    for cidx, cid in enumerate(coin_ids):
        cmask = (lc_c == cid).astype(np.uint8)
        solids = _build_zone_part_solids(cmask, cls, z_mm, inner_cs, coin_tiers)
        register_group(f"coin_{cidx}", "coin", solids, extra_meta={"order": cidx})
        # Top-left coin (cidx == 0 or largest area) is the cleanest circular coin for the flying token prefab!
        if cidx == 0 or (prefab_source_solids is None):
            prefab_source_solids = solids
        elif sc_c[cid, cv2.CC_STAT_AREA] == max(sc_c[k, cv2.CC_STAT_AREA] for k in coin_ids):
            prefab_source_solids = solids

    if prefab_source_solids:
        prefab_solids = build_double_sided_coin_prefab(prefab_source_solids)
        register_group("coin_prefab", "prefab", prefab_solids)

    # ------------------------------------------------------------------
    # D. 2 Steam Anger Clouds & Motion Dashes
    # ------------------------------------------------------------------
    # Everything floating white on blue background (cls==2, not text, not chars)
    floating_white = ((cls == 2) & (zones["comp_text"] == 0) & (zones["comp_chars"] == 0) & (zones["comp_coins"] == 0)).astype(np.uint8)
    nf, lf, sf, cf = cv2.connectedComponentsWithStats(floating_white)
    cloud_left = np.zeros((H, W), dtype=np.uint8)
    cloud_right = np.zeros((H, W), dtype=np.uint8)
    dashes_top = np.zeros((H, W), dtype=np.uint8)
    dashes_rage = np.zeros((H, W), dtype=np.uint8)

    for i in range(1, nf):
        area = sf[i, cv2.CC_STAT_AREA]
        if area < 80:
            continue
        cx_f, cy_f = cf[i]
        # Left anger steam cloud (between Char 1 & Char 2): x in [520, 760], y in [1780, 1980]
        if 520 <= cx_f <= 760 and 1760 <= cy_f <= 2000:
            cloud_left[lf == i] = 1
        # Right anger steam cloud (between Char 2 & Char 3): x in [1090, 1360], y in [1680, 1960]
        elif 1090 <= cx_f <= 1360 and 1680 <= cy_f <= 1980:
            cloud_right[lf == i] = 1
        # Motion dashes near characters (above Char 3/4 or below bottom-left coin): y > 1650
        elif cy_f > 1650:
            dashes_rage[lf == i] = 1
        else:
            dashes_top[lf == i] = 1

    cloud_tiers = [(2, 4.4, 0, 0.10)]
    register_group("cloud_0", "cloud", _build_zone_part_solids(cloud_left, cls, z_mm, inner_cs, cloud_tiers), extra_meta={"order": 0})
    register_group("cloud_1", "cloud", _build_zone_part_solids(cloud_right, cls, z_mm, inner_cs, cloud_tiers), extra_meta={"order": 1})
    register_group("dashes_top", "dashes", _build_zone_part_solids(dashes_top, cls, z_mm, inner_cs, cloud_tiers))
    register_group("dashes_rage", "dashes_rage", _build_zone_part_solids(dashes_rage, cls, z_mm, inner_cs, cloud_tiers))

    # ------------------------------------------------------------------
    # E. 4 SEPARATE CHARACTERS with +16mm downward skirt & hidden neighbor overlap!
    # ------------------------------------------------------------------
    # Create padded canvas (+240px = +16mm below bottom, +150px = +10mm on left & right)
    # Wait: keep coordinate mapping identical by shifting only bottom rows inside H_EXT x W_EXT?
    # Even simpler: extend cls_ext & z_ext on a padded (H_EXT, W_EXT) grid or directly in CrossSection!
    # Wait: extending directly on a padded (H_EXT, W_EXT) raster before mask_to_cross_section is
    # 100% EXACT and trivial if we shift y0/x0 offsets! Let's write a tiny clean helper!
    ch_all = (zones["comp_chars"] == 1)

    seam12 = _seam_x_at_y([(675, 1800), (685, 2250), (680, 2480), (655, 2600), (630, 2670), (765, 2735), (875, 2815), (935, H)], H)
    seam23 = _seam_x_at_y([(1220, 1800), (1220, 2250), (1215, 2450), (1255, 2585), (1185, 2690), (1105, 2790), (1040, 2905), (1010, H)], H)
    seam34 = _seam_x_at_y([(1805, 1800), (1795, 2240), (1768, 2400), (1742, 2560), (1712, 2680), (1685, 2800), (1645, H)], H)

    xx = np.arange(W, dtype=np.float32)[None, :]
    m_char1 = (ch_all & (xx <= seam12[:, None])).astype(np.uint8)
    m_char2 = (ch_all & (xx > seam12[:, None]) & (xx <= seam23[:, None])).astype(np.uint8)
    m_char3 = (ch_all & (xx > seam23[:, None]) & (xx <= seam34[:, None])).astype(np.uint8)
    m_char4 = (ch_all & (xx > seam34[:, None])).astype(np.uint8)

    # Save visual debug check of the 4 character masks if requested
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        dbg = np.zeros((H, W, 3), dtype=np.uint8)
        dbg[m_char1 == 1] = (230, 180, 80)
        dbg[m_char2 == 1] = (80, 120, 230)
        dbg[m_char3 == 1] = (80, 220, 130)
        dbg[m_char4 == 1] = (210, 90, 210)
        cv2.imwrite(str(debug_dir / "char_split_debug.jpg"), dbg[1820:3060, 100:2300])

    # Build extended raster helper so each character gets:
    # - +16 mm (240 px) downward skirt from row 3002 (never exposes a dry cut when sliding down or shaking!)
    # - +10 mm (150 px) side extension on outer edges (Char 1 left shirt, Char 4 right hair)
    # - +4 mm (60 px) tucked hidden dark shoulder behind front neighbors (Char 2 behind Char 1 & 3, Char 3 behind Char 4)
    PAD_L = 150
    PAD_R = 150
    PAD_B = 240
    H_E = H + PAD_B
    W_E = W + PAD_L + PAD_R

    def extend_char_arrays(
        cmask: np.ndarray,
        extend_left: bool = False,
        extend_right: bool = False,
        tuck_behind_left_seam: np.ndarray | None = None,
        tuck_behind_right_seam: np.ndarray | None = None,
        tuck_fill_cls: int = 7,
        tuck_fill_z: float = 4.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        em = np.zeros((H_E, W_E), dtype=np.uint8)
        ec = np.zeros((H_E, W_E), dtype=np.uint8)
        ez = np.full((H_E, W_E), bp.BASE_Z_MM, dtype=np.float32)

        em[:H, PAD_L:PAD_L + W] = cmask
        ec[:H, PAD_L:PAD_L + W] = cls
        ez[:H, PAD_L:PAD_L + W] = z_mm

        # Tuck hidden dark shoulder smoothly behind neighboring character in front (only below y=2620)
        if tuck_behind_left_seam is not None:
            for row_y in range(2640, H):
                sx = int(round(tuck_behind_left_seam[row_y])) + PAD_L
                if em[row_y, min(W_E - 1, sx + 4)] == 1:
                    x_start = max(PAD_L, sx - 62)
                    em[row_y, x_start:sx + 2] = 1
                    ec[row_y, x_start:sx + 2] = tuck_fill_cls
                    ez[row_y, x_start:sx + 2] = tuck_fill_z

        if tuck_behind_right_seam is not None:
            for row_y in range(2600, H):
                sx = int(round(tuck_behind_right_seam[row_y])) + PAD_L
                if em[row_y, max(0, sx - 4)] == 1:
                    x_end = min(W_E, sx + 62)
                    em[row_y, sx - 1:x_end] = 1
                    ec[row_y, sx - 1:x_end] = tuck_fill_cls
                    ez[row_y, sx - 1:x_end] = tuck_fill_z

        # Side extension into left/right blue rim (clipped at runtime by exact rounded inner stencil!)
        rim_px = int(round(bp.RIM_WIDTH_MM * bp.PX_PER_MM))  # 114
        if extend_left:
            ref_col = PAD_L + rim_px + 14
            for row_y in range(2670, H):
                if em[row_y, ref_col] == 1:
                    em[row_y, 0:ref_col] = 1
                    ec[row_y, 0:ref_col] = ec[row_y, ref_col]
                    ez[row_y, 0:ref_col] = ez[row_y, ref_col]
        if extend_right:
            ref_col = PAD_L + W - rim_px - 12
            for row_y in range(2080, H):
                if em[row_y, ref_col] == 1:
                    em[row_y, ref_col:W_E] = 1
                    ec[row_y, ref_col:W_E] = ec[row_y, ref_col]
                    ez[row_y, ref_col:W_E] = ez[row_y, ref_col]

        # Downward +16 mm skirt extension from clean torso row 3000 all the way down to H_E!
        ref_y = 3000
        for row_y in range(ref_y + 1, H_E):
            active = em[ref_y] == 1
            em[row_y, active] = 1
            ec[row_y, active] = ec[ref_y, active]
            ez[row_y, active] = ez[ref_y, active]

        return em, ec, ez

    def mask_ext_to_cs(mask_e: np.ndarray, blur_sigma: float = 0.85, simplify_mm: float = WEB_SIMPLIFY_MM, min_area_mm2: float = 0.12) -> m3d.CrossSection:
        """Like bp.mask_to_cross_section, but handles padded (H_E, W_E) coordinates accurately."""
        if not np.any(mask_e):
            return m3d.CrossSection()
        ys, xs = np.where(mask_e > 0)
        pad = 6
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(mask_e.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(mask_e.shape[1], int(xs.max()) + pad + 1)
        sub = mask_e[y0:y1, x0:x1].astype(np.float32)
        sub_p = np.pad(sub, 3, mode="constant", constant_values=0.0)
        if blur_sigma > 0:
            sub_p = cv2.GaussianBlur(sub_p, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        from skimage import measure as sk_measure
        contours = sk_measure.find_contours(sub_p, level=0.5)
        polys = []
        half_w = bp.WIDTH_MM * 0.5
        half_h = bp.HEIGHT_MM * 0.5
        inv_ppm = 1.0 / bp.PX_PER_MM
        for cnt in contours:
            if len(cnt) < 4:
                continue
            rows = cnt[:, 0] - 3.0 + y0
            cols = cnt[:, 1] - 3.0 + x0 - PAD_L
            x_mm = cols * inv_ppm - half_w
            y_mm = (H - 1.0 - rows) * inv_ppm - half_h
            area = 0.5 * abs(np.dot(x_mm, np.roll(y_mm, -1)) - np.dot(y_mm, np.roll(x_mm, -1)))
            if area < min_area_mm2:
                continue
            polys.append(np.column_stack([x_mm, y_mm]).tolist())
        if not polys:
            return m3d.CrossSection()
        cs = m3d.CrossSection.even_odd(polys)
        if simplify_mm > 0:
            cs = cs.simplify(simplify_mm)
        return cs

    def build_ext_char_solids(em: np.ndarray, ec: np.ndarray, ez: np.ndarray, z_offset: float) -> Dict[int, m3d.Manifold]:
        char_tiers = [
            (1, 5.6, 0, 0.12),  # Glasses
            (2, 5.4, 0, 0.08),  # Nose piercing
            (3, 5.4, 0, 0.10),  # Gold earring
            (1, 5.2, 0, 0.10),  # Pupils, Eyebrows & Char 1 hair curls
            (6, 5.2, 0, 0.12),  # Sculpted brown hair curls & locks
            (9, 5.0, 0, 0.12),  # Char 4 smiling lips
            (6, 5.0, 0, 0.12),  # Char 3 brown goatee
            (1, 5.0, 0, 0.12),  # Beards, mustache, Char 1/2 hair, Char 4 eyeliner
            (2, 4.8, 0, 0.10),  # White eye sclera
            (7, 4.8, 0, 0.15),  # Headphones
            (1, 4.8, 0, 0.15),  # Char 3/4 black hair base
            (4, 4.6, 0, 0.15),  # Medium skin
            (5, 4.6, 0, 0.15),  # Light skin
            (8, 4.6, 0, 0.10),  # Char 1 button
            (7, 4.6, 0, 0.10),  # Char 2/3 buttons
            (2, 4.4, 0, 0.12),  # Teeth
            (8, 4.2, 0, 0.15),  # Beige shirt
            (9, 4.0, 0, 0.12),  # Tongues
            (7, 4.0, 0, 0.15),  # Charcoal shirts
            (1, 3.4, 2, 0.10),  # Recessed grooves & outlines
        ]
        z_round = np.round(ez, 1)
        fg_sil_cs = mask_ext_to_cs(em, blur_sigma=0.85, simplify_mm=WEB_SIMPLIFY_MM, min_area_mm2=0.15)
        if fg_sil_cs.is_empty():
            return {}
        fg_sil_cs = m3d.CrossSection.batch_boolean([fg_sil_cs, extended_clip_cs], m3d.OpType.Intersect)

        occupied = m3d.CrossSection()
        solids_by_pid: Dict[int, List[m3d.Manifold]] = {}
        for (pid, z_val, dil_px, min_area) in char_tiers:
            mask = ((em == 1) & (ec == pid) & (np.abs(z_round - z_val) < 0.05)).astype(np.uint8)
            if not np.any(mask):
                continue
            if dil_px > 0:
                k = 2 * dil_px + 1
                mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            cs_raw = mask_ext_to_cs(mask, blur_sigma=0.8, simplify_mm=WEB_SIMPLIFY_MM, min_area_mm2=min_area)
            if cs_raw.is_empty():
                continue
            target_clip = fg_sil_cs if dil_px > 0 else extended_clip_cs
            cs_clipped = m3d.CrossSection.batch_boolean([cs_raw, target_clip], m3d.OpType.Intersect)
            cs_final = cs_clipped - occupied if not occupied.is_empty() else cs_clipped
            if cs_final.is_empty() or cs_final.area() < 0.05:
                continue
            occupied = cs_final if occupied.is_empty() else (occupied + cs_final)
            ext_h = max(0.2, round(z_val - bp.BASE_Z_MM, 4))
            solid = cs_final.extrude(ext_h).translate([0.0, 0.0, bp.BASE_Z_MM + z_offset])
            solids_by_pid.setdefault(pid, []).append(solid)

        return {
            pid: (sols[0] if len(sols) == 1 else m3d.Manifold.batch_boolean(sols, m3d.OpType.Add))
            for pid, sols in solids_by_pid.items()
        }

    # Subtle depth stacking so front shoulders glide cleanly over rear shoulders with zero z-fighting:
    # char_2 (back, z_off=0.00), char_1 (mid, +0.20), char_3 (mid, +0.20), char_4 (front-right, +0.35)
    char_configs = [
        ("char_1", m_char1, True,  False, None,   None,   0.20, "skin_rage", True,  -52.0, -35.0, "Robert, loga a conta do Kiro aqui"),
        ("char_2", m_char2, False, False, seam12, seam23, 0.00, "skin_rage", True,  -15.0, -24.0, "Quero mais token, sem token, sem demanda!"),
        ("char_3", m_char3, False, False, None,   seam34, 0.20, "skin_rage", True,   22.0, -30.0, "Robert, não dá para a gente usar o Antigravity"),
        ("char_4", m_char4, False, True,  None,   None,   0.35, "skin_calm", False,  55.0, -38.0, "Tô de boa"),
    ]

    for (cid, cmask, ext_l, ext_r, tuck_l, tuck_r, z_off, skin_tag, can_rage, head_x, head_y, speech) in char_configs:
        em, ec, ez = extend_char_arrays(cmask, extend_left=ext_l, extend_right=ext_r,
                                        tuck_behind_left_seam=tuck_l, tuck_behind_right_seam=tuck_r)
        solids = build_ext_char_solids(em, ec, ez, z_off)
        tris_sum = sum(s.num_tri() for s in solids.values())
        print(f"  {cid}: {len(solids)} color meshes, {tris_sum:,} tris, canRage={can_rage}")
        register_group(
            cid,
            "character",
            solids,
            extra_meta={
                "canRage": can_rage,
                "headAnchor": [head_x, head_y, 6.2],
                "speech": speech,
            },
            skin_tag=skin_tag,
        )

    # ------------------------------------------------------------------
    # G. Peeking 3D Character (optimized from tag v1.0, Y=0 at finger grip edge)
    # ------------------------------------------------------------------
    peeker_npz = ref_path.parent / "peeker_optimized.npz"
    if peeker_npz.exists():
        pk = np.load(peeker_npz)
        peeker_specs = [
            ("body",   "peeker_body",   "#C6BCB0"),
            ("qmarks", "peeker_qmarks", "#F5C518"),
            ("sweat",  "peeker_sweat",  "#38BDF8"),
        ]
        pk_parts = []
        pk_bbs = []
        for key, role, hex_col in peeker_specs:
            verts = pk[f"{key}_verts"].astype(np.float64)
            tris = pk[f"{key}_tris"].astype(np.uint32)
            qverts = np.clip(np.round(verts * QUANT_SCALE), -32767, 32767).astype(np.int16)
            v_off, n_verts, i_off, n_tris, idx_bytes = add_mesh_chunk(qverts, tris)
            ao_off = -1
            if key == "body" and "body_ao" in pk:
                ao_bytes = pk["body_ao"].astype(np.uint8).tobytes()
                pad_len = (-len(ao_bytes)) % 4
                ao_off = byte_cursor
                bin_chunks.append(ao_bytes + b"\x00" * pad_len)
                byte_cursor += len(ao_bytes) + pad_len
            mn = verts.min(axis=0)
            mx = verts.max(axis=0)
            pk_bbs.append((float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2])))
            pk_parts.append({
                "pid": 90,
                "color": hex_col,
                "role": role,
                "smooth": True,
                "aoOff": ao_off,
                "vOff": v_off,
                "nVerts": n_verts,
                "iOff": i_off,
                "nTris": n_tris,
                "iBytes": idx_bytes,
            })
        bb_pk = [
            round(min(b[0] for b in pk_bbs), 2),
            round(min(b[1] for b in pk_bbs), 2),
            round(min(b[2] for b in pk_bbs), 2),
            round(max(b[3] for b in pk_bbs), 2),
            round(max(b[4] for b in pk_bbs), 2),
            round(max(b[5] for b in pk_bbs), 2),
        ]
        peeker_tex_meta_path = ref_path.parent / "peeker_texture_meta.json"
        peeker_uv_box = None
        if peeker_tex_meta_path.exists():
            peeker_uv_box = json.loads(peeker_tex_meta_path.read_text(encoding="utf-8")).get("uvBox")
        pk_group = {
            "id": "peeker",
            "kind": "peeker",
            "cx": 0.0,
            "cy": round(0.5 * (bb_pk[1] + bb_pk[4]), 2),
            "bb": bb_pk,
            "parts": pk_parts,
        }
        if peeker_uv_box is not None:
            pk_group["uvBox"] = peeker_uv_box
        groups_data.append(pk_group)
        pk_tris = sum(p["nTris"] for p in pk_parts)
        print(f"  peeker: {len(pk_parts)} smooth meshes, {pk_tris:,} tris, bb={bb_pk}, uvBox={peeker_uv_box}")

    raw_bin = b"".join(bin_chunks)
    gz_bin = gzip.compress(raw_bin, compresslevel=9)
    manifest = {
        "qScale": QUANT_SCALE,
        "widthMm": bp.WIDTH_MM,
        "heightMm": bp.HEIGHT_MM,
        "baseZ": bp.BASE_Z_MM,
        "rimTopZ": bp.RIM_TOP_Z_MM,
        "groups": groups_data,
    }
    total_tris = sum(p["nTris"] for g in groups_data for p in g["parts"])
    print(f"[4/4] Packed {len(groups_data)} modular groups | {total_tris:,} tris")
    print(f"      Raw binary: {len(raw_bin)/1024:.1f} KB -> Gzip: {len(gz_bin)/1024:.1f} KB -> Base64: {len(base64.b64encode(gz_bin))/1024:.1f} KB")
    print(f"      Done in {time.time() - t0:.1f}s!")
    return manifest, gz_bin


def inject_into_html(
    template_path: Path,
    output_path: Path,
    manifest: dict,
    gz_bin: bytes,
    peeker_tex_path: Path | None = None,
) -> None:
    tpl = template_path.read_text(encoding="utf-8")
    b64 = base64.b64encode(gz_bin).decode("ascii")
    manifest_json = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False)
    peeker_tex_uri = ""
    if peeker_tex_path is not None and peeker_tex_path.exists():
        tex_b64 = base64.b64encode(peeker_tex_path.read_bytes()).decode("ascii")
        peeker_tex_uri = f"data:image/webp;base64,{tex_b64}"
        print(f"      Embedded peeker texture: {peeker_tex_path.name} ({len(tex_b64)/1024:.1f} KB base64)")
    html = (
        tpl.replace("__MANIFEST_JSON__", manifest_json)
        .replace("__GEOMETRY_GZIP_B64__", b64)
        .replace("__PEEKER_TEX_DATAURI__", peeker_tex_uri)
    )
    output_path.write_text(html, encoding="utf-8")
    print(f"Wrote single-file {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    repo = SCRIPT_DIR.parent
    ref_path = repo / "assets" / "reference_art.jpg"
    debug_dir = repo / "debug_out"
    manifest, gz_bin = build_modular_geometry(ref_path, debug_dir=debug_dir)

    tpl_path = SCRIPT_DIR / "index_template.html"
    out_html = repo / "index.html"
    peeker_tex_path = repo / "assets" / "peeker_texture.webp"
    if tpl_path.exists():
        inject_into_html(tpl_path, out_html, manifest, gz_bin, peeker_tex_path=peeker_tex_path)
    else:
        print(f"Note: {tpl_path} not created yet; dry-run geometry build succeeded.")


if __name__ == "__main__":
    main()
