#!/usr/bin/env python3
"""
Bake an exact, per-component & feature-registered texture for the peeking 3D
character (assets/peeker_optimized.npz) from the user's colored reference render
(assets/peeker_texture_ref.png).

Pipeline:
1. Define a unified square orthographic XY UV box [uMin, vMin, uMax, vMax]
   covering body + qmarks + sweat with clean margin.
2. Register the body component (largest PNG island) to the 3D body mesh using
   initial bounding-box affine + coarse-to-fine regularized DIS optical flow
   matching both sculpted 3D relief creases/AO and outer silhouette (Body IoU > 0.99).
3. Register each floating 3D component (6 question-mark islands + 2 sweat drops)
   independently to its exact reference PNG island via affine+rotation IoU optimization.
4. Apply eroded-alpha Voronoi nearest-foreground-pixel color bleed so 3D beveled
   side walls inherit clean matching outline colors with zero white halo.
5. Export compact WebP texture (assets/peeker_texture.webp) + UV box metadata
   (assets/peeker_texture_meta.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent

WORK_RES = 1024
OUT_RES = 768
WEBP_QUALITY = 86


def split_3d_components(verts: np.ndarray, tris: np.ndarray):
    n = len(verts)
    r = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    c = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    adj = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    nc, labels = connected_components(adj, directed=False)
    comps = []
    for k in range(nc):
        vmask = labels == k
        tmask = vmask[tris[:, 0]]
        pts = verts[vmask]
        comps.append({
            "verts": verts,
            "tris": tris[tmask],
            "cx": float(pts[:, 0].mean()),
            "cy": float(pts[:, 1].mean()),
            "n_verts": int(vmask.sum()),
            "bbox": (
                float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()),
            ),
        })
    return comps


def xy_to_px(xy: np.ndarray, uv_box: tuple[float, float, float, float], res: int) -> np.ndarray:
    u_min, v_min, u_max, v_max = uv_box
    u = (xy[:, 0] - u_min) / (u_max - u_min)
    v = (xy[:, 1] - v_min) / (v_max - v_min)
    px = u * res - 0.5
    py = (1.0 - v) * res - 0.5
    return np.stack([px, py], axis=1)


def rasterize_tris_mask(verts: np.ndarray, tris: np.ndarray, uv_box, res: int) -> np.ndarray:
    mask = np.zeros((res, res), dtype=np.uint8)
    pts2d = np.round(xy_to_px(verts[:, :2], uv_box, res)).astype(np.int32)
    for tri in pts2d[tris]:
        cv2.fillConvexPoly(mask, tri, 255)
    return mask


def rasterize_body_maps(verts: np.ndarray, tris: np.ndarray, ao: np.ndarray, uv_box, res: int):
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    zc = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    order = np.argsort(zc)
    nlen = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    fn_u = fn / nlen

    ldir = np.array([-0.25, 0.35, 0.90])
    ldir /= np.linalg.norm(ldir)
    shade = 0.22 + 0.78 * np.clip(fn_u @ ldir, 0.0, 1.0)
    tri_ao = (ao[tris[:, 0]].astype(np.float32) + ao[tris[:, 1]] + ao[tris[:, 2]]) / (3.0 * 255.0)
    shade_ao = shade * (0.45 + 0.55 * (tri_ao ** 1.6))
    steep = np.clip((1.0 - np.clip(fn_u[:, 2], 0.0, 1.0)) * 1.4 + (1.0 - tri_ao) * 1.2, 0.0, 1.0)

    pts2d = np.round(xy_to_px(verts[:, :2], uv_box, res)).astype(np.int32)
    relief = np.zeros((res, res), dtype=np.uint8)
    crease = np.zeros((res, res), dtype=np.uint8)
    for ti in order:
        if fn_u[ti, 2] < -0.15:
            continue
        p = pts2d[tris[ti]]
        cv2.fillConvexPoly(relief, p, int(np.clip(shade_ao[ti] * 255, 0, 255)))
        cv2.fillConvexPoly(crease, p, int(np.clip(steep[ti] * 255, 0, 255)))
    return relief, crease


def make_png_comp_rgba(png: np.ndarray, lbl_p: np.ndarray, comp_ids: list[int]):
    m = np.isin(lbl_p, comp_ids).astype(np.uint8)
    m_dil = cv2.dilate(m, np.ones((5, 5), np.uint8))
    out = png.copy()
    out[:, :, 3] = np.where(m_dil > 0, png[:, :, 3], 0)
    ys, xs = np.where(m > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return out, m * 255, bbox


def register_body_nonrigid(
    p_body: np.ndarray,
    p_bbox: tuple[int, int, int, int],
    tmask: np.ndarray,
    relief: np.ndarray,
    crease: np.ndarray,
    res: int,
):
    x0, y0, x1, y1 = p_bbox
    ty, tx = np.where(tmask > 0)
    tx0, ty0, tx1, ty1 = int(tx.min()), int(ty.min()), int(tx.max()) + 1, int(ty.max()) + 1
    sx0 = (tx1 - tx0) / (x1 - x0)
    sy0 = (ty1 - ty0) / (y1 - y0)
    M_init = np.array([
        [sx0, 0.0, tx0 - sx0 * x0],
        [0.0, sy0, ty0 - sy0 * y0],
    ], dtype=np.float64)

    warped_init = cv2.warpAffine(
        p_body, M_init, (res, res),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # Target sculpted relief feature map
    gx_t = cv2.Sobel(relief.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy_t = cv2.Sobel(relief.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gmag_t = np.hypot(gx_t, gy_t)
    gmag_t = gmag_t / (np.percentile(gmag_t[tmask > 0], 98) + 1e-6) * 200.0
    feat_t = np.where(tmask > 0, np.clip(0.45 * crease.astype(np.float32) + 0.55 * gmag_t, 0, 255), 0.0)

    # Source dark-outline + gradient feature map
    w_bgr = warped_init[:, :, :3]
    w_mask = (warped_init[:, :, 3] >= 128).astype(np.uint8) * 255
    w_luma = cv2.cvtColor(w_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_max = cv2.dilate(w_luma, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    dark_lines = np.clip((local_max - w_luma) * 1.4, 0, 255)
    gx_s = cv2.Sobel(w_luma, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(w_luma, cv2.CV_32F, 0, 1, ksize=3)
    gmag_s = np.hypot(gx_s, gy_s)
    gmag_s = gmag_s / (np.percentile(gmag_s[w_mask > 0], 98) + 1e-6) * 200.0
    feat_s = np.where(w_mask > 0, np.clip(0.50 * dark_lines + 0.50 * gmag_s, 0, 255), 0.0)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(12)
    dis.setPatchStride(4)
    dis.setGradientDescentIterations(30)
    dis.setVariationalRefinementIterations(8)

    grid_x, grid_y = np.meshgrid(np.arange(res, dtype=np.float32), np.arange(res, dtype=np.float32))
    cum_fx = np.zeros((res, res), dtype=np.float32)
    cum_fy = np.zeros((res, res), dtype=np.float32)

    passes = [
        (0.25, 3.0, 28.0, 0.55, 35.0),
        (0.50, 2.0, 20.0, 0.35, 20.0),
        (0.50, 1.3, 14.0, 0.25, 12.0),
        (1.00, 1.0, 11.0, 0.22,  9.0),
    ]
    for sc, bf, sig, mw, max_step in passes:
        map_x = grid_x + cum_fx
        map_y = grid_y + cum_fy
        cur_s_feat = cv2.remap(feat_s.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderValue=0)
        cur_s_mask = cv2.remap(w_mask.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderValue=0)

        I0 = np.clip(
            (1.0 - mw) * cv2.GaussianBlur(feat_t, (0, 0), bf)
            + mw * cv2.GaussianBlur(tmask.astype(np.float32), (0, 0), bf * 2.0),
            0, 255,
        ).astype(np.uint8)
        I1 = np.clip(
            (1.0 - mw) * cv2.GaussianBlur(cur_s_feat, (0, 0), bf)
            + mw * cv2.GaussianBlur(cur_s_mask, (0, 0), bf * 2.0),
            0, 255,
        ).astype(np.uint8)

        if sc < 1.0:
            sz = (int(res * sc), int(res * sc))
            flow_r = dis.calc(
                cv2.resize(I0, sz, interpolation=cv2.INTER_AREA),
                cv2.resize(I1, sz, interpolation=cv2.INTER_AREA),
                None,
            )
            dfx = cv2.resize(flow_r[:, :, 0], (res, res), interpolation=cv2.INTER_LINEAR) / sc
            dfy = cv2.resize(flow_r[:, :, 1], (res, res), interpolation=cv2.INTER_LINEAR) / sc
        else:
            flow_r = dis.calc(I0, I1, None)
            dfx, dfy = flow_r[:, :, 0], flow_r[:, :, 1]

        dfx = cv2.GaussianBlur(dfx, (0, 0), sig)
        dfy = cv2.GaussianBlur(dfy, (0, 0), sig)
        mag = np.hypot(dfx, dfy) + 1e-6
        clamp_s = np.minimum(1.0, max_step / mag)
        cum_fx += dfx * clamp_s
        cum_fy += dfy * clamp_s

    # Single-pass resample from original full-res PNG (INTER_AREA/CUBIC for RGB, INTER_LINEAR for Alpha -> zero ringing)
    M_inv = cv2.invertAffineTransform(M_init)
    dst_x = grid_x + cum_fx
    dst_y = grid_y + cum_fy
    src_x = (M_inv[0, 0] * dst_x + M_inv[0, 1] * dst_y + M_inv[0, 2]).astype(np.float32)
    src_y = (M_inv[1, 0] * dst_x + M_inv[1, 1] * dst_y + M_inv[1, 2]).astype(np.float32)

    rgb_w = cv2.remap(p_body[:, :, :3], src_x, src_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    alp_w = cv2.remap(p_body[:, :, 3], src_x, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped = np.dstack([np.clip(rgb_w, 0, 255).astype(np.uint8), alp_w])

    w_b = alp_w >= 128
    t_b = tmask > 127
    iou = float(np.logical_and(w_b, t_b).sum() / max(np.logical_or(w_b, t_b).sum(), 1))
    return warped, iou


def fit_floating_component(png_mask: np.ndarray, png_bbox, target_mask: np.ndarray, res: int):
    x0, y0, x1, y1 = png_bbox
    pw, ph = x1 - x0, y1 - y0
    pcx, pcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    ty, tx = np.where(target_mask > 0)
    tx0, ty0, tx1, ty1 = int(tx.min()), int(ty.min()), int(tx.max()) + 1, int(ty.max()) + 1
    tw, th = tx1 - tx0, ty1 - ty0
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)

    pad = int(max(tw, th) * 0.25) + 12
    rx0, ry0 = max(0, tx0 - pad), max(0, ty0 - pad)
    rx1, ry1 = min(res, tx1 + pad), min(res, ty1 + pad)
    t_small = target_mask[ry0:ry1, rx0:rx1] > 127

    ppad = 8
    h_png, w_png = png_mask.shape
    px0, py0 = max(0, x0 - ppad), max(0, y0 - ppad)
    px1, py1 = min(w_png, x1 + ppad), min(h_png, y1 + ppad)
    p_roi = png_mask[py0:py1, px0:px1]

    def build_M(params, full_res=False):
        dx, dy, lsx, lsy, ang = params
        sx = (tw / pw) * np.exp(lsx)
        sy = (th / ph) * np.exp(lsy)
        ca, sa = np.cos(ang), np.sin(ang)
        A = np.array([[ca * sx, -sa * sy], [sa * sx, ca * sy]], dtype=np.float64)
        if full_res:
            t = np.array([tcx + dx, tcy + dy]) - A @ np.array([pcx, pcy])
        else:
            src_c = np.array([pcx - px0, pcy - py0])
            dst_c = np.array([tcx + dx - rx0, tcy + dy - ry0])
            t = dst_c - A @ src_c
        M = np.zeros((2, 3), dtype=np.float64)
        M[:, :2] = A
        M[:, 2] = t
        return M

    def loss(params):
        M = build_M(params, full_res=False)
        w = cv2.warpAffine(p_roi, M, (t_small.shape[1], t_small.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0) > 127
        inter = np.logical_and(w, t_small).sum()
        union = np.logical_or(w, t_small).sum()
        return 1.0 - (inter / max(union, 1))

    best_p = [0.0, 0.0, 0.0, 0.0, 0.0]
    best_l = loss(best_p)
    for deg in np.linspace(-20, 20, 17):
        cand = [0.0, 0.0, 0.0, 0.0, float(np.deg2rad(deg))]
        l = loss(cand)
        if l < best_l:
            best_l = l
            best_p = cand

    opt = minimize(loss, best_p, method="Powell", options={"maxiter": 300, "xtol": 1e-3, "ftol": 1e-4})
    M_full = build_M(list(opt.x), full_res=True)
    w_full = cv2.warpAffine(png_mask, M_full, (res, res), flags=cv2.INTER_LINEAR, borderValue=0) > 127
    t_bool = target_mask > 127
    iou = float(np.logical_and(w_full, t_bool).sum() / max(np.logical_or(w_full, t_bool).sum(), 1))
    return M_full, iou


def voronoi_bleed(canvas_rgba: np.ndarray) -> np.ndarray:
    """Erode alpha slightly so anti-aliased fringe never bleeds, then Voronoi-fill background."""
    solid_fg = (canvas_rgba[:, :, 3] >= 225).astype(np.uint8)
    eroded_fg = cv2.erode(solid_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    small_fg = cv2.erode(solid_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_c, l_c = cv2.connectedComponents(solid_fg)
    seed_mask = eroded_fg.copy()
    for k in range(1, n_c):
        if (seed_mask[l_c == k]).sum() < 20:
            seed_mask[l_c == k] = small_fg[l_c == k]

    inv_seed = (seed_mask == 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv_seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    seed_ys, seed_xs = np.where(seed_mask > 0)
    nearest_idx = np.clip(labels - 1, 0, len(seed_ys) - 1)
    bled_bgr = canvas_rgba[seed_ys[nearest_idx], seed_xs[nearest_idx], :3]

    # Blend smoothly only inside solid interior (alpha >= 235), cleanly replacing semi-transparent outer fringe with bled color!
    interior = canvas_rgba[:, :, 3] >= 235
    return np.where(interior[:, :, None], canvas_rgba[:, :, :3], bled_bgr)


def bake_peeker_texture(
    npz_path: Path,
    ref_png_path: Path,
    out_webp_path: Path,
    out_meta_path: Path,
    diag_dir: Path | None = None,
) -> dict:
    pk = np.load(npz_path)
    png = cv2.imread(str(ref_png_path), cv2.IMREAD_UNCHANGED)
    if png is None or png.shape[2] != 4:
        raise RuntimeError(f"Expected RGBA PNG at {ref_png_path}")

    all_v = np.vstack([pk["body_verts"], pk["qmarks_verts"], pk["sweat_verts"]])
    xmin, ymin = float(all_v[:, 0].min()), float(all_v[:, 1].min())
    xmax, ymax = float(all_v[:, 0].max()), float(all_v[:, 1].max())
    cx_all, cy_all = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin) + 8.0
    uv_box = (
        round(cx_all - 0.5 * span, 4),
        round(cy_all - 0.5 * span, 4),
        round(cx_all + 0.5 * span, 4),
        round(cy_all + 0.5 * span, 4),
    )

    body_comps = split_3d_components(pk["body_verts"], pk["body_tris"])
    qm_comps = split_3d_components(pk["qmarks_verts"], pk["qmarks_tris"])
    sw_comps = split_3d_components(pk["sweat_verts"], pk["sweat_tris"])

    alpha_bin = (png[:, :, 3] >= 128).astype(np.uint8)
    num_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(alpha_bin, connectivity=8)
    body_png_id = 1 + int(np.argmax(stats_p[1:, cv2.CC_STAT_AREA]))

    canvas_rgba = np.zeros((WORK_RES, WORK_RES, 4), dtype=np.uint8)
    all_3d_mask = np.zeros((WORK_RES, WORK_RES), dtype=np.uint8)

    # 1. Non-rigid feature-registered body
    body_tmask = rasterize_tris_mask(pk["body_verts"], pk["body_tris"], uv_box, WORK_RES)
    all_3d_mask = np.maximum(all_3d_mask, body_tmask)
    relief, crease = rasterize_body_maps(pk["body_verts"], pk["body_tris"], pk["body_ao"], uv_box, WORK_RES)
    p_body, _, body_bbox = make_png_comp_rgba(png, lbl_p, [body_png_id])
    warped_body, body_iou = register_body_nonrigid(p_body, body_bbox, body_tmask, relief, crease, WORK_RES)
    print(f"  body (non-rigid) : IoU={body_iou:.4f}")
    canvas_rgba = warped_body.copy()

    # 2. Floating components (match by known layout from peeker_texture_ref.png)
    # Identify PNG islands robustly by normalized position relative to body bbox
    bx0, by0, bx1, by1 = body_bbox
    bw, bh = bx1 - bx0, by1 - by0
    png_islands = []
    for i in range(1, num_p):
        if i == body_png_id:
            continue
        x, y, w, h, area = stats_p[i]
        if area < 200:
            continue
        png_islands.append({
            "id": i,
            "area": int(area),
            "nx": (x + 0.5 * w - bx0) / bw,
            "ny": (y + 0.5 * h - by0) / bh,
        })

    def pick_png_ids(nx_min, nx_max, ny_min, ny_max, top_n=1):
        cands = [
            p for p in png_islands
            if nx_min <= p["nx"] <= nx_max and ny_min <= p["ny"] <= ny_max
        ]
        cands.sort(key=lambda d: -d["area"])
        return [c["id"] for c in cands[:top_n]]

    # Sort 3D qmarks and sweat deterministically by (side, y)
    def pick_3d(comps, predicate):
        matched = [c for c in comps if predicate(c)]
        assert len(matched) == 1, f"Expected 1 component, found {len(matched)}"
        return matched[0]

    floating_jobs = [
        ("qm_bot_left",   pick_3d(qm_comps, lambda c: c["cx"] < 0 and c["cy"] < 90),                   pick_png_ids(0.0, 0.28, 0.35, 0.70, 1)),
        ("qm_top_left_h", pick_3d(qm_comps, lambda c: c["cx"] < 0 and c["cy"] > 113),                  pick_png_ids(0.0, 0.25, -0.05, 0.14, 1)),
        ("qm_top_left_d", pick_3d(qm_comps, lambda c: c["cx"] < 0 and 100 < c["cy"] <= 113),           pick_png_ids(0.14, 0.24, 0.14, 0.22, 1)),
        ("qm_top_right",  pick_3d(qm_comps, lambda c: c["cx"] > 0 and c["cy"] > 100),                  pick_png_ids(0.72, 0.95, -0.08, 0.24, 2)),
        ("qm_mid_right",  pick_3d(qm_comps, lambda c: c["cx"] > 0 and 80 < c["cy"] <= 100),            pick_png_ids(0.76, 0.90, 0.24, 0.36, 1)),
        ("qm_low_right",  pick_3d(qm_comps, lambda c: c["cx"] > 0 and c["cy"] <= 80),                  pick_png_ids(0.82, 0.96, 0.36, 0.48, 1)),
        ("sweat_high",    pick_3d(sw_comps, lambda c: c["cy"] > 91),                                   pick_png_ids(0.12, 0.25, 0.23, 0.30, 1)),
        ("sweat_low",     pick_3d(sw_comps, lambda c: c["cy"] <= 91),                                  pick_png_ids(0.12, 0.24, 0.30, 0.38, 1)),
    ]

    for name, comp3d, png_ids in floating_jobs:
        tmask = rasterize_tris_mask(comp3d["verts"], comp3d["tris"], uv_box, WORK_RES)
        all_3d_mask = np.maximum(all_3d_mask, tmask)
        p_rgba, p_mask, p_bbox = make_png_comp_rgba(png, lbl_p, png_ids)
        M, iou = fit_floating_component(p_mask, p_bbox, tmask, WORK_RES)
        print(f"  {name:16s}: IoU={iou:.4f} (png_ids={png_ids})")
        warped = cv2.warpAffine(
            p_rgba, M, (WORK_RES, WORK_RES),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        a = warped[:, :, 3:4].astype(np.float32) / 255.0
        canvas_rgba[:, :, :3] = np.clip(warped[:, :, :3] * a + canvas_rgba[:, :, :3] * (1.0 - a), 0, 255).astype(np.uint8)
        canvas_rgba[:, :, 3] = np.maximum(canvas_rgba[:, :, 3], warped[:, :, 3])

    overall_w = canvas_rgba[:, :, 3] >= 128
    overall_t = all_3d_mask > 127
    overall_iou = float(np.logical_and(overall_w, overall_t).sum() / np.logical_or(overall_w, overall_t).sum())
    print(f"  OVERALL IoU      : {overall_iou:.4f}")

    # 3. Eroded-alpha Voronoi bleed (zero white halo on curved 3D side walls!)
    final_bgr_hi = voronoi_bleed(canvas_rgba)

    # 4. Downsample cleanly to OUT_RES and encode WebP
    final_bgr = cv2.resize(final_bgr_hi, (OUT_RES, OUT_RES), interpolation=cv2.INTER_AREA)
    ok = cv2.imwrite(str(out_webp_path), final_bgr, [cv2.IMWRITE_WEBP_QUALITY, WEBP_QUALITY])
    if not ok:
        raise RuntimeError(f"Failed to write WebP texture at {out_webp_path}")
    size_kb = out_webp_path.stat().st_size / 1024.0

    meta = {
        "uvBox": list(uv_box),
        "width": OUT_RES,
        "height": OUT_RES,
        "webpQuality": WEBP_QUALITY,
        "sizeKb": round(size_kb, 2),
        "bodyIoU": round(body_iou, 4),
        "overallIoU": round(overall_iou, 4),
    }
    out_meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_webp_path} ({size_kb:.1f} KB, {OUT_RES}x{OUT_RES} WebP q={WEBP_QUALITY})")

    if diag_dir is not None:
        diag_dir.mkdir(parents=True, exist_ok=True)
        relief_bgr = cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR)
        blend = cv2.addWeighted(final_bgr_hi, 0.58, relief_bgr, 0.42, 0)
        cnts, _ = cv2.findContours(all_3d_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(blend, cnts, -1, (0, 255, 80), 2)

        # Synthetic lit preview (body lit by relief; floating pieces full brightness!)
        floating_mask = np.where((all_3d_mask > 0) & (body_tmask == 0), 255, 0)
        body_light = (0.35 + 0.72 * (relief.astype(np.float32) / 255.0))[:, :, None]
        lit_body = np.clip(final_bgr_hi.astype(np.float32) * body_light, 0, 255).astype(np.uint8)
        bg = np.full_like(final_bgr_hi, (42, 30, 24))
        lit_preview = np.where(
            floating_mask[:, :, None] > 0,
            final_bgr_hi,
            np.where(body_tmask[:, :, None] > 0, lit_body, bg),
        )
        diag = np.hstack([
            cv2.resize(blend, (640, 640), interpolation=cv2.INTER_AREA),
            cv2.resize(lit_preview, (640, 640), interpolation=cv2.INTER_AREA),
            cv2.resize(final_bgr_hi, (640, 640), interpolation=cv2.INTER_AREA),
        ])
        cv2.imwrite(str(diag_dir / "peeker_baked_full_check.jpg"), diag, [cv2.IMWRITE_JPEG_QUALITY, 92])
        face_zoom = np.hstack([
            blend[180:650, 250:770],
            final_bgr_hi[180:650, 250:770],
        ])
        cv2.imwrite(str(diag_dir / "peeker_face_final_zoom.jpg"), face_zoom, [cv2.IMWRITE_JPEG_QUALITY, 94])

    return meta


def main() -> None:
    bake_peeker_texture(
        npz_path=REPO_DIR / "assets" / "peeker_optimized.npz",
        ref_png_path=REPO_DIR / "assets" / "peeker_texture_ref.png",
        out_webp_path=REPO_DIR / "assets" / "peeker_texture.webp",
        out_meta_path=REPO_DIR / "assets" / "peeker_texture_meta.json",
        diag_dir=Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5a641e39-74c6-44f9-9350-518ea70eb639/scratch/tag_v1_inspect"),
    )


if __name__ == "__main__":
    main()
