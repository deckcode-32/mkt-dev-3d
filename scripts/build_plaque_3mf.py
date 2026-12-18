#!/usr/bin/env python3
"""
Rebuilds the "QUEREMOS TOKEN!" 3D plaque from the reference artwork into a
clean, watertight, multi-part, multicolor .3mf file optimized for FDM printing
(0.4 mm nozzle, 0.20 mm layer height, flat back at Z=0.0 mm, zero supports).

Pipeline:
1. Perspective rectification of the reference plaque to an exact 160x210 mm grid (15 px/mm).
2. Edge-preserving denoising + connected-component zone separation (characters, text, coins, clouds).
3. Surgical 11-color semantic segmentation + multi-tier 3D physical relief & groove hierarchy
   so eyes, pupils, glasses, eyebrows, open mouths, teeth, tongues, lips, nose piercing,
   earring, hair curls, headphones, shirt collars/buttons, AI coins, and QUEREMOS TOKEN!
   slice cleanly in BOTH multicolor (AMS) and monochrome (single-color) modes.
4. Sub-pixel marching-squares vectorization + exact 2D CrossSection boolean partitioning
   (zero air gaps, zero volume overlaps) + manifold3d extrusion and validation.
5. Standards-compliant multi-part 3MF assembly export with basematerials, Bambu/Prusa
   compatible Metadata/model_settings.config, and rendered Metadata/thumbnail.png.
"""

from __future__ import annotations

import argparse
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import manifold3d as m3d
import numpy as np
from skimage import measure

# ---------------------------------------------------------------------------
# Physical plaque specifications (millimeters)
# ---------------------------------------------------------------------------
WIDTH_MM = 160.0
HEIGHT_MM = 210.0
PX_PER_MM = 15.0
W_PX = int(round(WIDTH_MM * PX_PER_MM))   # 2400
H_PX = int(round(HEIGHT_MM * PX_PER_MM))  # 3150

BASE_Z_MM = 2.4        # 12 solid flat blue layers (Z = 0.0 .. 2.4 mm)
RIM_TOP_Z_MM = 6.4     # Outer raised blue border top height
RIM_WIDTH_MM = 7.6     # Symmetric border width on all 4 sides
OUTER_RAD_MM = 13.5    # Outer rounded corner radius
INNER_RAD_MM = 8.5     # Inner recess corner radius
RIM_CHAMFER_MM = 0.8   # 45-deg top chamfer on outer blue border (no supports)

# 11 semantic color parts (name, hex_rgb, bgr_for_preview)
PARTS: List[Tuple[int, str, str, Tuple[int, int, int]]] = [
    (0,  "01_Base_e_Borda_Azul",           "#156EC4", (196, 110,  21)),
    (1,  "02_Preto_Contornos_Detalhes",    "#18181A", ( 26,  24,  24)),
    (2,  "03_Branco_Texto_Olhos_Dentes",   "#F5F3EF", (239, 243, 245)),
    (3,  "04_Amarelo_Token_Moedas_Brinco", "#F5C518", ( 24, 197, 245)),
    (4,  "05_Pele_Media",                  "#D88E5E", ( 94, 142, 216)),
    (5,  "06_Pele_Clara",                  "#F2C5AA", (170, 197, 242)),
    (6,  "07_Marrom_Cabelo",               "#5E3A2A", ( 42,  58,  94)),
    (7,  "08_Cinza_Roupas_Fones",          "#3B3D42", ( 66,  61,  59)),
    (8,  "09_Bege_Camisa",                 "#DFCCB0", (176, 204, 223)),
    (9,  "10_Coral_Bocas_Labios",          "#D85258", ( 88,  82, 216)),
    (10, "11_Bronze_Moedas",               "#CC9668", (104, 150, 204)),
]


# ---------------------------------------------------------------------------
# 1. Perspective Rectification
# ---------------------------------------------------------------------------
def rectify_reference_image(src_path: Path) -> np.ndarray:
    img = cv2.imread(str(src_path))
    if img is None:
        raise FileNotFoundError(f"Could not read reference image: {src_path}")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = (
        (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 128) &
        (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 50)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blue_clean = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blue_clean)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    plaque = (labels == largest).astype(np.uint8) * 255

    contours, _ = cv2.findContours(plaque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)

    def fit_line(cond):
        sel = np.array([p for p in pts if cond(p[0], p[1])], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        return float(vx), float(vy), float(x0), float(y0)

    def intersect(L1, L2):
        vx1, vy1, x1, y1 = L1
        vx2, vy2, x2, y2 = L2
        A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
        b = np.array([x2 - x1, y2 - y1], dtype=np.float64)
        t = np.linalg.solve(A, b)[0]
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)

    L_top = fit_line(lambda x, y: y < 350 and 450 < x < 1200)
    L_bot = fit_line(lambda x, y: y > 1650 and 300 < x < 1050)
    L_lef = fit_line(lambda x, y: x < 400 and 450 < y < 1450)
    L_rig = fit_line(lambda x, y: x > 1200 and 450 < y < 1550)

    TL = intersect(L_top, L_lef)
    TR = intersect(L_top, L_rig)
    BR = intersect(L_bot, L_rig)
    BL = intersect(L_bot, L_lef)

    src_pts = np.array([TL, TR, BR, BL], dtype=np.float32)
    dst_pts = np.array([[0, 0], [W_PX - 1, 0], [W_PX - 1, H_PX - 1], [0, H_PX - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    rect = cv2.warpPerspective(img, M, (W_PX, H_PX), flags=cv2.INTER_CUBIC)

    # Shift artwork down by 20 px (~1.33 mm) so all 4 inner margins are symmetric (7.6 mm)
    rect_s = cv2.warpAffine(
        rect,
        np.float32([[1, 0, 0], [0, 1, 20]]),
        (W_PX, H_PX),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rect_s


# ---------------------------------------------------------------------------
# 2. Semantic + Height Tier Segmentation
# ---------------------------------------------------------------------------
def _rounded_rect_mask(w: int, h: int, x0: int, y0: int, x1: int, y1: int, rad: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m, (x0 + rad, y0), (x1 - rad, y1), 1, -1)
    cv2.rectangle(m, (x0, y0 + rad), (x1, y1 - rad), 1, -1)
    for cx, cy in [(x0 + rad, y0 + rad), (x1 - rad, y0 + rad), (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)]:
        cv2.circle(m, (cx, cy), rad, 1, -1)
    return m


def _keep_large(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 1
    return out


def _fill_small_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:
    inv = (1 - mask.astype(np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv)
    out = mask.astype(np.uint8).copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < max_hole_area:
            out[labels == i] = 1
    return out


def _poly_mask(pts_list: List[Tuple[int, int]]) -> np.ndarray:
    m = np.zeros((H_PX, W_PX), dtype=np.uint8)
    cv2.fillPoly(m, [np.array(pts_list, dtype=np.int32)], 1)
    return m


def segment_plaque(rect_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Returns:
      cls:  (H, W) uint8 part ID (0..10)
      z_mm: (H, W) float32 top Z height in mm
      zones: dict of named binary masks for exact vectorization tiers
    """
    H, W = rect_s.shape[:2]
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))

    # Edge-preserving denoise removes FDM layer lines in reference photo while keeping ink lines sharp
    smooth = cv2.bilateralFilter(rect_s, 9, 32, 7)
    smooth = cv2.bilateralFilter(smooth, 7, 25, 5)

    b, g, r = [x.astype(np.int16) for x in cv2.split(smooth)]
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    L_ch, a_ch, b_lab = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)

    rim_px = int(round(RIM_WIDTH_MM * PX_PER_MM))      # 114
    inner_rad = int(round(INNER_RAD_MM * PX_PER_MM))   # 128
    outer_rad = int(round(OUTER_RAD_MM * PX_PER_MM))   # 202
    inner_mask = _rounded_rect_mask(W, H, rim_px, rim_px, W - rim_px, H - rim_px, inner_rad)
    outer_mask = _rounded_rect_mask(W, H, 0, 0, W, H, outer_rad)

    # Blue background + cast blue shadows
    blue_all = (
        ((h_ch >= 90) & (h_ch <= 132) & ((b - r) > 16) & (b_lab < 120)) |
        ((h_ch >= 92) & (h_ch <= 132) & ((b - r) > 10) & (b > g) & (b_lab < 122))
    ).astype(np.uint8)

    fg_raw = (inner_mask & (1 - blue_all)).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_raw)
    comp_chars = np.zeros_like(fg_raw)
    comp_text = np.zeros_like(fg_raw)
    comp_coins = np.zeros_like(fg_raw)
    comp_clouds = np.zeros_like(fg_raw)

    for i in range(1, n_cc):
        x, y, bw, bh, area = cc_stats[i]
        if area < 300:
            continue
        m_i = (cc_labels == i)
        if area > 1_600_000 and (y + bh) > 2800:
            comp_chars[m_i] = 1
        elif area > 800_000 and y < 1800:
            comp_text[m_i] = 1
        elif area > 35_000 and y < 2000:
            comp_coins[m_i] = 1
        else:
            comp_clouds[m_i] = 1

    cls = np.zeros((H, W), dtype=np.uint8)
    z_mm = np.full((H, W), BASE_Z_MM, dtype=np.float32)

    # --- 1. STEAM CLOUDS & MOTION DASHES (White, Z=4.4 mm) ---
    cloud_bright = (comp_clouds == 1) & (v_ch > 125)
    cloud_clean = cv2.morphologyEx(cloud_bright.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cloud_clean = cv2.morphologyEx(cloud_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Gently ensure stroke thickness >= ~0.65 mm for 0.4 mm nozzle reliability
    cloud_clean = cv2.dilate(cloud_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cls[cloud_clean == 1] = 2
    z_mm[cloud_clean == 1] = 4.4

    # --- 2. QUEREMOS TOKEN! TEXT (Black backing Z=4.2, White/Yellow letters Z=6.0) ---
    text_m = (comp_text == 1)
    txt_white = text_m & (s_ch < 58) & (v_ch > 155) & (L_ch > 165)
    txt_white = cv2.morphologyEx(txt_white.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    txt_white = cv2.morphologyEx(txt_white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    txt_white = _fill_small_holes(txt_white, 450)

    txt_yellow = text_m & (h_ch >= 14) & (h_ch <= 38) & (s_ch > 90) & (v_ch > 125) & (b_lab > 155)
    txt_yellow = cv2.morphologyEx(txt_yellow.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    txt_yellow = cv2.morphologyEx(txt_yellow, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    txt_yellow = _fill_small_holes(txt_yellow, 450)

    cls[text_m] = 1
    z_mm[text_m] = 4.2
    cls[txt_white == 1] = 2
    z_mm[txt_white == 1] = 6.0
    cls[txt_yellow == 1] = 3
    z_mm[txt_yellow == 1] = 6.0

    # --- 3. 5 AI COINS (Black AI & grooves Z=4.0, Bronze rim Z=4.6, Gold face Z=5.2) ---
    coin_m = (comp_coins == 1)
    cls[coin_m] = 1
    z_mm[coin_m] = 4.0
    bh_coin = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))

    coin_gold_all = np.zeros((H, W), dtype=np.uint8)
    coin_bronze_all = np.zeros((H, W), dtype=np.uint8)
    nc_c, lc_c, _, _ = cv2.connectedComponentsWithStats(comp_coins)
    for ci in range(1, nc_c):
        cm = (lc_c == ci)
        cg = cm & (v_ch > 145) & (h_ch >= 16) & (h_ch <= 36) & (a_ch < 143) & (b_lab > 142)
        cg = cv2.morphologyEx(cg.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cg = cv2.morphologyEx(cg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        gold_keep = _keep_large(cg, 400)
        cnts_g, _ = cv2.findContours(gold_keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        gold_hull = np.zeros_like(cg)
        cv2.drawContours(gold_hull, cnts_g, -1, 1, -1)

        gold_refined = (gold_hull == 1) & (v_ch > 105) & (bh_coin < 52)
        gold_refined = cv2.morphologyEx(gold_refined.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # Ensure black AI letters & concentric groove are >= ~0.6 mm wide for crisp 0.4 mm slicing
        black_in_coin = ((gold_hull == 1) & (gold_refined == 0)).astype(np.uint8)
        black_in_coin_w = cv2.dilate(black_in_coin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        gold_refined[black_in_coin_w == 1] = 0
        gold_refined = _keep_large(gold_refined, 300)

        bronze_rim = cm & (gold_hull == 0) & (v_ch > 82) & (h_ch >= 6) & (h_ch <= 26) & (b_lab > 134) & (s_ch > 45)
        bronze_rim = cv2.morphologyEx(bronze_rim.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        bronze_keep = _keep_large(bronze_rim, 90)

        coin_bronze_all |= bronze_keep
        coin_gold_all |= gold_refined

    cls[coin_bronze_all == 1] = 10
    z_mm[coin_bronze_all == 1] = 4.6
    cls[coin_gold_all == 1] = 3
    z_mm[coin_gold_all == 1] = 5.2

    # --- 4. THE 4 CHARACTERS ---
    ch_m = (comp_chars == 1)
    cls[ch_m] = 1
    z_mm[ch_m] = 3.4  # Recessed black grooves & outlines default

    bh21 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    bh13 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))

    # 4a. Gold hoop earring (Char 4, Z=5.2)
    earring = ch_m & (xx > 2080) & (yy > 2500) & (yy < 2680) & (h_ch >= 18) & (h_ch <= 38) & (s_ch > 105) & (v_ch > 140)
    earring = cv2.morphologyEx(earring.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cls[earring == 1] = 3
    z_mm[earring == 1] = 5.2

    # 4b. Coral tongues (Z=4.0) & Char 4 smiling lips (Z=4.8) — strictly in mouth ROIs
    mouth_coral_rois = [
        (410, 2540, 560, 2635),   # C1 tongue
        (910, 2380, 1070, 2460),  # C2 tongue
        (1395, 2490, 1545, 2565), # C3 tongue
        (1840, 2515, 2085, 2655), # C4 upper + lower lips
    ]
    coral_roi_mask = np.zeros((H, W), dtype=np.uint8)
    for (x0, y0, x1, y1) in mouth_coral_rois:
        coral_roi_mask[y0:y1, x0:x1] = 1

    coral_raw = ch_m & (coral_roi_mask == 1) & ((h_ch <= 8) | (h_ch >= 165)) & (a_ch > 150) & ((r - g) > 42) & (v_ch > 95) & (bh13 < 26) & (gray > 75)
    coral_raw = cv2.morphologyEx(coral_raw.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Reinforce Char 4's black smile dividing crease >= 0.55 mm
    c4_lip_crease = (xx >= 1840) & (xx <= 2085) & (yy >= 2530) & (yy <= 2610) & ((bh13 >= 22) | (gray < 82))
    c4_lip_crease = cv2.dilate(c4_lip_crease.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    coral_raw[c4_lip_crease == 1] = 0
    coral = _fill_small_holes(_keep_large(coral_raw, 450), 120)
    cls[coral == 1] = 9
    z_mm[(coral == 1) & (xx < 1700)] = 4.0
    z_mm[(coral == 1) & (xx >= 1700)] = 4.8

    # 4c. Beige collared shirt (Char 1, Z=4.2)
    beige = ch_m & (xx < 930) & (yy > 2580) & (L_ch > 135) & (a_ch < 139) & (b_lab > 130) & (gray > 100) & (bh21 < 35)
    beige = cv2.morphologyEx(beige.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    beige = _fill_small_holes(_keep_large(beige, 120), 50)
    cls[beige == 1] = 8
    z_mm[beige == 1] = 4.2

    # 4d. Verified White Facial Features (8 eyes sclera Z=4.6, 4 teeth Z=4.4, 1 nose piercing Z=5.2)
    white_rois_std = [
        (325, 2345, 440, 2425),  # 0: C1 left eye
        (520, 2320, 622, 2398),  # 1: C1 right eye
        (430, 2515, 570, 2580),  # 2: C1 teeth
        (825, 2165, 940, 2248),  # 3: C2 left eye
        (1028, 2158, 1138, 2235),# 4: C2 right eye
        (912, 2338, 1080, 2402), # 5: C2 upper teeth
        (902, 2430, 1082, 2498), # 6: C2 lower teeth
        (1388, 2462, 1508, 2512),# 7: C3 teeth
        (1845, 2360, 1960, 2422),# 8: C4 left eye
        (2020, 2382, 2140, 2445),# 9: C4 right eye
        (1882, 2465, 1932, 2520),# 10: C4 nose piercing
    ]
    white_rois_c3_eyes = [
        (1306, 2274, 1406, 2320),
        (1495, 2280, 1595, 2328),
    ]

    eye_white = np.zeros((H, W), dtype=np.uint8)
    teeth_white = np.zeros((H, W), dtype=np.uint8)
    nose_white = np.zeros((H, W), dtype=np.uint8)

    white_cand_std = ch_m & (L_ch > 180) & (s_ch < 56) & ((r - b) < 32) & (b_lab < 138)
    for idx_r, (x0, y0, x1, y1) in enumerate(white_rois_std):
        sub = white_cand_std[y0:y1, x0:x1].astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        sub = _keep_large(sub, 85)
        if idx_r in (2, 5, 6, 7):
            teeth_white[y0:y1, x0:x1] |= sub
        elif idx_r == 10:
            # Slightly reinforce nose piercing arc for crisp 0.4 mm nozzle extrusion
            sub = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            nose_white[y0:y1, x0:x1] |= sub
        else:
            eye_white[y0:y1, x0:x1] |= sub

    white_cand_c3 = ch_m & (L_ch > 204) & (s_ch < 38) & ((r - b) < 23) & (b_lab < 135)
    for (x0, y0, x1, y1) in white_rois_c3_eyes:
        sub = white_cand_c3[y0:y1, x0:x1].astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        sub = _keep_large(sub, 85)
        eye_white[y0:y1, x0:x1] |= sub

    white_clean = np.clip(eye_white | teeth_white | nose_white, 0, 1)

    # 4e. Skin — Medium Tan (Chars 1, 2, 4, Z=4.6) & Light Fair (Char 3, Z=4.6)
    skin_any = ch_m & (cls == 1) & (white_clean == 0) & (L_ch > 110) & (gray > 88) & (a_ch >= 129) & (b_lab >= 130) & (bh21 < 42)
    light_skin = skin_any & (xx >= 1210) & (xx <= 1790) & (yy >= 2040) & (yy <= 2860) & (L_ch > 152)
    light_spec = ch_m & (cls == 1) & (white_clean == 0) & (xx >= 1210) & (xx <= 1790) & (yy >= 2040) & (yy <= 2860) & (L_ch > 175) & (bh21 < 35)
    light_skin = (light_skin | light_spec)
    med_skin = skin_any & (~light_skin) & (a_ch >= 136) & (b_lab >= 138)

    light_skin = cv2.morphologyEx(light_skin.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    med_skin = cv2.morphologyEx(med_skin.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    light_skin = _fill_small_holes(_keep_large(light_skin, 100), 65)
    med_skin = _fill_small_holes(_keep_large(med_skin, 100), 65)

    # Ensure crisp black recessed eye-outline groove around Char 3's eyes (even bottom rim) so sclera stands out in monochrome!
    c3_eye_mask = np.zeros((H, W), dtype=np.uint8)
    for (x0, y0, x1, y1) in white_rois_c3_eyes:
        c3_eye_mask[y0:y1, x0:x1] = eye_white[y0:y1, x0:x1]
    c3_eye_ring = cv2.dilate(c3_eye_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) & (1 - c3_eye_mask)
    light_skin[c3_eye_ring == 1] = 0

    cls[med_skin == 1] = 4
    z_mm[med_skin == 1] = 4.6
    cls[light_skin == 1] = 5
    z_mm[light_skin == 1] = 4.6

    # Apply white features
    cls[white_clean == 1] = 2
    z_mm[eye_white == 1] = 4.6
    z_mm[teeth_white == 1] = 4.4
    z_mm[nose_white == 1] = 5.2

    # 4f. Warm Brown Hair Curls & Highlights (Z=4.8) — strictly in hair/goatee zones
    brown_zone = (
        ((xx >= 1240) & (xx <= 1740) & (yy >= 1910) & (yy <= 2195)) |
        ((xx >= 1660) & (xx <= 1770) & (yy >= 2180) & (yy <= 2270)) |
        ((xx >= 1320) & (xx <= 1610) & (yy >= 2545) & (yy <= 2685)) |
        ((xx >= 1660) & (yy >= 2040))
    )
    brown_hair = ch_m & (cls == 1) & brown_zone & (v_ch >= 42) & (v_ch <= 135) & ((r - b) >= 13) & (a_ch >= 131) & (bh21 < 22)
    brown_hair = cv2.morphologyEx(brown_hair.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    brown_hair = _fill_small_holes(_keep_large(brown_hair, 120), 60)
    cls[brown_hair == 1] = 6
    z_mm[brown_hair == 1] = 4.8

    # 4g. Dark Charcoal Clothes (Z=4.0) & Char 2 Headphones (Z=4.6)
    clothes_zone = ch_m & (cls == 1) & (yy > 2460) & (xx > 540)
    not_beard = (
        ~((xx < 700) & (yy < 2700)) &
        ~((xx >= 700) & (xx <= 1160) & (yy < 2600)) &
        ~((xx >= 1260) & (xx <= 1650) & (yy < 2675))
    )
    charcoal = clothes_zone & not_beard & (gray >= 25) & (bh21 < 11) & (bh13 < 8)
    charcoal = cv2.morphologyEx(charcoal.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    charcoal = _fill_small_holes(_keep_large(charcoal, 180), 80)
    cls[charcoal == 1] = 7
    z_mm[charcoal == 1] = 4.0

    # Headphones elevated by whole connected components (zero straight box cuts!)
    n_ch7, l_ch7, s_ch7, c_ch7 = cv2.connectedComponentsWithStats(charcoal)
    hp_mask = np.zeros((H, W), dtype=np.uint8)
    for i in range(1, n_ch7):
        cx, cy = c_ch7[i]
        area = s_ch7[i, cv2.CC_STAT_AREA]
        if area < 28000 and (
            (715 <= cx <= 915 and 2560 <= cy <= 2840) or
            (1040 <= cx <= 1195 and 2550 <= cy <= 2820)
        ):
            hp_mask[l_ch7 == i] = 1
    z_mm[hp_mask == 1] = 4.6

    # --- 5. NATURAL-BOUNDARY BLACK HEIGHT HIERARCHY INSIDE CHARACTERS ---
    black_ch = (ch_m & (cls == 1)).astype(np.uint8)

    # (a) Hair base & Beards -> 4.2 mm (ORGANIC boundary, ZERO rectangular box cuts!)
    mouth_cav_mask = np.zeros((H, W), dtype=np.uint8)
    for (mx0, my0, mx1, my1) in [
        (430, 2525, 565, 2615),
        (895, 2345, 1085, 2490),
        (1390, 2475, 1515, 2550),
    ]:
        mouth_cav_mask[my0:my1, mx0:mx1] = 1

    eye_rim_groove = cv2.dilate(eye_white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) & black_ch
    # Clothes seam grooves are any black pixels near charcoal/beige clothes (below the chins)
    clothes_groove_prox = cv2.dilate((charcoal | beige).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    # Exclude Char 4's long flowing hair from clothes proximity except directly inside her bottom crewneck top
    c4_top_only = (xx >= 1845) & (xx <= 2165) & (yy >= 2815)
    clothes_groove_prox[(xx >= 1650) & (~c4_top_only)] = 0

    # Natural broad black regions = morphological opening (17 px) dilated smoothly back inside black_ch!
    # Also exclude thin grooves inside skin/face (dilate skin slightly? No, opening by 17px already removes all thin facial lines < 1.1 mm!)
    black_hair_cand = (black_ch == 1) & (mouth_cav_mask == 0) & (eye_rim_groove == 0) & (clothes_groove_prox == 0)
    hair_open = cv2.morphologyEx(black_hair_cand.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    hair_beard_mask = (cv2.dilate(hair_open, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) & black_hair_cand.astype(np.uint8))
    z_mm[hair_beard_mask == 1] = 4.2

    # (b) ALL 8 PUPILS / IRISES -> 5.0 mm (crisp round elevated dots, diameter >= 1.6 mm!)
    pupil_mask = np.zeros((H, W), dtype=np.uint8)
    pupil_search = [
        (360, 2358, 412, 2408),  # C1_L
        (542, 2334, 588, 2382),  # C1_R
        (862, 2180, 916, 2232),  # C2_L
        (1042, 2170, 1094, 2222),# C2_R
        (1344, 2278, 1396, 2324),# C3_L
        (1508, 2284, 1564, 2330),# C3_R
    ]
    for (px0, py0, px1, py1) in pupil_search:
        ys_p, xs_p = np.where(black_ch[py0:py1, px0:px1] == 1)
        if len(xs_p) > 20:
            cx_p = int(np.median(xs_p)) + px0
            cy_p = int(np.median(ys_p)) + py0
            cv2.circle(pupil_mask, (cx_p, cy_p), 13, 1, -1)  # 1.73 mm diameter -> ultra-crisp 0.4 mm print

    for (ix0, iy0, ix1, iy1) in [(1885, 2368, 1955, 2422), (2060, 2385, 2128, 2442)]:
        sub_core = cv2.morphologyEx(black_ch[iy0:iy1, ix0:ix1], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        pupil_mask[iy0:iy1, ix0:ix1] |= sub_core

    cls[pupil_mask == 1] = 1
    z_mm[pupil_mask == 1] = 5.0

    # (c) ALL 8 EYEBROWS -> 5.0 mm
    eyebrow_rois = [
        (290, 2270, 455, 2328),  # C1 L
        (480, 2245, 622, 2308),  # C1 R
        (798, 2075, 965, 2168),  # C2 L
        (992, 2055, 1148, 2158), # C2 R
        (1285, 2195, 1418, 2262),# C3 L
        (1472, 2200, 1625, 2262),# C3 R
        (1845, 2258, 1985, 2342),# C4 L
        (2025, 2285, 2162, 2362),# C4 R
    ]
    brow_mask = np.zeros((H, W), dtype=np.uint8)
    for (x0, y0, x1, y1) in eyebrow_rois:
        sub_b = black_ch[y0:y1, x0:x1]
        sub_open = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        sub_brow = cv2.dilate(sub_open, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & sub_b
        brow_mask[y0:y1, x0:x1] |= sub_brow
    z_mm[brow_mask == 1] = 5.0

    # (d) GLASSES FRAMES (Char 1 & Char 3) -> 5.6 mm (reinforced slightly for unbroken 0.4 mm walls!)
    g1_outer = _poly_mask([
        (242, 2348), (315, 2322), (468, 2305), (496, 2330), (540, 2300), (652, 2288),
        (670, 2320), (654, 2422), (578, 2436), (512, 2415), (492, 2362), (470, 2364),
        (452, 2438), (398, 2466), (305, 2462), (275, 2410), (242, 2378),
    ])
    g1_inner_L = _poly_mask([(308, 2346), (444, 2336), (446, 2428), (320, 2436)])
    g1_inner_R = _poly_mask([(512, 2322), (628, 2312), (634, 2400), (524, 2408)])
    g1_frame = cv2.morphologyEx(
        (black_ch & g1_outer & (1 - g1_inner_L) & (1 - g1_inner_R)).astype(np.uint8),
        cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    g3_outer = _poly_mask([
        (1235, 2248), (1385, 2240), (1440, 2262), (1470, 2262), (1530, 2245), (1655, 2255),
        (1682, 2292), (1665, 2310), (1638, 2295), (1628, 2365), (1582, 2388), (1492, 2384),
        (1456, 2340), (1446, 2290), (1422, 2290), (1395, 2362), (1345, 2382), (1270, 2375),
        (1258, 2290), (1235, 2272),
    ])
    g3_inner_L = _poly_mask([(1282, 2268), (1406, 2272), (1390, 2356), (1284, 2354)])
    g3_inner_R = _poly_mask([(1474, 2274), (1612, 2274), (1602, 2364), (1488, 2360)])
    g3_frame = cv2.morphologyEx(
        (black_ch & g3_outer & (1 - g3_inner_L) & (1 - g3_inner_R)).astype(np.uint8),
        cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    glasses_mask = cv2.dilate((g1_frame | g3_frame).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cls[glasses_mask == 1] = 1
    z_mm[glasses_mask == 1] = 5.6

    # --- 6. CLEAN BOTTOM & SIDE INNER WALL TUCKING ---
    for row_y in range(3004, H - rim_px + 2):
        m_in = (inner_mask[row_y] == 1)
        cls[row_y, m_in] = cls[3002, m_in]
        z_mm[row_y, m_in] = z_mm[3002, m_in]

    for col_x in range(rim_px, rim_px + 12):
        m_in = (inner_mask[:, col_x] == 1) & (np.arange(H) > 2710)
        cls[m_in, col_x] = cls[m_in, rim_px + 14]
        z_mm[m_in, col_x] = z_mm[m_in, rim_px + 14]

    # Clip strictly to inner CAD recess; raised blue rim handled analytically in 3D
    cls[inner_mask == 0] = 0
    z_mm[inner_mask == 0] = BASE_Z_MM
    rim_mask = (outer_mask == 1) & (inner_mask == 0)
    z_mm[rim_mask] = RIM_TOP_Z_MM
    z_mm[outer_mask == 0] = 0.0

    zones = {
        "comp_text": comp_text,
        "comp_coins": comp_coins,
        "comp_chars": (cls != 0).astype(np.uint8) & (1 - comp_text) & (1 - comp_coins) & (1 - cloud_clean),
        "outer_mask": outer_mask,
        "inner_mask": inner_mask,
    }
    return cls, z_mm, zones


# ---------------------------------------------------------------------------
# 3. Vectorization + Exact 2D CrossSection Partitioning + Manifold3D Extrusion
# ---------------------------------------------------------------------------
def analytical_rounded_rect_cs(width: float, height: float, radius: float, segs_per_corner: int = 24) -> m3d.CrossSection:
    hw, hh = width * 0.5, height * 0.5
    r = min(radius, hw - 1e-3, hh - 1e-3)
    centers = [
        (hw - r,  hh - r, 0.0,           np.pi * 0.5),
        (-hw + r, hh - r, np.pi * 0.5,   np.pi),
        (-hw + r, -hh + r, np.pi,        np.pi * 1.5),
        (hw - r,  -hh + r, np.pi * 1.5,  np.pi * 2.0),
    ]
    pts = []
    for cx, cy, a0, a1 in centers:
        angles = np.linspace(a0, a1, segs_per_corner, endpoint=False)
        for a in angles:
            pts.append([cx + r * np.cos(a), cy + r * np.sin(a)])
    return m3d.CrossSection([pts])


def mask_to_cross_section(mask: np.ndarray, blur_sigma: float = 0.9, simplify_mm: float = 0.06, min_area_mm2: float = 0.12) -> m3d.CrossSection:
    """
    Converts a binary (H, W) raster mask to a silky-smooth 2D manifold3d.CrossSection
    using sub-pixel Marching Squares (skimage.measure.find_contours) + EvenOdd fill rule.
    Coordinates map to centered build-plate mm: X in [-80, +80], Y in [-105, +105] (Y-up).
    """
    if not np.any(mask):
        return m3d.CrossSection()

    # Crop to tight bounding box + padding for 5x speedup
    ys, xs = np.where(mask > 0)
    pad = 6
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[1], int(xs.max()) + pad + 1)

    sub = mask[y0:y1, x0:x1].astype(np.float32)
    sub_padded = np.pad(sub, 3, mode="constant", constant_values=0.0)
    if blur_sigma > 0:
        sub_padded = cv2.GaussianBlur(sub_padded, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    contours = measure.find_contours(sub_padded, level=0.5)
    polys = []
    half_w = WIDTH_MM * 0.5
    half_h = HEIGHT_MM * 0.5
    inv_ppm = 1.0 / PX_PER_MM

    for cnt in contours:
        if len(cnt) < 4:
            continue
        # cnt is (row, col) in padded coords
        rows = cnt[:, 0] - 3.0 + y0
        cols = cnt[:, 1] - 3.0 + x0
        x_mm = cols * inv_ppm - half_w
        y_mm = (H_PX - 1.0 - rows) * inv_ppm - half_h
        # Quick area check via shoelace formula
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


def build_beveled_blue_frame(outer_cs: m3d.CrossSection, inner_cs: m3d.CrossSection) -> m3d.Manifold:
    """
    Constructs the 100% analytical flat-backed blue plaque base (Z=0.0..2.4 mm)
    unioned with the raised rounded border (Z=2.4..6.4 mm) featuring a smooth
    printable 45-deg top chamfer (4 layers of 0.20 mm inset from Z=5.6 to 6.4 mm).
    """
    solids = []
    # Flat base plate Z = 0.0 .. BASE_Z_MM
    solids.append(outer_cs.extrude(BASE_Z_MM))

    # Main vertical rim Z = BASE_Z_MM .. (RIM_TOP_Z_MM - RIM_CHAMFER_MM)
    rim_2d = outer_cs - inner_cs
    main_rim_h = (RIM_TOP_Z_MM - RIM_CHAMFER_MM) - BASE_Z_MM  # 3.2 mm
    solids.append(rim_2d.extrude(main_rim_h).translate([0.0, 0.0, BASE_Z_MM]))

    # Printable 45-degree stepped chamfer matching exact 0.20 mm FDM layers (5.6 -> 6.4 mm)
    n_steps = int(round(RIM_CHAMFER_MM / 0.20))
    for step in range(n_steps):
        z0 = (RIM_TOP_Z_MM - RIM_CHAMFER_MM) + step * 0.20
        inset = (step + 1) * 0.20
        o_s = analytical_rounded_rect_cs(WIDTH_MM - 2 * inset, HEIGHT_MM - 2 * inset, max(1.0, OUTER_RAD_MM - inset))
        i_s = analytical_rounded_rect_cs(
            (WIDTH_MM - 2 * RIM_WIDTH_MM) + 2 * inset,
            (HEIGHT_MM - 2 * RIM_WIDTH_MM) + 2 * inset,
            INNER_RAD_MM + inset,
        )
        step_rim = (o_s - i_s).extrude(0.20).translate([0.0, 0.0, z0])
        solids.append(step_rim)

    return m3d.Manifold.batch_boolean(solids, m3d.OpType.Add)


def build_all_part_manifolds(cls: np.ndarray, z_mm: np.ndarray) -> Dict[int, m3d.Manifold]:
    """
    Partitions the inner artwork cleanly into strictly disjoint 2D CrossSections
    per (part_id, z_tier), extrudes from Z=BASE_Z_MM to Z=z_tier, and unions
    tiers per color part into 11 watertight Manifold solids.
    """
    outer_cs = analytical_rounded_rect_cs(WIDTH_MM, HEIGHT_MM, OUTER_RAD_MM)
    inner_cs = analytical_rounded_rect_cs(WIDTH_MM - 2 * RIM_WIDTH_MM, HEIGHT_MM - 2 * RIM_WIDTH_MM, INNER_RAD_MM)

    # Enumerate all foreground (part_id, z_top) tiers sorted by priority:
    # Highest-priority features (glasses, pupils, eyebrows, letters, eyes, lips, skin, etc.) first,
    # and base black fill tiers (4.2, 4.0, 3.4) last — with a tiny gap-closing overlap on base fills
    # BEFORE exact 2D boolean subtraction so there are ZERO micro air-gaps between touching colors!
    z_round = np.round(z_mm, 1)

    # Explicit priority list: (part_id, z_val, dilate_px_for_gap_seal, min_area_mm2)
    tier_specs = [
        # 1. Highest crisp elevated features
        (1,  5.6, 0, 0.12),  # Glasses frames
        (1,  5.0, 0, 0.12),  # Pupils/Irises & Eyebrows
        (2,  5.2, 0, 0.08),  # Char 4 Nose piercing
        (3,  5.2, 0, 0.12),  # Gold coin faces & Gold hoop earring
        (2,  6.0, 0, 0.15),  # QUEREMOS white letters
        (3,  6.0, 0, 0.15),  # TOKEN! yellow letters
        # 2. Mid-high facial & artwork details
        (2,  4.6, 0, 0.10),  # White eye sclera
        (2,  4.4, 0, 0.12),  # White teeth & Steam clouds & Motion dashes
        (9,  4.8, 0, 0.12),  # Char 4 coral lips
        (9,  4.0, 0, 0.12),  # Chars 1-3 coral tongues
        (6,  4.8, 0, 0.12),  # Warm brown hair curls & highlights
        (4,  4.6, 0, 0.15),  # Medium tan skin
        (5,  4.6, 0, 0.15),  # Light fair skin
        (8,  4.2, 0, 0.15),  # Beige collared shirt
        (10, 4.6, 0, 0.10),  # Bronze serrated coin rim teeth
        (7,  4.6, 0, 0.15),  # Charcoal headphones
        (7,  4.0, 0, 0.15),  # Charcoal clothes
        # 3. Black structural backing & hair/beards & recessed grooves (dilate 2px before exact subtraction to seal any 0.03mm curve seam!)
        (1,  4.2, 2, 0.15),  # Black hair/beards + QUEREMOS TOKEN! backing
        (1,  4.0, 2, 0.12),  # Black coin outlines, AI cutouts & concentric grooves
        (1,  3.4, 2, 0.10),  # Recessed black outlines, eye trenches, mouth cavities, collar seams, buttons
    ]

    occupied = m3d.CrossSection()
    part_solids: Dict[int, List[m3d.Manifold]] = {pid: [] for pid, _, _, _ in PARTS}

    # Part 0: Analytical Blue Base + Beveled Frame
    print("Building analytical beveled blue base & frame...")
    part_solids[0].append(build_beveled_blue_frame(outer_cs, inner_cs))

    # Build foreground silhouette mask (so gap-sealing dilation NEVER expands outside true artwork outline!)
    fg_silhouette = (cls != 0).astype(np.uint8)
    fg_sil_cs = m3d.CrossSection.batch_boolean([
        mask_to_cross_section(fg_silhouette, blur_sigma=0.9, simplify_mm=0.06, min_area_mm2=0.15),
        inner_cs,
    ], m3d.OpType.Intersect)

    for (pid, z_val, dil_px, min_area) in tier_specs:
        mask = ((cls == pid) & (np.abs(z_round - z_val) < 0.05)).astype(np.uint8)
        if not np.any(mask):
            continue
        if dil_px > 0:
            k = 2 * dil_px + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        cs_raw = mask_to_cross_section(mask, blur_sigma=0.85, simplify_mm=0.06, min_area_mm2=min_area)
        if cs_raw.is_empty():
            continue

        # Clip to exact inner CAD recess (and to foreground silhouette for dilated black fill tiers)
        clip_target = fg_sil_cs if dil_px > 0 else inner_cs
        cs_clipped = m3d.CrossSection.batch_boolean([cs_raw, clip_target], m3d.OpType.Intersect)

        # Exact 2D boolean subtraction of all previously placed higher-priority regions!
        cs_final = cs_clipped - occupied if not occupied.is_empty() else cs_clipped
        if cs_final.is_empty() or cs_final.area() < 0.05:
            continue

        occupied = cs_final if occupied.is_empty() else (occupied + cs_final)

        ext_h = round(z_val - BASE_Z_MM, 4)
        solid = cs_final.extrude(ext_h).translate([0.0, 0.0, BASE_Z_MM])
        part_solids[pid].append(solid)
        print(f"  Tier part={pid:2d} z={z_val:.1f}mm -> area={cs_final.area():7.1f} mm2, tris={solid.num_tri():6d}, status={solid.status()}")

    # Union all Z-tiers belonging to each color part into 1 clean watertight Manifold per part
    part_manifolds: Dict[int, m3d.Manifold] = {}
    for pid, pname, _, _ in PARTS:
        sols = part_solids[pid]
        if not sols:
            continue
        merged = sols[0] if len(sols) == 1 else m3d.Manifold.batch_boolean(sols, m3d.OpType.Add)
        if merged.status() != m3d.Error.NoError:
            raise RuntimeError(f"Manifold error on part {pname}: {merged.status()}")
        part_manifolds[pid] = merged
        bb = merged.bounding_box()
        print(f"Part {pname:32s}: tris={merged.num_tri():7d} vol={merged.volume():8.1f} mm3  Z=[{bb[2]:.2f}, {bb[5]:.2f}]")

    # Sanity verification: check ZERO pairwise intersection volume between parts!
    print("\nVerifying zero pairwise overlap between all parts...")
    pids = list(part_manifolds.keys())
    max_ov = 0.0
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            ov = (part_manifolds[pids[i]] ^ part_manifolds[pids[j]]).volume()
            if ov > max_ov:
                max_ov = ov
            if ov > 1e-2:
                print(f"  WARNING overlap between part {pids[i]} and {pids[j]}: {ov:.4f} mm3")
    print(f"Max pairwise overlap volume: {max_ov:.6f} mm3 (target: 0.0)")

    return part_manifolds


# ---------------------------------------------------------------------------
# 4. Standards-Compliant Multi-Part 3MF Exporter (Bambu Studio + PrusaSlicer + Three.js)
# ---------------------------------------------------------------------------
def export_3mf(part_manifolds: Dict[int, m3d.Manifold], out_path: Path, thumb_png_bytes: bytes) -> None:
    """
    Exports a single locked multi-volume 3MF object compatible with Bambu Studio,
    OrcaSlicer, PrusaSlicer, and Three.js 3MFLoader:
    - <basematerials id="1"> defines all 11 named filament colors (Core 3MF spec)
    - <object id="2"> holds all 11 disjoint watertight volumes in exact XYZ alignment,
      with per-triangle pid="1" p1="mat_idx"
    - Metadata/Slic3r_PE_model.config defines each named <volume firstid=".." lastid="..">
      with its extruder index so slicers automatically load 1 unified object with 11
      individually colorable sub-parts and ZERO floating-part / adhesion warnings.
    """
    pid_to_meta = {pid: (pname, hex_col) for pid, pname, hex_col, _ in PARTS}
    ordered_pids = [pid for pid, _, _, _ in PARTS if pid in part_manifolds]

    v_lines: List[str] = []
    t_lines: List[str] = []
    vol_entries: List[Tuple[int, int, int, str]] = []  # (first_tri, last_tri, extruder_1based, name)

    vert_offset = 0
    tri_cursor = 0
    for mat_idx, pid in enumerate(ordered_pids):
        pname, _ = pid_to_meta[pid]
        mesh = part_manifolds[pid].to_mesh()
        verts = mesh.vert_properties[:, :3]
        tris = mesh.tri_verts

        first_tri = tri_cursor
        v_lines.extend(
            f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}" />'
            for x, y, z in verts
        )
        t_lines.extend(
            f'          <triangle v1="{int(a) + vert_offset}" v2="{int(b) + vert_offset}" v3="{int(c) + vert_offset}" pid="1" p1="{mat_idx}" />'
            for a, b, c in tris
        )
        tri_cursor += len(tris)
        last_tri = tri_cursor - 1
        vol_entries.append((first_tri, last_tri, mat_idx + 1, pname))
        vert_offset += len(verts)

    total_verts = vert_offset
    total_tris = tri_cursor

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">',
        '  <metadata name="slic3rpe:Version3mf">1</metadata>',
        '  <metadata name="Title">Queremos Token 3D Sign (Fixed)</metadata>',
        '  <metadata name="Application">PrusaSlicer-2.7.2</metadata>',
        '  <metadata name="Description">Multi-part watertight 3D plaque optimized for 0.4mm nozzle, 0.20mm layer height, flat back.</metadata>',
        '  <resources>',
        '    <basematerials id="1">',
    ]
    for pid in ordered_pids:
        pname, hex_col = pid_to_meta[pid]
        lines.append(f'      <base name="{pname}" displaycolor="{hex_col}" />')
    lines.extend([
        '    </basematerials>',
        '    <object id="2" name="Queremos_Token_Placa_3D" type="model">',
        '      <mesh>',
        '        <vertices>',
    ])
    lines.extend(v_lines)
    lines.extend([
        '        </vertices>',
        '        <triangles>',
    ])
    lines.extend(t_lines)
    lines.extend([
        '        </triangles>',
        '      </mesh>',
        '    </object>',
        '  </resources>',
        '  <build>',
        '    <item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" />',
        '  </build>',
        '</model>',
    ])
    model_xml = "\n".join(lines).encode("utf-8")

    # Slic3r_PE_model.config (natively read by Bambu Studio, OrcaSlicer, and PrusaSlicer)
    cfg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<config>',
        '  <object id="2" instances_count="1">',
        '    <metadata type="object" key="name" value="Queremos_Token_Placa_3D"/>',
    ]
    for first_tri, last_tri, extruder, pname in vol_entries:
        cfg_lines.append(f'    <volume firstid="{first_tri}" lastid="{last_tri}">')
        cfg_lines.append(f'      <metadata type="volume" key="name" value="{pname}"/>')
        cfg_lines.append('      <metadata type="volume" key="volume_type" value="ModelPart"/>')
        cfg_lines.append(f'      <metadata type="volume" key="extruder" value="{extruder}"/>')
        cfg_lines.append('    </volume>')
    cfg_lines.extend([
        '  </object>',
        '</config>',
    ])
    slic3r_model_cfg = "\n".join(cfg_lines).encode("utf-8")

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />\n'
        '  <Default Extension="png" ContentType="image/png" />\n'
        '  <Default Extension="config" ContentType="text/xml" />\n'
        '</Types>\n'
    ).encode("utf-8")

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />\n'
        '  <Relationship Target="/Metadata/thumbnail.png" Id="rel1" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail" />\n'
        '</Relationships>\n'
    ).encode("utf-8")

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/Slic3r_PE_model.config", slic3r_model_cfg)
        zf.writestr("Metadata/thumbnail.png", thumb_png_bytes)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nExported {out_path} ({size_mb:.2f} MB) | 1 unified object ({len(ordered_pids)} volumes) | {total_verts:,} verts | {total_tris:,} tris")


def render_shaded_previews(cls: np.ndarray, z_mm: np.ndarray, outer_mask: np.ndarray, out_dir: Path | None) -> bytes:
    palette = np.array([bgr for _, _, _, bgr in PARTS], dtype=np.float32)
    z_vis = cv2.GaussianBlur(z_mm, (5, 5), 0.9)
    gx = cv2.Sobel(z_vis, cv2.CV_32F, 1, 0, ksize=3) * 1.4
    gy = cv2.Sobel(z_vis, cv2.CV_32F, 0, 1, ksize=3) * 1.4
    nx, ny, nz = -gx, -gy, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    shade = np.clip((nx * -0.45 + ny * -0.45 + nz * 0.77) / norm, 0.25, 1.0)
    ao = np.clip((z_mm - 2.0) / 4.8, 0.0, 1.0) * 0.22 + 0.78

    # Colored 3D shaded render
    base_col = palette[cls]
    shaded_col = np.clip(base_col * (shade * ao)[:, :, None] * 1.15, 0, 255).astype(np.uint8)
    shaded_col[outer_mask == 0] = (245, 245, 248)

    # Monochrome slicer-style grey render
    grey_3d = np.clip(shade * ao * 225, 0, 255).astype(np.uint8)
    grey_3d[outer_mask == 0] = 35

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "render_color_full.jpg"), cv2.resize(shaded_col, (900, 1181), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(out_dir / "render_color_faces.jpg"), shaded_col[1820:3060, 100:2300])
        cv2.imwrite(str(out_dir / "render_grey_full.jpg"), cv2.resize(grey_3d, (900, 1181), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(out_dir / "render_grey_faces.jpg"), grey_3d[1820:3060, 100:2300])
        z_norm = np.clip((z_mm[1820:3060, 100:2300] - 2.4) / 4.0 * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / "render_zmap_faces.jpg"), cv2.applyColorMap(z_norm, cv2.COLORMAP_TURBO))

    # Square 512x512 RGBA thumbnail for 3MF Metadata/thumbnail.png
    thumb = np.zeros((512, 512, 4), dtype=np.uint8)
    scale = 480.0 / H_PX
    tw = int(round(W_PX * scale))
    th = int(round(H_PX * scale))
    res_col = cv2.resize(shaded_col, (tw, th), interpolation=cv2.INTER_AREA)
    res_mask = cv2.resize(outer_mask * 255, (tw, th), interpolation=cv2.INTER_AREA)
    ox = (512 - tw) // 2
    oy = (512 - th) // 2
    thumb[oy:oy + th, ox:ox + tw, :3] = res_col
    thumb[oy:oy + th, ox:ox + tw, 3] = res_mask
    ok, png_buf = cv2.imencode(".png", thumb)
    if not ok:
        raise RuntimeError("Failed to encode thumbnail PNG")
    return png_buf.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build corrected multi-part Queremos Token .3mf plaque.")
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--input", type=Path, default=repo_root / "assets" / "reference_art.jpg")
    parser.add_argument("--output", type=Path, default=repo_root / "queremos_token_3d_corrigido.3mf")
    parser.add_argument("--debug-dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[1/4] Rectifying {args.input} -> {WIDTH_MM}x{HEIGHT_MM} mm ({W_PX}x{H_PX} px)...")
    rect_s = rectify_reference_image(args.input)

    print("[2/4] Segmenting 11 color parts + multi-tier 3D relief heights...")
    cls, z_mm, zones = segment_plaque(rect_s)
    thumb_bytes = render_shaded_previews(cls, z_mm, zones["outer_mask"], args.debug_dir)

    print("[3/4] Vectorizing smooth contours & extruding watertight Manifold3D solids...")
    part_manifolds = build_all_part_manifolds(cls, z_mm)

    print("[4/4] Packaging multi-part .3mf assembly...")
    export_3mf(part_manifolds, args.output, thumb_bytes)
    print(f"Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
