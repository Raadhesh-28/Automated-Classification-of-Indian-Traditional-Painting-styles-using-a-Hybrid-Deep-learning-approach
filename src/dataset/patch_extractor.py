"""Frozen Multi-Scale Preprocessing & Deterministic Patch Extraction (Research Flow v2).

Implements Section 5 of the Frozen Research Flow & Section IV-B of the IEEE Paper:
1. EXIF orientation correction.
2. Global pathway: aspect-ratio-preserving letterbox onto a 384x384 canvas.
3. Local patch pathway: independently letterbox onto a 448x448 working canvas.
4. Fixed 112x112 sliding-window candidate grid (stride 56), restricted to windows
   strictly inside the valid artwork content rectangle (with safe fallback for
   extreme aspect ratios).
5. Four deterministic patches selected in order (ties resolved top-to-bottom,
   left-to-right):
   - (1) Centre: closest window centre to artwork-content centre.
   - (2) High-Edge: highest Canny(100, 200) edge-pixel ratio.
   - (3) Border/Motif: intersects outer 15% band of content rectangle with
         highest Canny(100, 200) edge-pixel ratio.
   - (4) Complementary: maximizes minimum Euclidean distance to the centres of
         the first three selected patches.
6. Each 112x112 crop is resized to 224x224 for the shared encoder.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def safe_to_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to RGB without PIL palette-transparency warnings."""
    img = ImageOps.exif_transpose(image)
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    return img.convert("RGB")


def letterbox_image(
    image: Image.Image,
    target_size: int,
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Aspect-ratio-preserving resize + symmetric padding to (target_size, target_size).

    Upscales small artworks so the long side always equals `target_size`.
    Returns (letterboxed_pil, (x0, y0, x1, y1)) where (x0, y0, x1, y1) is the
    valid artwork-content rectangle inside the padded canvas.
    """
    img = safe_to_rgb(image)
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {(w, h)}")

    scale = target_size / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
    resized = img.resize((new_w, new_h), resample=resample)

    canvas = Image.new("RGB", (target_size, target_size), pad_color)
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2
    canvas.paste(resized, (x0, y0))
    return canvas, (x0, y0, x0 + new_w, y0 + new_h)


def extract_multiscale_views(
    image: Image.Image,
    global_size: int = 384,
    canvas_size: int = 448,
    window_size: int = 112,
    stride: int = 56,
    patch_encoder_size: int = 224,
) -> Tuple[Image.Image, List[Image.Image], List[Tuple[int, int, int, int]]]:
    """Extract letterboxed global view (384x384) and 4 deterministic 224x224 patches.

    Returns:
        global_view: PIL Image of size (global_size, global_size)
        patches: List of 4 PIL Images of size (patch_encoder_size, patch_encoder_size)
        coords: List of 4 (x, y, window_size, window_size) coordinates on the 448x448 canvas
    """
    img = safe_to_rgb(image)
    global_view, _ = letterbox_image(img, target_size=global_size)
    work_canvas, (cx0, cy0, cx1, cy1) = letterbox_image(img, target_size=canvas_size)

    work_rgb = np.asarray(work_canvas, dtype=np.uint8)
    work_gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    canny_edges = cv2.Canny(work_gray, 100, 200) > 0

    # Build top-to-bottom, then left-to-right candidate grid (deterministic tie-break order)
    all_grid: List[Tuple[int, int]] = []
    for y in range(0, canvas_size - window_size + 1, stride):
        for x in range(0, canvas_size - window_size + 1, stride):
            all_grid.append((x, y))

    # Restrict strictly to windows fully inside the valid artwork content rectangle
    valid_candidates = [
        (x, y)
        for (x, y) in all_grid
        if x >= cx0 and y >= cy0 and (x + window_size) <= cx1 and (y + window_size) <= cy1
    ]

    # Graceful fallback for extreme aspect-ratio scrolls where content width/height < 112px
    if len(valid_candidates) < 4:
        center_inside = [
            (x, y)
            for (x, y) in all_grid
            if cx0 <= (x + window_size / 2.0) <= cx1 and cy0 <= (y + window_size / 2.0) <= cy1
        ]
        valid_candidates = center_inside if len(center_inside) >= 4 else all_grid

    def _window_center(coord: Tuple[int, int]) -> Tuple[float, float]:
        return (coord[0] + window_size / 2.0, coord[1] + window_size / 2.0)

    def _edge_ratio(coord: Tuple[int, int]) -> float:
        x, y = coord
        patch_edges = canny_edges[y : y + window_size, x : x + window_size]
        return float(np.mean(patch_edges))

    content_cx = 0.5 * (cx0 + cx1)
    content_cy = 0.5 * (cy0 + cy1)
    content_w = float(max(1, cx1 - cx0))
    content_h = float(max(1, cy1 - cy0))

    selected: List[Tuple[int, int]] = []
    remaining = list(valid_candidates)

    # (1) Centre: window whose centre is closest to the artwork-content centre
    best_center = min(
        remaining,
        key=lambda c: (
            (_window_center(c)[0] - content_cx) ** 2 + (_window_center(c)[1] - content_cy) ** 2
        ),
    )
    selected.append(best_center)
    remaining.remove(best_center)

    # (2) High-Edge: remaining window with highest Canny(100, 200) edge-pixel ratio
    best_edge = max(remaining, key=_edge_ratio)
    selected.append(best_edge)
    remaining.remove(best_edge)

    # (3) Border/Motif: remaining window intersecting outer 15% band with highest edge ratio
    band_x = 0.15 * content_w
    band_y = 0.15 * content_h

    def _intersects_outer_band(coord: Tuple[int, int]) -> bool:
        x, y = coord
        return (
            x < (cx0 + band_x)
            or (x + window_size) > (cx1 - band_x)
            or y < (cy0 + band_y)
            or (y + window_size) > (cy1 - band_y)
        )

    border_pool = [c for c in remaining if _intersects_outer_band(c)]
    if not border_pool:
        border_pool = remaining
    best_border = max(border_pool, key=_edge_ratio)
    selected.append(best_border)
    remaining.remove(best_border)

    # (4) Complementary: maximizes minimum Euclidean distance to centres of first 3 patches
    sel_centers = [_window_center(c) for c in selected]

    def _min_dist_to_selected(coord: Tuple[int, int]) -> float:
        wx, wy = _window_center(coord)
        return min(((wx - sx) ** 2 + (wy - sy) ** 2) ** 0.5 for (sx, sy) in sel_centers)

    best_comp = max(remaining, key=_min_dist_to_selected)
    selected.append(best_comp)

    resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
    patches: List[Image.Image] = []
    coords: List[Tuple[int, int, int, int]] = []
    for x, y in selected:
        crop = work_rgb[y : y + window_size, x : x + window_size]
        patch_pil = Image.fromarray(crop).resize(
            (patch_encoder_size, patch_encoder_size), resample=resample
        )
        patches.append(patch_pil)
        coords.append((x, y, window_size, window_size))

    return global_view, patches, coords
