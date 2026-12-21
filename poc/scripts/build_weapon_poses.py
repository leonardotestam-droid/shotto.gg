"""
Photographic Articulated Pose & Sequential Reload Frame Generator for SHOTTO.GG.

Builds directly from the studio-lit 1024x1024 SIG P320 + Hands master photograph:
  - Extracts clean separated photographic layers:
      1) Right Hand + Right Sleeve + Pistol Lower Frame (with stippled polymer grip cleanly restored
         where the left fingertips previously rested)
      2) Upper Machined Steel Slide (articulated along its exact rail vector for recoil blowback & slide-lock!)
      3) Left Support Hand + Left Sleeve (detached cleanly so it drops off-grip, inserts a fresh 9mm
         magazine, racks/releases the slide, and snaps back into the two-handed grip!)
      4) Photorealistic double-stack 9mm magazine (matched to the SIG P320's polymer/steel lighting
         with witness holes, angled floorplate, and brass top round peeking from the steel feed lips)
  - Exports 8 lightweight mobile-optimized 720x508 WebP sprites:
      * pistol-hands-idle.webp
      * pistol-hands-fire.webp   (pure mechanical slide blowback, ZERO fire/smoke glare!)
      * reload-1.webp .. reload-6.webp (6-pose sequential tactical reload!)
  - Exports a 2x4 visual QA contact sheet for pixel-level inspection.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def connected_bg_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    max_rb = np.maximum(r, b)
    greenness = g - max_rb

    bg_candidate = (g > 82) & (greenness > 26)
    seed_mask = (g > 135) & (greenness > 55)

    visited = np.zeros((h, w), dtype=bool)
    q: collections.deque[tuple[int, int]] = collections.deque()

    for x in range(w):
        if seed_mask[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if seed_mask[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if seed_mask[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if seed_mask[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    # Punch out enclosed pure chroma-green trigger-guard hole safely below top tritium sights
    interior_chroma = (g > 175) & (r < 85) & (b < 85) & (greenness > 110)
    hole_y_start = int(h * 0.45)
    hy, hx = np.where(interior_chroma[hole_y_start:, :])
    for py, px in zip(hy, hx):
        ry = int(py) + hole_y_start
        rx = int(px)
        if not visited[ry, rx]:
            visited[ry, rx] = True
            q.append((ry, rx))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and bg_candidate[cy - 1, cx] and not visited[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and bg_candidate[cy + 1, cx] and not visited[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and bg_candidate[cy, cx - 1] and not visited[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and bg_candidate[cy, cx + 1] and not visited[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))

    return visited


def chroma_key_master(img: Image.Image) -> Image.Image:
    rgb = np.array(img.convert("RGB"), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_rb = np.maximum(r, b)
    greenness = g - max_rb

    bg = connected_bg_mask(rgb.astype(np.uint8))
    near_bg_2 = binary_dilate(bg, 2) & (~bg)
    near_bg_6 = binary_dilate(bg, 6) & (~bg)

    alpha = np.where(bg, 0.0, 1.0).astype(np.float32)
    edge_alpha = np.clip(1.0 - (greenness - 5.0) / 34.0, 0.0, 1.0)
    alpha = np.where(near_bg_2 & (greenness > 5.0), edge_alpha, alpha)
    alpha = np.where(alpha < 0.04, 0.0, alpha)

    target_g = np.minimum(g, 0.54 * r + 0.46 * b + 2.0)
    spill_zone = near_bg_6 & (greenness > 2.0)
    out_r = r.copy()
    out_g = np.where(spill_zone, target_g, g)
    out_b = b.copy()

    fringe = near_bg_2 & (alpha > 0.0) & (alpha < 0.88) & (greenness > 8.0)
    out_g = np.where(fringe, np.minimum(out_g, 0.48 * out_r + 0.52 * out_b), out_g)

    zero_a = alpha <= 0.0
    out_r = np.where(zero_a, 0.0, out_r)
    out_g = np.where(zero_a, 0.0, out_g)
    out_b = np.where(zero_a, 0.0, out_b)

    rgba = np.stack(
        [
            np.clip(out_r, 0, 255).astype(np.uint8),
            np.clip(out_g, 0, 255).astype(np.uint8),
            np.clip(out_b, 0, 255).astype(np.uint8),
            np.clip(alpha * 255.0, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    return Image.fromarray(rgba, mode="RGBA")


def crop_base_960(raw_rgba: Image.Image) -> Image.Image:
    """Produces the canonical 960x678 working master aligned flush to bottom."""
    alpha = np.array(raw_rgba)[:, :, 3]
    ys, xs = np.where(alpha > 20)
    h, w = alpha.shape
    x0 = max(0, int(xs.min()) - 10)
    x1 = min(w, int(xs.max()) + 10)
    y0 = max(0, int(ys.min()) - 14)
    y1 = h
    cropped = raw_rgba.crop((x0, y0, x1, y1))
    scale = min(1.0, 960.0 / float(cropped.width))
    nw = max(1, int(round(cropped.width * scale)))
    nh = max(1, int(round(cropped.height * scale)))
    return cropped.resize((nw, nh), Image.Resampling.LANCZOS)


def poly_mask(size: tuple[int, int], pts: list[tuple[float, float]], feather: float = 1.5) -> np.ndarray:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius=feather))
    return np.array(m, dtype=np.float32) / 255.0


def build_slide_blowback(base_960: Image.Image, shift_dist: float = 34.0) -> Image.Image:
    """
    Mechanically cycles the SIG P320 upper steel slide rearward along its exact diagonal rail axis,
    revealing the machined dark steel barrel crown and open breech chamber (ZERO orange flames!).
    """
    w, h = base_960.size
    arr = np.array(base_960, dtype=np.float32)

    # Exact upper steel slide polygon mapped from pistol_grid.png (960x678)
    slide_pts = [
        (404, 18),
        (456, 8),
        (600, 82),
        (658, 92),
        (676, 126),
        (676, 206),
        (596, 212),
        (542, 168),
        (472, 128),
        (404, 88),
    ]
    s_mask = poly_mask((w, h), slide_pts, feather=1.4) * (arr[:, :, 3] / 255.0)

    # Extract slide pixels
    slide_rgba = arr.copy()
    slide_rgba[:, :, 3] = np.clip(s_mask * 255.0, 0, 255)
    slide_img = Image.fromarray(slide_rgba.astype(np.uint8), mode="RGBA")

    # Under-slide exposed barrel + recoil rod & metallic chamber backdrop
    under = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(under)
    # Dark cylindrical steel barrel extending smoothly forward along the rail axis (neutral gunmetal steel)
    barrel_pts = [
        (414, 34),
        (456, 24),
        (544, 74),
        (518, 108),
        (412, 62),
    ]
    d.polygon(barrel_pts, fill=(52, 53, 56, 255))
    # Brushed steel specular highlight along the exposed barrel tube
    d.line([(422, 37), (528, 86)], fill=(128, 130, 134, 255), width=6)
    d.line([(424, 35), (524, 82)], fill=(176, 178, 182, 215), width=2)
    # Dark hollow breech / ejection chamber recess behind barrel hood
    chamber_pts = [
        (492, 62),
        (556, 86),
        (574, 124),
        (518, 108),
    ]
    d.polygon(chamber_pts, fill=(18, 19, 21, 255))
    # Metallic recoil guide rod tip peeking beneath barrel crown
    d.polygon([(416, 66), (456, 84), (448, 98), (412, 78)], fill=(88, 90, 94, 255))
    under = under.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Remove original slide from base (cleanly exposing the lower polymer rail beneath)
    base_no_slide = arr.copy()
    keep_base = np.clip(1.0 - s_mask, 0.0, 1.0)
    # Keep lower receiver/beavertail solid where slide moves backward
    base_no_slide[:, :, 3] = base_no_slide[:, :, 3] * keep_base
    canvas = Image.fromarray(base_no_slide.astype(np.uint8), mode="RGBA")

    # Mask exposed barrel strictly inside the original slide silhouette + small clearance
    under_arr = np.array(under, dtype=np.float32)
    under_arr[:, :, 3] *= np.clip(s_mask * 1.15, 0.0, 1.0)
    canvas = Image.alpha_composite(canvas, Image.fromarray(under_arr.astype(np.uint8), mode="RGBA"))

    # Shift slide cleanly rearward along rail vector (0.845, 0.535)
    dx = int(round(shift_dist * 0.845))
    dy = int(round(shift_dist * 0.535))
    shifted_slide = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shifted_slide.paste(slide_img, (dx, dy))

    # Subtle realistic crisp studio catch-light along slide bevel (pure cool steel, ZERO orange flames)
    sh_arr = np.array(shifted_slide, dtype=np.float32)
    sh_arr[:, :, :3] = np.clip(sh_arr[:, :, :3] * 1.04, 0, 255)
    shifted_slide = Image.fromarray(sh_arr.astype(np.uint8), mode="RGBA")

    out = Image.alpha_composite(canvas, shifted_slide)

    # Restore original right hand thumb/beavertail overlap below y > 205 so slide never covers the right palm
    right_palm_mask = poly_mask((w, h), [(575, 204), (710, 204), (710, 290), (575, 290)], feather=2.0)
    o_arr = np.array(out, dtype=np.float32)
    blend = right_palm_mask * (arr[:, :, 3] / 255.0)
    o_arr[:, :, :3] = o_arr[:, :, :3] * (1.0 - blend[:, :, None]) + arr[:, :, :3] * blend[:, :, None]
    o_arr[:, :, 3] = np.maximum(o_arr[:, :, 3], arr[:, :, 3] * right_palm_mask)
    return Image.fromarray(np.clip(o_arr, 0, 255).astype(np.uint8), mode="RGBA")


def split_hands_and_pistol(base_960: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Separates the master 960x678 photograph into:
      - `pistol_and_right`: Pistol + Right Hand + Right Forearm with clean stippled grip front restored
      - `left_hand`:        Left Support Hand + Left Forearm cleanly detached
    """
    w, h = base_960.size
    arr = np.array(base_960, dtype=np.float32)

    # Exact anatomical boundary tracing the left support hand + left thumb + curled left fingers + left sleeve
    # Generously encloses open space on the left (x=0..410, y=120..678) so ZERO hairline sliver remains on right_img!
    left_hand_pts = [
        (0, 678),
        (0, 120),
        (452, 124),
        (472, 166),
        (468, 226),
        (444, 246),
        (446, 276),
        (470, 306),
        (500, 316),
        (526, 342),
        (534, 396),
        (534, 456),
        (526, 514),
        (516, 542),
        (456, 578),
        (380, 678),
    ]
    lh_mask = poly_mask((w, h), left_hand_pts, feather=2.0) * (arr[:, :, 3] / 255.0)
    # Also ensure every foreground pixel strictly to the left of the pistol trigger/grip (x < 410, y > 125)
    # belongs 100% to left_hand (eliminates any faint border ghosting!)
    yy_g, xx_g = np.mgrid[0:h, 0:w]
    pure_left = (xx_g < 405) & (yy_g > 125)
    lh_mask = np.where(pure_left, arr[:, :, 3] / 255.0, lh_mask)

    # Right thumb overlaps cleanly in front of left hand inside (444..540, 224..315)
    r_thumb_pts = [
        (442, 232),
        (476, 222),
        (536, 252),
        (548, 306),
        (502, 318),
        (458, 294),
        (442, 260),
    ]
    r_thumb_mask = poly_mask((w, h), r_thumb_pts, feather=1.8)
    lh_mask = np.clip(lh_mask * (1.0 - r_thumb_mask), 0.0, 1.0)

    # Build Left Hand layer
    left_arr = arr.copy()
    left_arr[:, :, 3] = np.clip(lh_mask * 255.0, 0, 255)
    left_img = Image.fromarray(left_arr.astype(np.uint8), mode="RGBA")

    # Build Pistol + Right Hand layer (subtract left hand cleanly)
    right_arr = arr.copy()
    right_arr[:, :, 3] = np.clip(arr[:, :, 3] * (1.0 - lh_mask), 0, 255)
    # Completely zero the open left area (strictly left of pistol trigger/grip -> zero ghost hairline!)
    right_arr[:, :, 3] = np.where((xx_g < 452) & (yy_g > 138), 0.0, right_arr[:, :, 3])
    right_arr[:, :, 3] = np.where((xx_g < 490) & (yy_g > 325), 0.0, right_arr[:, :, 3])

    # Restore the matte black stippled polymer front-strap of the pistol grip where left fingertips sat!
    # Sample genuine stippled grip texture right next to it (x: 536..588, y: 360..540)
    grip_patch = arr[360:540, 536:586, :3]
    grip_patch_img = Image.fromarray(grip_patch.astype(np.uint8), mode="RGB").resize((54, 240), Image.Resampling.BILINEAR)
    gp_arr = np.array(grip_patch_img, dtype=np.float32) * 0.88  # slightly shaded front strap

    front_strap_pts = [
        (492, 310),
        (542, 312),
        (548, 554),
        (524, 560),
        (506, 534),
        (494, 420),
    ]
    strap_mask = poly_mask((w, h), front_strap_pts, feather=2.0)
    # Paint restored polymer grip strictly behind the existing right hand & grip alpha
    fill_area = strap_mask * np.clip(1.0 - (right_arr[:, :, 3] / 255.0), 0.0, 1.0)
    for y in range(308, 562):
        py = min(239, max(0, y - 310))
        for x in range(490, 552):
            m = fill_area[y, x]
            if m > 0.01:
                px = min(53, max(0, x - 492))
                right_arr[y, x, :3] = (
                    right_arr[y, x, :3] * (1.0 - m) + gp_arr[py, px] * m
                )
                right_arr[y, x, 3] = np.clip(right_arr[y, x, 3] + m * 255.0, 0, 255)

    # Also restore the crisp dark matte polymer trigger guard under-frame where the left thumb tip sat
    guard_pts = [
        (414, 108),
        (482, 146),
        (486, 224),
        (462, 222),
        (458, 166),
        (412, 128),
    ]
    guard_mask = poly_mask((w, h), guard_pts, feather=1.6)
    g_fill = guard_mask * np.clip(1.0 - (right_arr[:, :, 3] / 255.0), 0.0, 1.0)
    right_arr[:, :, 0] = right_arr[:, :, 0] * (1.0 - g_fill) + 28.0 * g_fill
    right_arr[:, :, 1] = right_arr[:, :, 1] * (1.0 - g_fill) + 30.0 * g_fill
    right_arr[:, :, 2] = right_arr[:, :, 2] * (1.0 - g_fill) + 34.0 * g_fill
    right_arr[:, :, 3] = np.clip(right_arr[:, :, 3] + g_fill * 255.0, 0, 255)

    right_img = Image.fromarray(np.clip(right_arr, 0, 255).astype(np.uint8), mode="RGBA")
    return right_img, left_img


def render_pistol_magazine(width: int = 92, height: int = 230, loaded: bool = True) -> Image.Image:
    """
    Renders a photorealistic matte blued-steel / polymer 9mm double-stack SIG P320 magazine
    matching the studio key lighting of the pistol photograph, with witness holes, floorplate,
    and gleaming golden-brass top 9mm cartridge when `loaded=True`.
    """
    mag = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(mag)

    # Slight tactical forward rake matching pistol grip angle
    body_pts = [(16, 24), (72, 18), (82, height - 24), (24, height - 18)]
    d.polygon(body_pts, fill=(32, 35, 42, 255))

    # Realistic directional studio shading across steel mag body (lit left bevel -> dark right face)
    arr = np.array(mag, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Brushed steel vertical sheen & subtle metallic grain
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 3.2, size=(height, width))
    u = (xx - 16.0) / max(1.0, width - 30.0)
    shade = 0.72 + 0.58 * np.exp(-((u - 0.28) / 0.22) ** 2) - 0.22 * np.clip(u - 0.55, 0.0, 1.0)
    for c, base_col in enumerate([38.0, 41.0, 48.0]):
        arr[:, :, c] = np.where(arr[:, :, 3] > 10, np.clip(base_col * shade + grain, 8, 240), 0.0)
    mag = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    d = ImageDraw.Draw(mag)

    # Crisp machined chamfer ridge down left edge of steel mag
    d.line([(24, 24), (32, height - 22)], fill=(96, 102, 114, 210), width=3)
    # Subtle side steel witness holes (round count indicators)
    for idx in range(4):
        hy = 62 + idx * 30
        hx = 56 + int(idx * 2.2)
        d.ellipse((hx - 3, hy - 3, hx + 3, hy + 3), fill=(12, 13, 16, 255), outline=(72, 76, 86, 200))
        if loaded:
            # Tiny golden brass glint peeking through witness holes
            d.ellipse((hx - 1.5, hy - 1.5, hx + 1.5, hy + 1.5), fill=(186, 152, 74, 220))

    # Heavy matte polymer floorplate basepad
    base_pts = [(14, height - 28), (86, height - 34), (90, height - 8), (18, height - 2)]
    d.polygon(base_pts, fill=(22, 23, 28, 255))
    d.line([(16, height - 27), (85, height - 33)], fill=(78, 82, 92, 220), width=2)

    # Top steel feed lips
    d.polygon([(18, 12), (66, 8), (72, 26), (16, 30)], fill=(48, 52, 60, 255))
    if loaded:
        # Gleaming 9mm FMJ copper-jacketed bullet nose & brass case resting in feed lips!
        d.ellipse((14, 4, 48, 22), fill=(198, 126, 62, 255))  # copper FMJ nose
        d.polygon([(34, 6), (66, 5), (66, 21), (34, 22)], fill=(208, 174, 88, 255))  # brass case
        d.line([(20, 10), (62, 9)], fill=(252, 236, 178, 220), width=2)  # metallic highlight
    else:
        # Dark empty follower inside feed lips
        d.polygon([(22, 12), (62, 10), (64, 22), (22, 24)], fill=(18, 20, 24, 255))

    return mag.filter(ImageFilter.GaussianBlur(radius=0.35))


def transform_layer(
    img: Image.Image,
    dx: float,
    dy: float,
    angle_deg: float,
    pivot: tuple[float, float],
    scale: float = 1.0,
) -> Image.Image:
    """Smooth high-quality affine/rotation placement around an anatomical pivot."""
    w, h = img.size
    if abs(scale - 1.0) > 1e-3:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        scaled = img.resize((nw, nh), Image.Resampling.LANCZOS)
        tmp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        px = int(round(pivot[0] * (1.0 - scale)))
        py = int(round(pivot[1] * (1.0 - scale)))
        tmp.paste(scaled, (px, py))
        img = tmp

    rot = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, center=pivot, expand=False)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(rot, (int(round(dx)), int(round(dy))))
    return out


def finalize_mobile_webp(img_960: Image.Image, out_path: Path, target_w: int = 720) -> int:
    """Downsizes cleanly to 720x508 with subtle outer 2.5% sleeve feather and exports fast mobile WebP."""
    w, h = img_960.size
    scale = target_w / float(w)
    nw = target_w
    nh = int(round(h * scale))
    resized = img_960.resize((nw, nh), Image.Resampling.LANCZOS)

    arr = np.array(resized, dtype=np.float32)
    edge_px = max(14, int(nw * 0.026))
    xs = np.arange(nw, dtype=np.float32)
    fade = np.minimum(np.clip(xs / float(edge_px), 0.0, 1.0), np.clip((nw - 1 - xs) / float(edge_px), 0.0, 1.0))
    arr[:, :, 3] = np.clip(arr[:, :, 3] * fade[None, :], 0, 255)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(out_path, format="WEBP", quality=86, method=6)
    return out_path.stat().st_size


def build_reload_sequence(base_960: Image.Image, fire_960: Image.Image) -> list[Image.Image]:
    """
    Synthesizes 6 distinct photographic reload keyframe poses (960x678) from the real
    SIG P320 + Hands layers so the player sees a genuine tactile tactical reload:
      Pose 1: Cant pistol + Left support hand breaks off grip downward; slide locked back
      Pose 2: Empty 9mm magazine ejects & drops cleanly from open magwell
      Pose 3: Left hand rises into frame holding a fresh loaded 9mm mag aligned to magwell
      Pose 4: Left hand slaps fresh mag firmly flush into the grip
      Pose 5: Left hand sweeps up to slide release / overhand rack; slide snaps forward into battery
      Pose 6: Left hand snaps back into locked two-handed isosceles grip leveling onto target
    """
    w, h = base_960.size
    right_closed, left_hand = split_hands_and_pistol(base_960)
    right_locked, _ = split_hands_and_pistol(fire_960)

    mag_empty = render_pistol_magazine(92, 224, loaded=False)
    mag_fresh = render_pistol_magazine(92, 224, loaded=True)

    # Anchor right-sleeve pivot deep near bottom-right corner & gently scale up during cant
    # so the right forearm ALWAYS exits 100% flush through the bottom edge (zero floating cuff gap!).
    r_pivot = (860.0, 678.0)
    l_pivot = (180.0, 678.0)

    def place_mag(mag_img: Image.Image, cx: float, cy: float, angle_deg: float, scale: float = 1.0) -> Image.Image:
        mw, mh = mag_img.size
        sw = max(1, int(round(mw * scale)))
        sh = max(1, int(round(mh * scale)))
        m_s = mag_img.resize((sw, sh), Image.Resampling.LANCZOS)
        m_r = m_s.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        layer.paste(m_r, (int(round(cx - m_r.width * 0.5)), int(round(cy - m_r.height * 0.5))))
        return layer

    frames: list[Image.Image] = []

    # POSE 1: Tactical cant (+12 deg CCW), slide locked back, left support hand breaks clearly away to lower-left
    p1_gun = transform_layer(right_locked, dx=8, dy=20, angle_deg=12.0, pivot=r_pivot, scale=1.06)
    p1_lh = transform_layer(left_hand, dx=-135, dy=145, angle_deg=-18.0, pivot=l_pivot)
    frames.append(Image.alpha_composite(p1_gun, p1_lh))

    # POSE 2: Empty 9mm magazine drops clearly out of the raised canted magwell! Left hand tucked low fetching fresh mag
    p2_gun = transform_layer(right_locked, dx=16, dy=-22, angle_deg=16.5, pivot=r_pivot, scale=1.09)
    p2_mag = place_mag(mag_empty, cx=552, cy=560, angle_deg=16.0, scale=1.05)
    p2_lh = transform_layer(left_hand, dx=-215, dy=215, angle_deg=-26.0, pivot=l_pivot)
    p2 = Image.alpha_composite(p2_mag, p2_gun)
    frames.append(Image.alpha_composite(p2, p2_lh))

    # POSE 3: Left hand rises into frame cradling fresh loaded 9mm magazine (brass round gleaming!) aligned under magwell
    p3_gun = transform_layer(right_locked, dx=14, dy=-24, angle_deg=15.0, pivot=r_pivot, scale=1.08)
    p3_mag = place_mag(mag_fresh, cx=542, cy=535, angle_deg=14.5, scale=1.04)
    p3_lh = transform_layer(left_hand, dx=-34, dy=142, angle_deg=-10.0, pivot=l_pivot)
    p3 = Image.alpha_composite(p3_mag, p3_gun)
    frames.append(Image.alpha_composite(p3, p3_lh))

    # POSE 4: Crisp upward magazine slap! Fresh mag seated flush into grip, left palm presses floorplate home
    p4_gun = transform_layer(right_locked, dx=8, dy=-12, angle_deg=11.5, pivot=r_pivot, scale=1.06)
    p4_mag = place_mag(mag_fresh, cx=552, cy=482, angle_deg=11.0, scale=1.0)
    p4_lh = transform_layer(left_hand, dx=18, dy=98, angle_deg=-4.0, pivot=l_pivot)
    p4 = Image.alpha_composite(p4_mag, p4_gun)
    frames.append(Image.alpha_composite(p4, p4_lh))

    # POSE 5: Left hand sweeps up onto slide serrations / slide-stop; steel slide snaps FORWARD into battery!
    p5_gun = transform_layer(right_closed, dx=4, dy=14, angle_deg=6.5, pivot=r_pivot, scale=1.03)
    p5_lh = transform_layer(left_hand, dx=12, dy=-22, angle_deg=6.0, pivot=l_pivot, scale=0.98)
    frames.append(Image.alpha_composite(p5_gun, p5_lh))

    # POSE 6: Smooth snap back into locked two-handed isosceles grip leveling directly onto target
    p6_gun = transform_layer(right_closed, dx=2, dy=6, angle_deg=2.0, pivot=r_pivot, scale=1.01)
    p6_lh = transform_layer(left_hand, dx=-10, dy=12, angle_deg=-2.0, pivot=l_pivot)
    frames.append(Image.alpha_composite(p6_gun, p6_lh))

    return frames


def build_contact_sheet(frames: list[tuple[str, Image.Image]], out_path: Path) -> None:
    """Exports a clean 4x2 contact sheet over a dark arena backdrop for immediate visual QA."""
    tw, th = 360, 254
    cols, rows = 4, 2
    sheet = Image.new("RGB", (tw * cols, th * rows), (14, 11, 26))
    bg = Image.new("RGBA", (tw, th), (18, 14, 34, 255))

    for idx, (label, img) in enumerate(frames[: cols * rows]):
        r = idx // cols
        c = idx % cols
        sm = img.resize((tw, th), Image.Resampling.LANCZOS)
        tile = Image.alpha_composite(bg, sm).convert("RGB")
        draw = ImageDraw.Draw(tile)
        draw.rectangle((6, 6, 152, 28), fill=(8, 6, 18))
        draw.text((12, 10), label, fill=(245, 248, 255))
        draw.rectangle((0, 0, tw - 1, th - 1), outline=(55, 48, 86), width=1)
        sheet.paste(tile, (c * tw, r * th))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idle", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--qa-out", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rgba = chroma_key_master(Image.open(args.idle))
    base_960 = crop_base_960(raw_rgba)
    fire_960 = build_slide_blowback(base_960, shift_dist=34.0)
    reload_frames = build_reload_sequence(base_960, fire_960)

    sizes: dict[str, int] = {}
    sizes["pistol-hands-idle.webp"] = finalize_mobile_webp(base_960, out_dir / "pistol-hands-idle.webp", target_w=720)
    sizes["pistol-hands-fire.webp"] = finalize_mobile_webp(fire_960, out_dir / "pistol-hands-fire.webp", target_w=720)

    qa_entries: list[tuple[str, Image.Image]] = [
        ("0: IDLE READY", base_960),
        ("1: FIRE BLOWBACK", fire_960),
    ]
    for i, rf in enumerate(reload_frames, start=1):
        fname = f"reload-{i}.webp"
        sizes[fname] = finalize_mobile_webp(rf, out_dir / fname, target_w=720)
        qa_entries.append((f"RELOAD {i}/6", rf))

    build_contact_sheet(qa_entries, Path(args.qa_out))

    print(
        json.dumps(
            {
                "frameDimensions": [720, int(round(base_960.height * (720.0 / base_960.width)))],
                "totalBytes": sum(sizes.values()),
                "files": sizes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
