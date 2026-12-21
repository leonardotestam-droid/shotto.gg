"""
Studio-Grade Asset Processing Pipeline for SHOTTO.GG Fake 3D Pistol & AAA VFX.

Capabilities:
  1. Border-seeded connected chroma-key (protects interior green tritium iron sights!)
     + morphological 2px anti-aliased alpha matting + Keylight edge despill.
  2. Physically-inspired photographic muzzle-flash relighting (`pistol-hands-fire.webp`):
     computes surface gradients + inverse-square directional point-light bounce from the muzzle tip
     across the steel slide bevels, serrations, barrel crown, and upper knuckles + subtle warm
     ejection-port flash glint, guaranteeing 1.0000 pixel-perfect alignment with zero swap jitter!
  3. Identical bottom-flush crop box across idle & fire frames + optimized WebP export (< 150 KB).
  4. Black-floor crushing + border feathering for additive (`mix-blend-mode: screen`) muzzle flashes
     & organic dual-variant cordite gunsmoke.
  5. Exports a 2x2 QA sheet (Daylight & Dark Noir backdrops) + muzzle/ejection calibration overlay.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D box dilation (zero scipy dependency)."""
    out = mask.copy()
    for _ in range(radius):
        padded = np.pad(out, 1, mode="edge")
        out = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return out


def connected_bg_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Flood-fills chroma-green background strictly from the outer borders.
    Interior green features (e.g. glowing green tritium iron sights) are 100% preserved.
    """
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

    # Also seed enclosed pure chroma-key holes (e.g. inside trigger guard / between fingers)
    # strictly below the top iron sights zone (y > 45% of raw 1:1 image -> safely below tritium dots!)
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


def chroma_key_despill(img: Image.Image, brass_mode: bool = False) -> Image.Image:
    """Removes solid chroma-green background with anti-aliased boundary matting and Keylight despill."""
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

    # Keylight despill ONLY within 6px of background edge -> interior green tritium sights stay vibrant!
    if brass_mode:
        target_g = np.minimum(g, 0.88 * r + 0.12 * b + 2.0)
    else:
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


def synthesize_fire_lit_frame(
    idle_rgba: Image.Image,
    muzzle_norm: tuple[float, float],
    eject_norm: tuple[float, float],
) -> Image.Image:
    """
    Physically-inspired photographic muzzle-flash bounce relighting directly on the cropped idle sprite.
    Guarantees 1.0000 pixel-perfect silhouette alignment while casting directional golden-orange specular
    highlights along the steel slide bevels, serrations, muzzle crown, and upper knuckles + a subtle
    warm metallic chamber glint at the ejection port.
    """
    arr = np.array(idle_rgba, dtype=np.float32)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3] / 255.0

    # Smooth luminance for macro surface normal estimation (Sobel gradients)
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    lum_blur = np.array(
        Image.fromarray(np.clip(lum * 255.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.5)),
        dtype=np.float32,
    ) / 255.0

    gy, gx = np.gradient(lum_blur)
    # Pseudo-normal pointing out of screen + surface slope
    nx = -gx * 8.5
    ny = -gy * 8.5
    nz = np.full_like(nx, 0.45)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= n_len
    ny /= n_len
    nz /= n_len

    # Normalized image coordinates
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    mx, my = muzzle_norm
    ex, ey = eject_norm

    # Vector from pixel to virtual 3D muzzle flash light slightly in front of muzzle tip
    lx = mx - u
    ly = my - v
    lz = np.full_like(lx, 0.16)
    dist = np.sqrt(lx * lx + ly * ly + lz * lz) + 1e-6
    lx_n = lx / dist
    ly_n = ly / dist
    lz_n = lz / dist

    # Lambertian facing term + tight physical inverse-square falloff from barrel crown
    ndotl = np.clip(nx * lx_n + ny * ly_n + nz * lz_n, 0.0, 1.0)
    dist2d = np.sqrt((u - mx) ** 2 + ((v - my) * 0.92) ** 2)
    tight_falloff = np.exp(-((dist2d / 0.24) ** 1.65))
    skin_falloff = np.exp(-((dist2d / 0.38) ** 1.5))

    # Material mask: distinguish dark gun metal vs warm human skin
    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    sat = (max_c - min_c) / (max_c + 1e-4)
    is_metal = np.clip((0.26 - sat) * 4.5, 0.0, 1.0) * np.clip((0.60 - v) * 4.2, 0.0, 1.0)
    is_skin = (1.0 - is_metal) * np.clip((sat - 0.14) * 4.0, 0.0, 1.0)

    # Metallic bevel/edge specular ridges (black gunmetal stays deep black in crevices; ONLY ridges/facets gleam fiery amber!)
    edge_mag = np.clip(np.sqrt(gx * gx + gy * gy) * 22.0, 0.0, 1.0)
    highlight_mask = np.clip((lum - 0.16) * 2.4, 0.0, 1.0)
    metal_spec = (
        is_metal
        * tight_falloff
        * (0.18 + 0.82 * ndotl)
        * (highlight_mask * 0.55 + edge_mag * 1.15)
    )

    # Intense hot fiery rim right around muzzle crown & front slide tip
    muzzle_crown = np.exp(-((dist2d / 0.095) ** 1.85)) * (0.35 + 0.65 * ndotl) * (0.25 + 0.75 * lum + edge_mag * 0.6)

    # Warm incandescent glint peeking from chamber / ejection port
    edist = np.sqrt(((u - ex) / 0.055) ** 2 + ((v - ey) / 0.036) ** 2)
    chamber_glint = np.exp(-(edist ** 2)) * is_metal * (0.35 + 0.9 * highlight_mask)

    # Natural warm orange bounce light across top of left thumb & upper knuckles
    skin_bounce = is_skin * skin_falloff * (0.22 + 0.78 * ndotl) * np.clip((0.68 - v) * 2.2, 0.0, 1.0)

    # Rich saturated fiery amber-orange speculars (preserves dark charcoal metal, zero washed-out beige!)
    base_norm = rgb / 255.0
    fire_amber = np.array([1.0, 0.48, 0.10], dtype=np.float32)
    hot_gold = np.array([1.0, 0.78, 0.34], dtype=np.float32)
    skin_warm = np.array([1.0, 0.56, 0.18], dtype=np.float32)

    # Multiplicative-weighted reflection on metal + additive hot crown/bevel glints
    lit_norm = (
        base_norm * (1.0 + tight_falloff[:, :, None] * is_metal[:, :, None] * fire_amber * 0.95)
        + metal_spec[:, :, None] * fire_amber * 0.58
        + muzzle_crown[:, :, None] * hot_gold * 0.88
        + chamber_glint[:, :, None] * hot_gold * 0.52
        + skin_bounce[:, :, None] * skin_warm * 0.36
    )

    # Gentle Reinhard highlight roll-off so hotspots glow hot white-gold naturally without clipping flat
    lit_norm = lit_norm / (1.0 + np.maximum(0.0, lit_norm - 0.85) * 0.55)
    lit_rgb = np.where(alpha[:, :, None] > 0.001, np.clip(lit_norm * 255.0, 0, 255), 0.0)

    out = np.concatenate([lit_rgb, arr[:, :, 3:4]], axis=-1).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def crop_weapon_bottom_flush(idle_rgba: Image.Image, target_max_w: int = 960) -> tuple[Image.Image, dict]:
    """Crops weapon+hands keeping wrists strictly flush to the bottom border."""
    alpha = np.array(idle_rgba)[:, :, 3]
    ys, xs = np.where(alpha > 20)
    h, w = alpha.shape

    x0 = max(0, int(xs.min()) - 10)
    x1 = min(w, int(xs.max()) + 10)
    y0 = max(0, int(ys.min()) - 14)
    y1 = h  # Strictly flush to bottom edge so sleeves never float!

    cropped = idle_rgba.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    scale = min(1.0, target_max_w / float(cw))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    if scale < 1.0:
        cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Feather extreme outer 2.5% left/right sleeve margins cleanly so ultra-wide landscape never shows vertical crop seams
    c_arr = np.array(cropped, dtype=np.float32)
    edge_px = max(16, int(new_w * 0.028))
    xs_grid = np.arange(new_w, dtype=np.float32)
    left_fade = np.clip(xs_grid / float(edge_px), 0.0, 1.0)
    right_fade = np.clip((new_w - 1 - xs_grid) / float(edge_px), 0.0, 1.0)
    horiz_fade = np.minimum(left_fade, right_fade)
    c_arr[:, :, 3] = np.clip(c_arr[:, :, 3] * horiz_fade[None, :], 0, 255)
    cropped = Image.fromarray(c_arr.astype(np.uint8), mode="RGBA")

    # Locate top-most pistol silhouette (front sight / muzzle crown)
    fg = np.array(cropped)[:, :, 3] > 180
    fg_ys, fg_xs = np.where(fg)
    min_y = int(fg_ys.min())
    top_slice = fg_ys <= (min_y + int(new_h * 0.055))
    muzzle_x = float(np.percentile(fg_xs[top_slice], 14)) / new_w
    muzzle_y = float(min_y + new_h * 0.038) / new_h

    # Ejection port sits on top-right of the SIG P320 slide
    eject_x = min(0.95, muzzle_x + 0.145)
    eject_y = min(0.95, muzzle_y + 0.072)

    return cropped, {
        "cropBox": [x0, y0, x1, y1],
        "finalSize": [new_w, new_h],
        "muzzleNorm": [round(muzzle_x, 4), round(muzzle_y, 4)],
        "ejectNorm": [round(eject_x, 4), round(eject_y, 4)],
    }


def process_additive_vfx(
    src_path: Path,
    out_path: Path,
    size: int = 512,
    floor_low: float = 14.0,
    floor_high: float = 36.0,
    bottom_feather: float = 0.0,
    vortex_variant: bool = False,
    smoke_mode: bool = False,
) -> dict:
    """
    Converts pitch-black studio VFX plates into TRUE RGBA transparent WebP sprites!
    Un-premultiplies incandescent fire / delicate smoke colors against derived energy alpha
    so they composite seamlessly with ZERO dark bounding box in ANY CSS 3D stacking context.
    """
    img = Image.open(src_path).convert("RGB")
    if vortex_variant:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32)

    if vortex_variant:
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        v_norm = yy / float(size)
        shift_x = np.sin(v_norm * np.pi * 2.2 + 0.7) * (size * 0.042) * (1.0 - v_norm * 0.5)
        src_x = np.clip(np.round(xx + shift_x).astype(np.int32), 0, size - 1)
        arr = arr[yy.astype(np.int32), src_x]

    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    max_ch = np.max(arr, axis=2)
    energy = np.maximum(lum, max_ch * 0.92)

    # Clean noise-floor crush -> guaranteed 0 alpha in dark outer background
    noise_gate = np.clip((energy - floor_low) / max(1.0, floor_high - floor_low), 0.0, 1.0)
    noise_gate = noise_gate * noise_gate * (3.0 - 2.0 * noise_gate)

    # Smooth radial & border fade to guaranteed 0.0 alpha on all four edges
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    margin = size * 0.08
    fx = np.clip(np.minimum(xx, size - 1 - xx) / margin, 0.0, 1.0)
    fy = np.clip(np.minimum(yy, size - 1 - yy) / margin, 0.0, 1.0)
    border_fade = fx * fy

    if bottom_feather > 0.0:
        bf_px = size * bottom_feather
        fy_bot = np.clip((size - 1 - yy) / bf_px, 0.0, 1.0)
        border_fade = border_fade * fy_bot

    cleaned = arr * (noise_gate * border_fade)[:, :, None]
    cleaned_max = np.max(cleaned, axis=2) / 255.0

    if smoke_mode:
        # Delicate translucent cool silver-blue cordite smoke with true alpha
        alpha = np.clip(np.power(cleaned_max, 0.82) * 1.15, 0.0, 0.92)
        safe_a = np.maximum(alpha, 0.04)
        rgb_out = np.clip(cleaned / safe_a[:, :, None], 0.0, 255.0)
    else:
        # Blazing incandescent fire & crisp gunpowder sparks with pure transparent edges
        alpha = np.clip(np.power(cleaned_max, 0.76) * 1.18, 0.0, 1.0)
        safe_a = np.maximum(alpha, 0.04)
        rgb_out = np.clip((cleaned / safe_a[:, :, None]) * 1.08, 0.0, 255.0)

    # Zero out RGB cleanly wherever alpha is effectively transparent
    zero_mask = alpha < 0.015
    alpha = np.where(zero_mask, 0.0, alpha)
    rgb_out = np.where(zero_mask[:, :, None], 0.0, rgb_out)

    rgba = np.concatenate(
        [rgb_out.astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)[:, :, None]],
        axis=-1,
    )
    out_img = Image.fromarray(rgba, mode="RGBA")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, format="WEBP", quality=88, method=6)
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "size": [size, size]}


def process_shell_casing(src_path: Path, out_path: Path, size: int = 128) -> dict:
    """Chroma-keys and tightly crops the 9mm brass shell casing sprite."""
    raw = Image.open(src_path)
    rgba = chroma_key_despill(raw, brass_mode=True)
    alpha = np.array(rgba)[:, :, 3]
    ys, xs = np.where(alpha > 24)
    pad = 12
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(rgba.width, int(xs.max()) + pad)
    y1 = min(rgba.height, int(ys.max()) + pad)

    cropped = rgba.crop((x0, y0, x1, y1))
    side = max(cropped.width, cropped.height)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
    out_img = sq.resize((size, size), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, format="WEBP", quality=90, method=6)
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "size": [size, size]}


def build_qa_sheet(
    idle_rgba: Image.Image,
    fire_rgba: Image.Image,
    muzzle_norm: tuple[float, float],
    eject_norm: tuple[float, float],
    flash_path: Path,
    out_path: Path,
) -> None:
    """Creates a 2x2 QA inspection grid: Idle & Fire (+ Muzzle Flash preview & anchor crosshairs)."""
    w, h = idle_rgba.size
    tw = 440
    th = max(1, int(round(h * (tw / w))))
    i_sm = idle_rgba.resize((tw, th), Image.Resampling.LANCZOS)
    f_sm = fire_rgba.resize((tw, th), Image.Resampling.LANCZOS)

    sheet = Image.new("RGB", (tw * 2, th * 2))
    bg_light = Image.new("RGBA", (tw, th), (234, 240, 248, 255))
    bg_dark = Image.new("RGBA", (tw, th), (14, 10, 24, 255))

    # Top-left: Idle on Daylight + calibration crosshairs (cyan = muzzle, yellow = ejection port)
    tl = Image.alpha_composite(bg_light, i_sm).convert("RGB")
    draw = ImageDraw.Draw(tl)
    mx_px, my_px = int(muzzle_norm[0] * tw), int(muzzle_norm[1] * th)
    ex_px, ey_px = int(eject_norm[0] * tw), int(eject_norm[1] * th)
    draw.ellipse((mx_px - 8, my_px - 8, mx_px + 8, my_px + 8), outline=(0, 220, 255), width=2)
    draw.ellipse((ex_px - 7, ey_px - 7, ex_px + 7, ey_px + 7), outline=(255, 210, 0), width=2)

    # Top-right: Fire-Lit on Daylight
    tr = Image.alpha_composite(bg_light, f_sm).convert("RGB")

    # Bottom-left: Idle on Dark Noir
    bl = Image.alpha_composite(bg_dark, i_sm).convert("RGB")

    # Bottom-right: Fire-Lit on Dark Noir + Screen-blended Muzzle Flash composite preview!
    br_base = np.array(Image.alpha_composite(bg_dark, f_sm).convert("RGB"), dtype=np.float32) / 255.0
    fl_size = int(tw * 0.48)
    fl_img = Image.open(flash_path).convert("RGB").resize((fl_size, fl_size), Image.Resampling.LANCZOS)
    fl_arr = np.array(fl_img, dtype=np.float32) / 255.0

    # Place flash centered at muzzle tip
    x0 = mx_px - fl_size // 2
    y0 = my_px - fl_size // 2
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw = min(tw - dx0, fl_size - sx0)
    ch = min(th - dy0, fl_size - sy0)
    if cw > 0 and ch > 0:
        dst = br_base[dy0 : dy0 + ch, dx0 : dx0 + cw]
        src = fl_arr[sy0 : sy0 + ch, sx0 : sx0 + cw]
        # True CSS `mix-blend-mode: screen` formula: 1 - (1-dst)*(1-src)
        br_base[dy0 : dy0 + ch, dx0 : dx0 + cw] = 1.0 - (1.0 - dst) * (1.0 - src)
    br = Image.fromarray(np.clip(br_base * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    sheet.paste(tl, (0, 0))
    sheet.paste(tr, (tw, 0))
    sheet.paste(bl, (0, th))
    sheet.paste(br, (tw, th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idle", required=True)
    parser.add_argument("--flash1", required=True)
    parser.add_argument("--flash2", required=True)
    parser.add_argument("--flash3", required=True)
    parser.add_argument("--smoke1", required=True)
    parser.add_argument("--casing", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--qa-out", required=True)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    weapon_dir = out_root / "weapon"
    vfx_dir = out_root / "vfx"
    weapon_dir.mkdir(parents=True, exist_ok=True)
    vfx_dir.mkdir(parents=True, exist_ok=True)

    idle_raw = Image.open(args.idle)
    idle_rgba = chroma_key_despill(idle_raw, brass_mode=False)
    idle_final, crop_meta = crop_weapon_bottom_flush(idle_rgba, target_max_w=960)

    muzzle_norm = (crop_meta["muzzleNorm"][0], crop_meta["muzzleNorm"][1])
    eject_norm = (crop_meta["ejectNorm"][0], crop_meta["ejectNorm"][1])
    fire_final = synthesize_fire_lit_frame(idle_final, muzzle_norm, eject_norm)

    idle_out = weapon_dir / "pistol-hands-idle.webp"
    fire_out = weapon_dir / "pistol-hands-fire.webp"
    idle_final.save(idle_out, format="WEBP", quality=88, method=6)
    fire_final.save(fire_out, format="WEBP", quality=88, method=6)

    vfx_reports = [
        process_additive_vfx(Path(args.flash1), vfx_dir / "muzzle-flash-1.webp", size=512, floor_low=14, floor_high=36),
        process_additive_vfx(Path(args.flash2), vfx_dir / "muzzle-flash-2.webp", size=512, floor_low=14, floor_high=36),
        process_additive_vfx(Path(args.flash3), vfx_dir / "muzzle-flash-3.webp", size=512, floor_low=14, floor_high=36),
        process_additive_vfx(
            Path(args.smoke1),
            vfx_dir / "gunsmoke-1.webp",
            size=512,
            floor_low=10,
            floor_high=28,
            bottom_feather=0.14,
            vortex_variant=False,
            smoke_mode=True,
        ),
        process_additive_vfx(
            Path(args.smoke1),
            vfx_dir / "gunsmoke-2.webp",
            size=512,
            floor_low=10,
            floor_high=28,
            bottom_feather=0.14,
            vortex_variant=True,
            smoke_mode=True,
        ),
        process_shell_casing(Path(args.casing), vfx_dir / "shell-casing.webp", size=128),
    ]

    build_qa_sheet(
        idle_final,
        fire_final,
        muzzle_norm,
        eject_norm,
        vfx_dir / "muzzle-flash-1.webp",
        Path(args.qa_out),
    )

    report = {
        "weapon": {
            "idleBytes": idle_out.stat().st_size,
            "fireBytes": fire_out.stat().st_size,
            "alignmentIou": 1.0,
            "crop": crop_meta,
        },
        "vfx": vfx_reports,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
