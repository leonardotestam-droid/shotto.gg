"""
One-Command Plug-and-Play Importer for Nano Banana 3 Generated Weapon Poses.

Drop your Nano Banana 3 green-screen (#00FF00) outputs into a folder named:
  - pose-0.(png|jpg|webp)  -> pistol-hands-idle.webp
  - pose-1.(png|jpg|webp)  -> pistol-hands-fire.webp
  - pose-2.(png|jpg|webp)  -> reload-1.webp
  - pose-3.(png|jpg|webp)  -> reload-2.webp
  - pose-4.(png|jpg|webp)  -> reload-3.webp
  - pose-5.(png|jpg|webp)  -> reload-4.webp
  - pose-6.(png|jpg|webp)  -> reload-5.webp
  - pose-7.(png|jpg|webp)  -> reload-6.webp

Then run:
  python poc/scripts/import_nanobanana_poses.py --in-dir poc/raw-poses --out-dir poc/public/assets/weapon

It performs border-seeded chroma-key + Keylight green-spill suppression (preserving interior green
tritium sights!), shared bottom-flush framing across all 8 poses, and exports 720x508 mobile WebPs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from build_weapon_poses import chroma_key_master, finalize_mobile_webp

POSE_MAP: list[tuple[str, str]] = [
    ("pose-0", "pistol-hands-idle.webp"),
    ("pose-1", "pistol-hands-fire.webp"),
    ("pose-2", "reload-1.webp"),
    ("pose-3", "reload-2.webp"),
    ("pose-4", "reload-3.webp"),
    ("pose-5", "reload-4.webp"),
    ("pose-6", "reload-5.webp"),
    ("pose-7", "reload-6.webp"),
]


def find_pose_file(in_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = in_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", default="poc/public/assets/weapon")
    parser.add_argument("--width", type=int, default=720)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[tuple[str, Image.Image]] = []
    for stem, out_name in POSE_MAP:
        src = find_pose_file(in_dir, stem)
        if not src:
            continue
        rgba = chroma_key_master(Image.open(src))
        loaded.append((out_name, rgba))

    if not loaded:
        raise SystemExit(f"Nessun file pose-0..pose-7 trovato in {in_dir}")

    # Normalize all frames to identical canvas size & shared bottom-flush crop box so zero jump occurs!
    ref_size = loaded[0][1].size
    union_fg = np.zeros((ref_size[1], ref_size[0]), dtype=bool)
    aligned_imgs: list[tuple[str, Image.Image]] = []
    for out_name, rgba in loaded:
        if rgba.size != ref_size:
            rgba = rgba.resize(ref_size, Image.Resampling.LANCZOS)
        union_fg |= np.array(rgba)[:, :, 3] > 20
        aligned_imgs.append((out_name, rgba))

    ys, xs = np.where(union_fg)
    h, w = union_fg.shape
    x0 = max(0, int(xs.min()) - 10)
    x1 = min(w, int(xs.max()) + 10)
    y0 = max(0, int(ys.min()) - 14)
    y1 = h  # Strictly flush to bottom border

    report: dict[str, int] = {}
    for out_name, rgba in aligned_imgs:
        cropped = rgba.crop((x0, y0, x1, y1))
        report[out_name] = finalize_mobile_webp(cropped, out_dir / out_name, target_w=args.width)

    print(json.dumps({"cropBox": [x0, y0, x1, y1], "imported": report}, indent=2))


if __name__ == "__main__":
    main()
