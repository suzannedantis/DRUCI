"""
Run the trained Option-B model on a folder of raw images and save restored
outputs (plus optionally the alpha gating map, for debugging/inspection).

Usage:
    python inference.py --checkpoint checkpoints/best.pt \
        --input_dir /path/to/raw_images --output_dir /path/to/restored \
        --save_alpha
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dcp import dehaze
from model import FusionModel


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--input_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--size", type=int, default=None,
                    help="Resize inputs to this square size. Omit to run at native resolution.")
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--blocks_per_stage", type=int, default=2)
    p.add_argument("--save_alpha", action="store_true",
                    help="Also save the gating alpha map as a grayscale image "
                         "(bright = leaning on the physics branch).")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def load_image(path: Path, size: int = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


def save_image(arr: np.ndarray, path: Path):
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = FusionModel(base_ch=args.base_ch, blocks_per_stage=args.blocks_per_stage)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_alpha:
        (out_dir / "alpha_maps").mkdir(exist_ok=True)

    files = sorted([f for f in in_dir.iterdir() if f.suffix.lower() in IMG_EXTENSIONS])
    print(f"Found {len(files)} images in {in_dir}")

    with torch.no_grad():
        for f in files:
            img = load_image(f, size=args.size)
            j_phys, t_map, _ = dehaze(img)

            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device)
            j_phys_t = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_map_t = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(device)

            j_fused, info = model(x, j_phys_t, t_map_t)

            out_np = j_fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
            save_image(out_np, out_dir / f.name)

            if args.save_alpha:
                alpha_np = info["alpha"].squeeze(0).squeeze(0).cpu().numpy()
                save_image(np.repeat(alpha_np[:, :, None], 3, axis=2), out_dir / "alpha_maps" / f.name)

            print(f"  restored: {f.name}")

    print(f"Done. Restored images written to {out_dir}")


if __name__ == "__main__":
    main()
