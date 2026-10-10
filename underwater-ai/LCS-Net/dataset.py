"""
Dataset loader for Option B.

Expects a directory layout of:
    data_root/
        input/        # degraded underwater images (e.g. WB+CLAHE-preprocessed)
        reference/     # paired ground-truth / reference restorations (optional
                        # -- see `require_reference` below)

Filenames must match between input/ and reference/ (e.g. input/0001.png and
reference/0001.png).

For unpaired custom-collected data with no reference yet, set
require_reference=False -- the dataset will still run DCP and return
j_phys/t_map so you can train with just the color-anchor term (see
losses.py) until references exist.

DCP (dcp.dehaze) is deterministic and non-learned, so we compute it once
here and cache the result to disk next to the input images (as .npz) --
this avoids re-running the classical dehaze every epoch, which is the one
part of this pipeline that isn't free.
"""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from dcp import dehaze


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_image(path: Path, size: int = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


class PairedUnderwaterDataset(Dataset):
    def __init__(self, data_root: str, size: int = 256, require_reference: bool = True,
                 cache_dcp: bool = True, augment: bool = True):
        self.data_root = Path(data_root)
        self.input_dir = self.data_root / "input"
        self.ref_dir = self.data_root / "reference"
        self.size = size
        self.require_reference = require_reference
        self.cache_dcp = cache_dcp
        self.augment = augment

        self.files = sorted([
            f for f in os.listdir(self.input_dir)
            if Path(f).suffix.lower() in IMG_EXTENSIONS
        ])
        if len(self.files) == 0:
            raise FileNotFoundError(f"No images found under {self.input_dir}")

        if self.require_reference:
            missing = [f for f in self.files if not (self.ref_dir / f).exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} input image(s) have no matching reference file "
                    f"in {self.ref_dir}, e.g. {missing[0]}. Set require_reference=False "
                    f"if you're training on unpaired/reference-free data."
                )

        if self.cache_dcp:
            self.cache_dir = self.data_root / "_dcp_cache"
            self.cache_dir.mkdir(exist_ok=True)

    def __len__(self):
        return len(self.files)

    def _get_physics_branch(self, fname: str, img: np.ndarray):
        """Run (or load cached) DCP dehaze for this image."""
        if not self.cache_dcp:
            j_phys, t_map, _ = dehaze(img)
            return j_phys, t_map

        cache_path = self.cache_dir / (Path(fname).stem + ".npz")
        if cache_path.exists():
            data = np.load(cache_path)
            return data["j_phys"], data["t_map"]

        j_phys, t_map, _ = dehaze(img)
        np.savez_compressed(cache_path, j_phys=j_phys, t_map=t_map)
        return j_phys, t_map

    def __getitem__(self, idx: int):
        fname = self.files[idx]
        img = _load_image(self.input_dir / fname, size=self.size)

        j_phys, t_map = self._get_physics_branch(fname, img)
        # DCP was run at native resolution before any resize mismatch --
        # guard against size drift if cache was built at a different size.
        if j_phys.shape[:2] != (self.size, self.size):
            j_phys, t_map, _ = dehaze(img)

        gt = None
        if self.require_reference:
            gt = _load_image(self.ref_dir / fname, size=self.size)

        if self.augment:
            # synchronized flip/rotation across all tensors, matching the
            # augmentation style used in the underlying LCS-Net paper
            k = np.random.randint(0, 4)
            flip = np.random.rand() < 0.5
            img, j_phys, t_map, gt = self._augment(img, j_phys, t_map, gt, k, flip)

        sample = {
            "input": torch.from_numpy(img.copy()).permute(2, 0, 1).float(),
            "j_phys": torch.from_numpy(j_phys.copy()).permute(2, 0, 1).float(),
            "t_map": torch.from_numpy(t_map.copy()).unsqueeze(0).float(),
            "fname": fname,
        }
        if gt is not None:
            sample["gt"] = torch.from_numpy(gt.copy()).permute(2, 0, 1).float()
        return sample

    @staticmethod
    def _augment(img, j_phys, t_map, gt, k, flip):
        def tf(a):
            a = np.rot90(a, k, axes=(0, 1))
            if flip:
                a = np.flip(a, axis=1)
            return a

        img = tf(img)
        j_phys = tf(j_phys)
        t_map = tf(t_map)
        if gt is not None:
            gt = tf(gt)
        return img, j_phys, t_map, gt


if __name__ == "__main__":
    # Smoke test: build a tiny fake paired dataset on disk and load one batch.
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    (tmp / "input").mkdir()
    (tmp / "reference").mkdir()

    rng = np.random.default_rng(0)
    for i in range(3):
        fake_in = (rng.uniform(0, 1, (64, 64, 3)) * 255).astype(np.uint8)
        fake_ref = (rng.uniform(0, 1, (64, 64, 3)) * 255).astype(np.uint8)
        Image.fromarray(fake_in).save(tmp / "input" / f"{i:04d}.png")
        Image.fromarray(fake_ref).save(tmp / "reference" / f"{i:04d}.png")

    ds = PairedUnderwaterDataset(str(tmp), size=64, require_reference=True)
    sample = ds[0]
    assert sample["input"].shape == (3, 64, 64)
    assert sample["j_phys"].shape == (3, 64, 64)
    assert sample["t_map"].shape == (1, 64, 64)
    assert sample["gt"].shape == (3, 64, 64)
    print("dataset.py smoke test passed. dataset size:", len(ds))

    shutil.rmtree(tmp)
