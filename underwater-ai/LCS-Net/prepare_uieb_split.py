import os
import random
from pathlib import Path

def prepare_split(
    raw_dir: str = r"D:\Major Project\project_root\datasets\raw\UIEB\raw-890",
    ref_dir: str = r"D:\Major Project\project_root\datasets\raw\UIEB\reference-890",
    out_dir: str = r"D:\Major Project\project_root\datasets\processed\lcs_net\uieb",
    train_count: int = 800,
    seed: int = 42
):
    raw_path = Path(raw_dir)
    ref_path = Path(ref_dir)
    out_path = Path(out_dir)

    train_in = out_path / "train" / "input"
    train_ref = out_path / "train" / "reference"
    val_in = out_path / "val" / "input"
    val_ref = out_path / "val" / "reference"

    for p in [train_in, train_ref, val_in, val_ref]:
        p.mkdir(parents=True, exist_ok=True)

    # List all matched files
    raw_files = set(os.listdir(raw_path))
    ref_files = set(os.listdir(ref_path))
    matched = sorted(list(raw_files & ref_files))

    print(f"Total matched pairs found: {len(matched)}")
    rng = random.Random(seed)
    rng.shuffle(matched)

    train_files = matched[:train_count]
    val_files = matched[train_count:]

    print(f"Assigning {len(train_files)} to train and {len(val_files)} to val...")

    def link_or_copy(src, dst):
        if not dst.exists():
            try:
                os.link(src, dst)
            except Exception:
                import shutil
                shutil.copy2(src, dst)

    for f in train_files:
        link_or_copy(raw_path / f, train_in / f)
        link_or_copy(ref_path / f, train_ref / f)

    for f in val_files:
        link_or_copy(raw_path / f, val_in / f)
        link_or_copy(ref_path / f, val_ref / f)

    print("Dataset preparation complete:")
    print(f"  Train: {len(os.listdir(train_in))} input, {len(os.listdir(train_ref))} reference")
    print(f"  Val:   {len(os.listdir(val_in))} input, {len(os.listdir(val_ref))} reference")

if __name__ == "__main__":
    prepare_split()
