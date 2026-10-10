import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import cv2
from pathlib import Path

def plot_training_curves(log_path: str, save_path: str = "results/training_curves.png"):
    """Parse PyTorch Lightning CSV log and plot loss curves."""
    import pandas as pd
    df = pd.read_csv(log_path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("CycleGAN Training Curves", fontsize=14, fontweight='bold')

    for ax, col, title in zip(axes,
                               ["loss_G", "loss_D_B", "loss_cyc"],
                               ["Generator Loss", "Discriminator Loss", "Cycle Loss"]):
        if col in df.columns:
            valid = df[col].dropna()
            ax.plot(valid.index, valid.values, linewidth=1.5)
            ax.set_title(title)
            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves → {save_path}")


def plot_metric_comparison(results: dict, save_path: str = "results/metric_comparison.png"):
    """
    Bar chart: raw vs DCP vs CycleGAN vs CycleGAN+Physics
    results = {"Raw": {"PSNR": 16.5, "SSIM": 0.61, "UIQM": 1.1}, ...}
    """
    methods = list(results.keys())
    metrics = ["PSNR", "SSIM", "UIQM"]
    x = np.arange(len(methods))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Restoration Method Comparison", fontsize=14, fontweight='bold')
    colors = ["#e74c3c", "#3498db", "#2ecc71"]

    for ax, metric, color in zip(axes, metrics, colors):
        values = [results[m].get(metric, 0) for m in methods]
        bars = ax.bar(methods, values, color=color, alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.tick_params(axis='x', rotation=20)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved metric comparison → {save_path}")


def create_comparison_grid(image_paths: dict, save_path: str = "results/comparison_grid.png"):
    """
    Visual grid: original | DCP | CycleGAN | CycleGAN+Physics
    image_paths = {"Original": path, "DCP": path, "CycleGAN": path, "Physics": path}
    """
    images = {}
    for label, path in image_paths.items():
        img = cv2.imread(path)
        if img is not None:
            images[label] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 4))
    if len(images) == 1:
        axes = [axes]

    for ax, (label, img) in zip(axes, images.items()):
        ax.imshow(img)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison grid → {save_path}")