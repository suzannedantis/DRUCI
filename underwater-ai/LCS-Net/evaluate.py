"""
Evaluation and Inference script for LCS-Net.
Performs full inference on validation dataset, computes quantitative metrics
(PSNR, SSIM, MSE, MAE) compared against ground truth references, benchmarks
against Raw Input and pure DCP baselines, and generates side-by-side visual comparisons.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from dcp import dehaze
from model import FusionModel

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/epoch_0100.pt")
    p.add_argument("--val_root", type=str, default=r"D:\Major Project\project_root\datasets\processed\lcs_net\uieb\val")
    p.add_argument("--output_dir", type=str, default="results/val_epoch_100")
    p.add_argument("--size", type=int, default=256, help="Resolution to test at (default 256)")
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--blocks_per_stage", type=int, default=2)
    p.add_argument("--save_comparisons", type=int, default=15, help="Number of visual comparison grids to save")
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


def create_comparison_panel(raw_arr, dcp_arr, restored_arr, gt_arr, psnr_val, ssim_val, name):
    """Create a 1x4 side-by-side comparison: [Raw Input | DCP Physics | LCS-Net (Epoch 100) | Ground Truth]."""
    h, w, _ = raw_arr.shape
    label_h = 32
    
    panel = Image.new("RGB", (w * 4, h + label_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(panel)
    
    panels = [
        ("Raw Input", raw_arr),
        ("DCP Physics", dcp_arr),
        (f"LCS-Net (PSNR: {psnr_val:.2f}dB, SSIM: {ssim_val:.3f})", restored_arr),
        ("Ground Truth Reference", gt_arr),
    ]
    
    for i, (title, arr) in enumerate(panels):
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        panel.paste(im, (i * w, label_h))
        # Draw text label
        draw.text((i * w + 10, 8), title, fill=(255, 255, 255))
        
    return panel


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device: {device}")
    
    val_root = Path(args.val_root)
    input_dir = val_root / "input"
    ref_dir = val_root / "reference"
    out_dir = Path(args.output_dir)
    restored_dir = out_dir / "restored"
    alpha_dir = out_dir / "alpha_maps"
    comp_dir = out_dir / "visual_comparisons"
    
    restored_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Model
    print(f"Loading checkpoint: {args.checkpoint}")
    model = FusionModel(base_ch=args.base_ch, blocks_per_stage=args.blocks_per_stage)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    
    files = sorted([f for f in input_dir.iterdir() if f.suffix.lower() in IMG_EXTENSIONS])
    print(f"Found {len(files)} validation images in {input_dir}")
    
    has_ref = ref_dir.exists()
    
    # Metric accumulators
    metrics_model = {"psnr": [], "ssim": [], "mse": [], "mae": []}
    metrics_raw = {"psnr": [], "ssim": [], "mse": [], "mae": []}
    metrics_dcp = {"psnr": [], "ssim": [], "mse": [], "mae": []}
    alpha_values = []
    
    per_image_results = []
    inference_times = []
    
    print("\nProcessing images...")
    with torch.no_grad():
        for idx, f in enumerate(files):
            t0 = time.time()
            raw_img = load_image(f, size=args.size)
            j_phys, t_map, _ = dehaze(raw_img)
            
            x = torch.from_numpy(raw_img).permute(2, 0, 1).unsqueeze(0).float().to(device)
            j_phys_t = torch.from_numpy(j_phys).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_map_t = torch.from_numpy(t_map).unsqueeze(0).unsqueeze(0).float().to(device)
            
            t_model_start = time.time()
            j_fused, info = model(x, j_phys_t, t_map_t)
            torch.cuda.synchronize() if device == "cuda" else None
            inference_times.append((time.time() - t_model_start) * 1000)
            
            restored_np = j_fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
            alpha_np = info["alpha"].squeeze(0).squeeze(0).cpu().numpy()
            alpha_values.append(float(np.mean(alpha_np)))
            
            # Save output images
            save_image(restored_np, restored_dir / f.name)
            save_image(np.repeat(alpha_np[:, :, None], 3, axis=2), alpha_dir / f.name)
            
            img_res = {"name": f.name, "alpha_mean": float(np.mean(alpha_np))}
            
            # Reference metrics
            ref_path = ref_dir / f.name
            if has_ref and ref_path.exists():
                gt_img = load_image(ref_path, size=args.size)
                
                # Model metrics
                p_m = psnr_fn(gt_img, np.clip(restored_np, 0, 1), data_range=1.0)
                s_m = ssim_fn(gt_img, np.clip(restored_np, 0, 1), channel_axis=2, data_range=1.0)
                mse_m = float(np.mean((gt_img - restored_np) ** 2))
                mae_m = float(np.mean(np.abs(gt_img - restored_np)))
                metrics_model["psnr"].append(p_m)
                metrics_model["ssim"].append(s_m)
                metrics_model["mse"].append(mse_m)
                metrics_model["mae"].append(mae_m)
                
                # Raw metrics
                p_raw = psnr_fn(gt_img, raw_img, data_range=1.0)
                s_raw = ssim_fn(gt_img, raw_img, channel_axis=2, data_range=1.0)
                metrics_raw["psnr"].append(p_raw)
                metrics_raw["ssim"].append(s_raw)
                metrics_raw["mse"].append(float(np.mean((gt_img - raw_img) ** 2)))
                metrics_raw["mae"].append(float(np.mean(np.abs(gt_img - raw_img))))
                
                # DCP metrics
                p_dcp = psnr_fn(gt_img, np.clip(j_phys, 0, 1), data_range=1.0)
                s_dcp = ssim_fn(gt_img, np.clip(j_phys, 0, 1), channel_axis=2, data_range=1.0)
                metrics_dcp["psnr"].append(p_dcp)
                metrics_dcp["ssim"].append(s_dcp)
                metrics_dcp["mse"].append(float(np.mean((gt_img - j_phys) ** 2)))
                metrics_dcp["mae"].append(float(np.mean(np.abs(gt_img - j_phys))))
                
                img_res.update({
                    "model_psnr": float(p_m), "model_ssim": float(s_m),
                    "raw_psnr": float(p_raw), "raw_ssim": float(s_raw),
                    "dcp_psnr": float(p_dcp), "dcp_ssim": float(s_dcp),
                    "delta_psnr": float(p_m - p_raw),
                    "delta_ssim": float(s_m - s_raw)
                })
                
                # Save visual comparisons for sample images
                if idx < args.save_comparisons or (idx % (max(1, len(files) // args.save_comparisons)) == 0):
                    comp_panel = create_comparison_panel(raw_img, j_phys, restored_np, gt_img, p_m, s_m, f.name)
                    comp_panel.save(comp_dir / f"compare_{f.stem}.png")
            
            per_image_results.append(img_res)
            
            if (idx + 1) % 15 == 0 or (idx + 1) == len(files):
                print(f"  [{idx + 1:2d}/{len(files)}] processed {f.name} | "
                      f"PSNR: {metrics_model['psnr'][-1]:.2f} dB | SSIM: {metrics_model['ssim'][-1]:.4f} | "
                      f"Alpha: {alpha_values[-1]:.3f}")

    ckpt_name = Path(args.checkpoint).stem
    # Aggregated Summary
    summary = {
        "checkpoint": args.checkpoint,
        "num_images": len(files),
        "avg_model_inference_time_ms": float(np.mean(inference_times)),
        "alpha_gate": {
            "mean": float(np.mean(alpha_values)),
            "std": float(np.std(alpha_values)),
            "min": float(np.min(alpha_values)),
            "max": float(np.max(alpha_values)),
        }
    }
    
    if has_ref:
        summary["benchmarks"] = {
            "Raw_Baseline": {
                "PSNR_dB": float(np.mean(metrics_raw["psnr"])),
                "SSIM": float(np.mean(metrics_raw["ssim"])),
                "MSE": float(np.mean(metrics_raw["mse"])),
                "MAE": float(np.mean(metrics_raw["mae"])),
            },
            "DCP_Physics": {
                "PSNR_dB": float(np.mean(metrics_dcp["psnr"])),
                "SSIM": float(np.mean(metrics_dcp["ssim"])),
                "MSE": float(np.mean(metrics_dcp["mse"])),
                "MAE": float(np.mean(metrics_dcp["mae"])),
            },
            f"LCS_Net_{ckpt_name}": {
                "PSNR_dB": float(np.mean(metrics_model["psnr"])),
                "SSIM": float(np.mean(metrics_model["ssim"])),
                "MSE": float(np.mean(metrics_model["mse"])),
                "MAE": float(np.mean(metrics_model["mae"])),
            },
            "Gain_Over_Raw": {
                "Delta_PSNR_dB": float(np.mean(metrics_model["psnr"]) - np.mean(metrics_raw["psnr"])),
                "Delta_SSIM": float(np.mean(metrics_model["ssim"]) - np.mean(metrics_raw["ssim"])),
            },
            "Gain_Over_DCP": {
                "Delta_PSNR_dB": float(np.mean(metrics_model["psnr"]) - np.mean(metrics_dcp["psnr"])),
                "Delta_SSIM": float(np.mean(metrics_model["ssim"]) - np.mean(metrics_dcp["ssim"])),
            }
        }

    # Save summary report
    with open(out_dir / "evaluation_summary.json", "w") as f_json:
        json.dump(summary, f_json, indent=4)
    with open(out_dir / "per_image_results.json", "w") as f_json:
        json.dump(per_image_results, f_json, indent=4)

    print("\n" + "=" * 65)
    print("                     EVALUATION REPORT")
    print("=" * 65)
    print(f" Checkpoint:               {args.checkpoint}")
    print(f" Test Set Size:            {len(files)} images (UIEB validation set)")
    print(f" Avg Neural Forward Pass:  {summary['avg_model_inference_time_ms']:.2f} ms")
    print(f" Fusion Alpha Gate (Mean): {summary['alpha_gate']['mean']:.4f} (range: [{summary['alpha_gate']['min']:.3f}, {summary['alpha_gate']['max']:.3f}])")
    print("-" * 65)
    if has_ref:
        b = summary["benchmarks"]
        m_key = f"LCS_Net_{ckpt_name}"
        print(f" Method              |  PSNR (dB)  |   SSIM   |   MSE    |   MAE    ")
        print(f" --------------------|-------------|----------|----------|----------")
        print(f" Raw Degraded Input  |   {b['Raw_Baseline']['PSNR_dB']:6.2f}    |  {b['Raw_Baseline']['SSIM']:.4f}  |  {b['Raw_Baseline']['MSE']:.4f}  |  {b['Raw_Baseline']['MAE']:.4f} ")
        print(f" Pure DCP (Physics)  |   {b['DCP_Physics']['PSNR_dB']:6.2f}    |  {b['DCP_Physics']['SSIM']:.4f}  |  {b['DCP_Physics']['MSE']:.4f}  |  {b['DCP_Physics']['MAE']:.4f} ")
        print(f" LCS-Net ({ckpt_name:10s})|   {b[m_key]['PSNR_dB']:6.2f}    |  {b[m_key]['SSIM']:.4f}  |  {b[m_key]['MSE']:.4f}  |  {b[m_key]['MAE']:.4f} ")
        print("-" * 65)
        print(f" Gain over Raw:      + {b['Gain_Over_Raw']['Delta_PSNR_dB']:.2f} dB PSNR | +{b['Gain_Over_Raw']['Delta_SSIM']:.4f} SSIM")
        print(f" Gain over DCP:      + {b['Gain_Over_DCP']['Delta_PSNR_dB']:.2f} dB PSNR | +{b['Gain_Over_DCP']['Delta_SSIM']:.4f} SSIM")
    print("=" * 65)
    print(f"\nOutputs saved:")
    print(f" - Restored Images:      {restored_dir}")
    print(f" - Alpha Gating Maps:    {alpha_dir}")
    print(f" - Visual Comparisons:   {comp_dir}")
    print(f" - Summary JSON:         {out_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()
