"""
Full Comprehensive Evaluation Benchmark for LCS-Net (Epoch 150).
Evaluates:
- Raw Input Baseline
- Pure DCP Physics Baseline
- LCS-Net (Epoch 100 Checkpoint)
- LCS-Net (Epoch 150 Checkpoint)
- LCS-Net (Best Validation Checkpoint)
- Ground Truth Reference

Metrics:
- PSNR (Peak Signal-to-Noise Ratio, dB)
- SSIM (Structural Similarity Index)
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)
- UCIQE (Underwater Color Image Quality Evaluation)
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn


def compute_uciqe(rgb_float: np.ndarray) -> float:
    """Compute UCIQE (Underwater Color Image Quality Evaluation)."""
    lab = rgb2lab(rgb_float)
    l = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    chroma = np.sqrt(a**2 + b**2)
    sigma_c = np.std(chroma)
    con_l = float(np.percentile(l, 99) - np.percentile(l, 1))
    sat = chroma / (np.sqrt(chroma**2 + l**2) + 1e-8)
    mu_s = np.mean(sat)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def main():
    val_in = Path(r"D:\Major Project\project_root\datasets\processed\lcs_net\uieb\val\input")
    val_ref = Path(r"D:\Major Project\project_root\datasets\processed\lcs_net\uieb\val\reference")
    res_ep100 = Path(r"results\val_epoch_100\restored")
    res_ep150 = Path(r"results\val_epoch_150\restored")
    res_best = Path(r"results\val_best\restored")
    out_dir = Path(r"results\full_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in val_in.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    print(f"Benchmarking {len(files)} validation images on Epoch 150...")

    records = []
    methods = ["raw", "dcp", "epoch100", "epoch150", "best", "gt"]
    stats = {m: {"psnr": [], "ssim": [], "mse": [], "mae": [], "uciqe": []} for m in methods}

    from dcp import dehaze

    for idx, f in enumerate(files):
        # Load images
        raw_pil = Image.open(f).convert("RGB").resize((256, 256), Image.BILINEAR)
        gt_pil = Image.open(val_ref / f.name).convert("RGB").resize((256, 256), Image.BILINEAR)
        ep100_pil = Image.open(res_ep100 / f.name).convert("RGB")
        ep150_pil = Image.open(res_ep150 / f.name).convert("RGB")
        best_pil = Image.open(res_best / f.name).convert("RGB")

        raw_np = np.asarray(raw_pil).astype(np.float32) / 255.0
        gt_np = np.asarray(gt_pil).astype(np.float32) / 255.0
        ep100_np = np.asarray(ep100_pil).astype(np.float32) / 255.0
        ep150_np = np.asarray(ep150_pil).astype(np.float32) / 255.0
        best_np = np.asarray(best_pil).astype(np.float32) / 255.0

        # Compute pure DCP
        j_phys, _, _ = dehaze(raw_np)
        dcp_np = np.clip(j_phys, 0.0, 1.0)

        images = {
            "raw": raw_np,
            "dcp": dcp_np,
            "epoch100": ep100_np,
            "epoch150": ep150_np,
            "best": best_np,
            "gt": gt_np
        }

        # Calculate metrics
        row = {"name": f.name}
        for m, arr in images.items():
            uciqe_val = compute_uciqe(arr)
            stats[m]["uciqe"].append(uciqe_val)
            row[f"{m}_uciqe"] = uciqe_val

            if m != "gt":
                p = psnr_fn(gt_np, np.clip(arr, 0, 1), data_range=1.0)
                s = ssim_fn(gt_np, np.clip(arr, 0, 1), channel_axis=2, data_range=1.0)
                mse = float(np.mean((gt_np - arr) ** 2))
                mae = float(np.mean(np.abs(gt_np - arr)))
                stats[m]["psnr"].append(p)
                stats[m]["ssim"].append(s)
                stats[m]["mse"].append(mse)
                stats[m]["mae"].append(mae)
                row[f"{m}_psnr"] = float(p)
                row[f"{m}_ssim"] = float(s)

        records.append(row)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(files):
            print(f"  Processed [{idx + 1}/{len(files)}] images")

    # Aggregate summaries
    summary = {}
    for m in methods:
        summary[m] = {
            "uciqe_mean": float(np.mean(stats[m]["uciqe"])),
            "uciqe_std": float(np.std(stats[m]["uciqe"])),
        }
        if m != "gt":
            summary[m].update({
                "psnr_mean": float(np.mean(stats[m]["psnr"])),
                "ssim_mean": float(np.mean(stats[m]["ssim"])),
                "mse_mean": float(np.mean(stats[m]["mse"])),
                "mae_mean": float(np.mean(stats[m]["mae"])),
            })

    # Save full JSON
    with open(out_dir / "full_benchmark_summary.json", "w") as f_out:
        json.dump({"summary": summary, "per_image": records}, f_out, indent=4)

    # Generate an interactive HTML visual inspection gallery
    html_content = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>LCS-Net Underwater Restoration Evaluation Gallery - Epoch 150</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; margin: 0; }
h1 { font-size: 24px; margin-bottom: 8px; color: #38bdf8; }
.subtitle { color: #94a3b8; margin-bottom: 24px; font-size: 14px; }
.table-container { overflow-x: auto; margin-bottom: 36px; background: #1e293b; border-radius: 12px; padding: 16px; border: 1px solid #334155; }
table { width: 100%; border-collapse: collapse; text-align: left; }
th, td { padding: 12px 16px; border-bottom: 1px solid #334155; font-size: 14px; }
th { color: #38bdf8; font-weight: 600; }
tr:hover { background: #33415544; }
.best-badge { background: #0284c7; color: white; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; }
.gallery-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(760px, 1fr)); gap: 24px; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; overflow: hidden; padding: 16px; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; font-weight: 600; font-size: 14px; }
.card-img-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }
.img-box { text-align: center; font-size: 12px; color: #94a3b8; }
.img-box img { width: 100%; border-radius: 6px; border: 1px solid #475569; }
.img-label { margin-top: 4px; font-weight: 500; }
</style>
</head>
<body>
<h1>🌊 LCS-Net: Deep Physics-Guided Underwater Restoration</h1>
<div class="subtitle">Complete Evaluation & Comparative Benchmarks on UIEB Validation Set (90 images) | <b>Evaluated on Epoch 150 Weights</b></div>

<div class="table-container">
<table>
<thead>
<tr>
<th>Evaluation Method</th>
<th>PSNR (dB) ↑</th>
<th>SSIM ↑</th>
<th>MSE ↓</th>
<th>MAE ↓</th>
<th>UCIQE (Perceptual) ↑</th>
<th>Status</th>
</tr>
</thead>
<tbody>
<tr>
<td><b>Raw Degraded Input</b></td>
<td>""" + f"{summary['raw']['psnr_mean']:.2f}" + """</td>
<td>""" + f"{summary['raw']['ssim_mean']:.4f}" + """</td>
<td>""" + f"{summary['raw']['mse_mean']:.4f}" + """</td>
<td>""" + f"{summary['raw']['mae_mean']:.4f}" + """</td>
<td>""" + f"{summary['raw']['uciqe_mean']:.2f}" + """</td>
<td>Baseline</td>
</tr>
<tr>
<td><b>Pure DCP (Physics)</b></td>
<td>""" + f"{summary['dcp']['psnr_mean']:.2f}" + """</td>
<td>""" + f"{summary['dcp']['ssim_mean']:.4f}" + """</td>
<td>""" + f"{summary['dcp']['mse_mean']:.4f}" + """</td>
<td>""" + f"{summary['dcp']['mae_mean']:.4f}" + """</td>
<td>""" + f"{summary['dcp']['uciqe_mean']:.2f}" + """</td>
<td>Non-learned prior</td>
</tr>
<tr>
<td><b>LCS-Net (Epoch 100)</b></td>
<td>""" + f"{summary['epoch100']['psnr_mean']:.2f}" + """</td>
<td>""" + f"{summary['epoch100']['ssim_mean']:.4f}" + """</td>
<td>""" + f"{summary['epoch100']['mse_mean']:.4f}" + """</td>
<td>""" + f"{summary['epoch100']['mae_mean']:.4f}" + """</td>
<td>""" + f"{summary['epoch100']['uciqe_mean']:.2f}" + """</td>
<td>Checkpoint 100</td>
</tr>
<tr style="background: #0284c722;">
<td><b>LCS-Net (Epoch 150)</b></td>
<td><b>""" + f"{summary['epoch150']['psnr_mean']:.2f}" + """</b></td>
<td><b>""" + f"{summary['epoch150']['ssim_mean']:.4f}" + """</b></td>
<td><b>""" + f"{summary['epoch150']['mse_mean']:.4f}" + """</b></td>
<td><b>""" + f"{summary['epoch150']['mae_mean']:.4f}" + """</b></td>
<td><b>""" + f"{summary['epoch150']['uciqe_mean']:.2f}" + """</b></td>
<td><span class="best-badge">EVALUATED (EPOCH 150)</span></td>
</tr>
<tr>
<td><b>LCS-Net (Best Checkpoint)</b></td>
<td>""" + f"{summary['best']['psnr_mean']:.2f}" + """</td>
<td>""" + f"{summary['best']['ssim_mean']:.4f}" + """</td>
<td>""" + f"{summary['best']['mse_mean']:.4f}" + """</td>
<td>""" + f"{summary['best']['mae_mean']:.4f}" + """</td>
<td>""" + f"{summary['best']['uciqe_mean']:.2f}" + """</td>
<td>Min Val Loss</td>
</tr>
<tr>
<td><b>Ground Truth Reference</b></td>
<td>—</td>
<td>—</td>
<td>—</td>
<td>—</td>
<td>""" + f"{summary['gt']['uciqe_mean']:.2f}" + """</td>
<td>Target Oracle</td>
</tr>
</tbody>
</table>
</div>

<h2>Visual Comparison Gallery (Epoch 150)</h2>
<div class="gallery-grid">
"""

    # Add sample cards to gallery
    for item in records[:16]:
        fn = item["name"]
        psnr_150 = item.get("epoch150_psnr", 0.0)
        ssim_150 = item.get("epoch150_ssim", 0.0)
        raw_p = item.get("raw_psnr", 0.0)
        delta_p = psnr_150 - raw_p

        html_content += f"""
<div class="card">
  <div class="card-header">
    <span>{fn}</span>
    <span>Epoch 150: <b style="color:#38bdf8">{psnr_150:.2f} dB</b> (+{delta_p:.2f} dB) | SSIM: <b>{ssim_150:.4f}</b></span>
  </div>
  <div class="card-img-row">
    <div class="img-box">
      <img src="../../project_root/datasets/processed/lcs_net/uieb/val/input/{fn}">
      <div class="img-label">Raw Input</div>
    </div>
    <div class="img-box">
      <img src="../val_epoch_150/alpha_maps/{fn}">
      <div class="img-label">Alpha Gate Map</div>
    </div>
    <div class="img-box">
      <img src="../val_epoch_100/restored/{fn}">
      <div class="img-label" style="color:#94a3b8">Epoch 100</div>
    </div>
    <div class="img-box">
      <img src="../val_epoch_150/restored/{fn}">
      <div class="img-label" style="color:#38bdf8; font-weight:bold">Epoch 150</div>
    </div>
    <div class="img-box">
      <img src="../../project_root/datasets/processed/lcs_net/uieb/val/reference/{fn}">
      <div class="img-label" style="color:#34d399">Ground Truth</div>
    </div>
  </div>
</div>
"""

    html_content += """
</div>
</body>
</html>
"""
    with open(out_dir / "gallery.html", "w", encoding="utf-8") as f_html:
        f_html.write(html_content)

    print("\n" + "=" * 70)
    print("        CONSOLIDATED BENCHMARK REPORT: EPOCH 150 EVALUATION")
    print("=" * 70)
    print(f" Target Checkpoint:      checkpoints/epoch_0150.pt")
    print(f" Dataset:                UIEB Validation Split (90 paired images)")
    print(f" Native Testing Size:    256x256")
    print("-" * 70)
    print(f" Method              | PSNR (dB) |  SSIM   |   MSE    |   MAE    |  UCIQE  ")
    print(f" --------------------|-----------|---------|----------|----------|---------")
    print(f" Raw Degraded Input  |   {summary['raw']['psnr_mean']:5.2f}   | {summary['raw']['ssim_mean']:.4f}  |  {summary['raw']['mse_mean']:.4f}  |  {summary['raw']['mae_mean']:.4f}  |  {summary['raw']['uciqe_mean']:5.2f}  ")
    print(f" Pure DCP (Physics)  |   {summary['dcp']['psnr_mean']:5.2f}   | {summary['dcp']['ssim_mean']:.4f}  |  {summary['dcp']['mse_mean']:.4f}  |  {summary['dcp']['mae_mean']:.4f}  |  {summary['dcp']['uciqe_mean']:5.2f}  ")
    print(f" LCS-Net (Epoch 100) |   {summary['epoch100']['psnr_mean']:5.2f}   | {summary['epoch100']['ssim_mean']:.4f}  |  {summary['epoch100']['mse_mean']:.4f}  |  {summary['epoch100']['mae_mean']:.4f}  |  {summary['epoch100']['uciqe_mean']:5.2f}  ")
    print(f" LCS-Net (Epoch 150) |   {summary['epoch150']['psnr_mean']:5.2f}   | {summary['epoch150']['ssim_mean']:.4f}  |  {summary['epoch150']['mse_mean']:.4f}  |  {summary['epoch150']['mae_mean']:.4f}  |  {summary['epoch150']['uciqe_mean']:5.2f}  ")
    print(f" LCS-Net (Best Ckpt) |   {summary['best']['psnr_mean']:5.2f}   | {summary['best']['ssim_mean']:.4f}  |  {summary['best']['mse_mean']:.4f}  |  {summary['best']['mae_mean']:.4f}  |  {summary['best']['uciqe_mean']:5.2f}  ")
    print(f" Ground Truth Ref    |     —     |    —    |    —     |    —     |  {summary['gt']['uciqe_mean']:5.2f}  ")
    print("-" * 70)
    delta_p = summary['epoch150']['psnr_mean'] - summary['raw']['psnr_mean']
    delta_s = summary['epoch150']['ssim_mean'] - summary['raw']['ssim_mean']
    delta_u = summary['epoch150']['uciqe_mean'] - summary['raw']['uciqe_mean']
    print(f" Net Gain at Ep 150: +{delta_p:.2f} dB PSNR | +{delta_s:.4f} SSIM | +{delta_u:.2f} UCIQE")
    print("=" * 70)
    print(f"\nSaved:")
    print(f" - Benchmark JSON:   {out_dir / 'full_benchmark_summary.json'}")
    print(f" - Visual Gallery:   {out_dir / 'gallery.html'}")


if __name__ == "__main__":
    main()
