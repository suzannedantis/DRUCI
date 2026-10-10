# ml/evaluation/metrics.py
import numpy as np
import torch
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def compute_psnr_ssim(original: np.ndarray,
                       restored: np.ndarray) -> dict:
    """
    PSNR: Higher is better. Target: > 22dB (good), > 28dB (excellent)
    SSIM: Range [0,1]. Target: > 0.8 (good)
    """
    # Convert to float [0,1]
    orig_f = original.astype(np.float32) / 255.0
    rest_f = restored.astype(np.float32) / 255.0
    
    psnr = peak_signal_noise_ratio(orig_f, rest_f, data_range=1.0)
    ssim = structural_similarity(orig_f, rest_f, 
                                   multichannel=True, 
                                   channel_axis=2,
                                   data_range=1.0)
    return {"PSNR": float(round(psnr, 3)), "SSIM": float(round(ssim, 4))}

def compute_uiqm(image: np.ndarray) -> float:
    """
    UIQM: Underwater Image Quality Measure (no reference needed!)
    Combines: colorfulness + sharpness + contrast
    Range: higher = better underwater image quality
    """
    img = image.astype(np.float32) / 255.0
    
    # UICM (color measure)
    rg = img[:,:,0] - img[:,:,1]
    yb = 0.5*(img[:,:,0] + img[:,:,1]) - img[:,:,2]
    uicm = -0.0268 * np.sqrt(np.mean(rg**2) + np.mean(yb**2)) + \
             0.1586 * (np.std(rg) + np.std(yb))
    
    # UISM (sharpness measure) — via Sobel
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    uism = np.mean(np.sqrt(sobel_x**2 + sobel_y**2))
    
    # UIConM (contrast measure)
    uiconm = np.std(gray) / (np.mean(gray) + 1e-6)
    
    # Combined UIQM (published weights)
    uiqm = 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm
    return round(float(uiqm), 4)

def compute_metrics(original: np.ndarray, restored: np.ndarray) -> dict:
    """Combined metrics for pipeline output."""
    try:
        psnr_ssim = compute_psnr_ssim(original, restored)
    except Exception:
        psnr_ssim = {"PSNR": None, "SSIM": None}
    
    try:
        uiqm = compute_uiqm(restored)
    except Exception:
        uiqm = None
    
    return {
        "PSNR": psnr_ssim.get("PSNR"),
        "SSIM": psnr_ssim.get("SSIM"),
        "UIQM": uiqm
    }