"""
Classical Dark Channel Prior (DCP) dehazing.

This is the "physics branch" of the fusion architecture. It is NOT learned —
no parameters, no training — which is the point: it can't hallucinate color,
so it acts as a reliable anchor for the diagnostic color-fidelity requirement
in coral health restoration.

Reference: He, Sun, Tang, "Single Image Haze Removal Using Dark Channel
Prior", CVPR 2009 / TPAMI 2011.

All functions operate on a single HxWx3 float image in [0, 1] (RGB).
Batch usage is handled at the dataset level (see dataset.py), since this
runs on CPU and is cheap (tens of milliseconds per image).
"""

import numpy as np
import cv2


def get_dark_channel(img: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """Per-pixel minimum over color channels, then minimum-filtered over a
    local patch. img: HxWx3 float in [0,1]."""
    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_channel, kernel)
    return dark


def estimate_atmospheric_light(img: np.ndarray, dark_channel: np.ndarray,
                                top_percent: float = 0.001) -> np.ndarray:
    """Pick the brightest pixels (by dark-channel value) among the top
    `top_percent` fraction, then take the pixel with highest input
    brightness among those as the atmospheric light estimate A (3,)."""
    h, w = dark_channel.shape
    num_pixels = h * w
    num_top = max(int(num_pixels * top_percent), 1)

    flat_dark = dark_channel.reshape(num_pixels)
    flat_img = img.reshape(num_pixels, 3)

    indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    top_pixels = flat_img[indices]
    brightness = top_pixels.sum(axis=1)
    A = top_pixels[np.argmax(brightness)]
    return A.astype(np.float32)


def estimate_transmission(img: np.ndarray, A: np.ndarray, omega: float = 0.95,
                           patch_size: int = 15) -> np.ndarray:
    """Estimate the raw transmission map t(x,y) via the dark channel of the
    atmospheric-light-normalized image."""
    normalized = img / np.clip(A, 1e-6, None)[None, None, :]
    dark = get_dark_channel(normalized, patch_size)
    t = 1.0 - omega * dark
    return t.astype(np.float32)


def refine_transmission(img: np.ndarray, t: np.ndarray, radius: int = 40,
                         eps: float = 1e-3) -> np.ndarray:
    """Guided-filter refinement of the transmission map using the (grayscale)
    input image as the guide, to recover edges the box/erode filter above
    smeared. Falls back to a simple box-filter refinement if the
    cv2.ximgproc guided filter isn't available (opencv-contrib not
    installed)."""
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    try:
        refined = cv2.ximgproc.guidedFilter(gray, t.astype(np.float32), radius, eps)
        return refined
    except AttributeError:
        # opencv-contrib not installed -- fall back to a Gaussian blur, which
        # is a weaker but still reasonable edge-preserving-ish smoothing.
        return cv2.GaussianBlur(t, (0, 0), sigmaX=radius / 4.0)


def dehaze(img: np.ndarray, patch_size: int = 15, omega: float = 0.95,
           t0: float = 0.1, refine: bool = True) -> tuple:
    """Full DCP pipeline.

    Args:
        img: HxWx3 float32 in [0, 1], RGB.
        t0: lower bound on transmission to avoid division blow-up.
        refine: whether to guided-filter refine the transmission map.

    Returns:
        J: HxWx3 float32 dehazed image, clipped to [0, 1].
        t: HxWx1 float32 refined transmission map (same t used in J).
        A: (3,) float32 estimated atmospheric light.
    """
    img = img.astype(np.float32)
    dark = get_dark_channel(img, patch_size)
    A = estimate_atmospheric_light(img, dark)
    t = estimate_transmission(img, A, omega, patch_size)
    if refine:
        t = refine_transmission(img, t)
    t_clipped = np.clip(t, t0, 1.0)

    J = (img - A[None, None, :]) / t_clipped[:, :, None] + A[None, None, :]
    J = np.clip(J, 0.0, 1.0).astype(np.float32)
    return J, t_clipped.astype(np.float32), A


if __name__ == "__main__":
    # Smoke test on a synthetic hazy image.
    rng = np.random.default_rng(0)
    fake = rng.uniform(0.2, 0.8, size=(64, 64, 3)).astype(np.float32)
    haze = np.ones_like(fake) * 0.75
    hazy = fake * 0.6 + haze * 0.4
    J, t, A = dehaze(hazy)
    assert J.shape == (64, 64, 3)
    assert t.shape == (64, 64)
    assert A.shape == (3,)
    print("dcp.py smoke test passed:", J.shape, t.shape, A.shape, A)
