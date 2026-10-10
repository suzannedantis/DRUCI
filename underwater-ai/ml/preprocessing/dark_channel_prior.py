# ml/preprocessing/dark_channel_prior.py
import numpy as np
import cv2

def get_dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """
    Compute the dark channel of an underwater image.
    Dark channel = min over color channels + local patch minimum.
    """
    # Min over RGB channels
    min_channel = np.min(image, axis=2)
    # Min filtering (erosion) over local patch
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (patch_size, patch_size)
    )
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

def estimate_atmospheric_light(image: np.ndarray, dark_channel: np.ndarray,
                                top_percent: float = 0.001) -> np.ndarray:
    """
    Pick top 0.1% brightest pixels in dark channel.
    Use their location to pick highest intensity in original image.
    """
    h, w = dark_channel.shape
    num_pixels = int(h * w * top_percent)
    flat_dark = dark_channel.flatten()
    flat_indices = np.argsort(flat_dark)[-num_pixels:]
    
    flat_image = image.reshape(-1, 3)
    bright_pixels = flat_image[flat_indices]
    atmospheric_light = np.max(bright_pixels, axis=0)
    return atmospheric_light

def estimate_transmission_map(image: np.ndarray, atmospheric_light: np.ndarray,
                               omega: float = 0.95, patch_size: int = 15) -> np.ndarray:
    """
    t(x) = 1 - omega * dark_channel(I(x)/A)
    omega < 1 retains slight haze for naturalness
    """
    normalized = image / (atmospheric_light + 1e-6)
    normalized = np.clip(normalized, 0, 1)
    dark = get_dark_channel(normalized, patch_size)
    transmission = 1.0 - omega * dark
    return np.clip(transmission, 0.1, 1.0)  # Clamp minimum to avoid div/zero

def recover_scene_radiance(image: np.ndarray, transmission: np.ndarray,
                            atmospheric_light: np.ndarray,
                            t0: float = 0.1) -> np.ndarray:
    """
    J(x) = (I(x) - A) / max(t(x), t0) + A
    """
    transmission_3c = np.stack([transmission]*3, axis=2)
    radiance = (image - atmospheric_light) / np.maximum(transmission_3c, t0) + atmospheric_light
    return np.clip(radiance, 0, 1)

def preprocess_underwater_image(image_path: str) -> dict:
    """Full DCP pipeline. Returns dict with all intermediate outputs."""
    image = cv2.imread(image_path).astype(np.float32) / 255.0
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    dark_channel = get_dark_channel(image)
    atm_light = estimate_atmospheric_light(image, dark_channel)
    transmission = estimate_transmission_map(image, atm_light)
    restored = recover_scene_radiance(image, transmission, atm_light)
    
    return {
        "original": image,
        "dark_channel": dark_channel,
        "transmission_map": transmission,
        "atmospheric_light": atm_light,
        "dcp_restored": restored
    }