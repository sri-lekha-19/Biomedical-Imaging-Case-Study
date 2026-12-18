"""Part 2: intensity transforms (no explicit use of neighbouring pixels,
except CLAHE, whose mapping is computed per tile)."""
import numpy as np
from skimage import exposure


def simulate_low_contrast(img, gain=0.3, offset=60, noise_sd=4, seed=42):
    """Simulate a badly calibrated microscope: gain * I + offset + noise."""
    noise = np.random.default_rng(seed).normal(0, noise_sd, img.shape)
    return np.clip(img * gain + offset + noise, 0, 255).astype(np.uint8)


def stretch_contrast(img, low=2, high=98):
    """Map the [low, high] percentiles linearly to [0, 255], as uint8.

    Percentiles resist outliers. The maths is done in float because uint8
    wraps around instead of going negative.
    """
    p_low, p_high = np.percentile(img, [low, high])
    if p_high == p_low:
        raise ValueError("Image has no contrast between the chosen percentiles")
    scaled = (img.astype(float) - p_low) * 255 / (p_high - p_low)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def gamma_correct(img, gamma):
    """Apply I ** gamma to a uint8 image scaled to [0, 1]."""
    return (img.astype(np.float32) / 255) ** gamma


def equalise(img):
    """Global histogram equalisation; output in [0, 1]."""
    return exposure.equalize_hist(img)


def clahe(img, clip_limit=0.02):
    """Contrast-limited adaptive histogram equalisation; output in [0, 1]."""
    return exposure.equalize_adapthist(img, clip_limit=clip_limit)
