"""Part 3: spatial filtering (each output depends on a neighbourhood)."""
import numpy as np
import scipy.ndimage as ndi
from skimage import filters


def add_noise(img, gaussian_sd=18, impulse_fraction=0.02, seed=0):
    """Add Gaussian noise, then pepper (0) and salt (255) pixels."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, gaussian_sd, img.shape)
    u = rng.random(img.shape)
    noisy[u < impulse_fraction] = 0
    noisy[u > 1 - impulse_fraction] = 255
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_smooth(img, sigma=1.0):
    """Gaussian blur, keeping the original intensity scale (float output)."""
    return filters.gaussian(img, sigma=sigma, preserve_range=True)


def median_smooth(img, size=3):
    """Median filter: robust to isolated extreme pixels. Float output."""
    return ndi.median_filter(img, size=size).astype(float)


def sobel_magnitude(img):
    """First-derivative edge strength; peaks at an edge."""
    return filters.sobel(img)


def laplacian(img):
    """Second derivative; changes sign at an edge, so it needs float input."""
    return ndi.laplace(img.astype(float))
