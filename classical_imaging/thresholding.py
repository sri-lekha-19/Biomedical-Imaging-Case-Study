"""Part 4: turn a grayscale image into a boolean mask."""
import numpy as np
from skimage import filters


def otsu_mask(img):
    """Return (mask, threshold) using one global Otsu threshold.

    Uses the lab's rule, I >= T. scikit-image's own convention is I > T, so
    pixels exactly equal to T are foreground here and background there.
    """
    threshold = filters.threshold_otsu(img)
    return img >= threshold, threshold


def adaptive_mask(img, block_size=51, offset=-5):
    """Compare each pixel with (local weighted mean - offset).

    Bright objects on a dark background need a NEGATIVE offset: it lifts the
    threshold above the local background.
    """
    return img >= filters.threshold_local(img, block_size=block_size, offset=offset)


def simulate_uneven_illumination(img, left=1.4, right=0.4):
    """Multiply by a horizontal gradient, bright on the left by default."""
    gradient = np.linspace(left, right, img.shape[1])
    return np.clip(img * gradient[np.newaxis, :], 0, 255).astype(np.uint8)
