"""Part 5: clean a boolean mask using shape."""
import inspect

import numpy as np
from skimage import morphology
from skimage.morphology import closing, disk, opening

from .metrics import dice

_HAS_MAX_SIZE = "max_size" in inspect.signature(
    morphology.remove_small_objects).parameters


def remove_small(mask, min_size):
    """Drop objects with fewer than `min_size` pixels.

    scikit-image 0.26 replaced `min_size` (removes < n) with `max_size`
    (removes <= n), hence the minus one.
    """
    mask = np.asarray(mask, bool)
    if _HAS_MAX_SIZE:
        return morphology.remove_small_objects(mask, max_size=min_size - 1)
    return morphology.remove_small_objects(mask, min_size=min_size)


def open_close(mask, open_r=2, close_r=3):
    """Opening removes specks, then closing fills small holes."""
    return closing(opening(mask, disk(open_r)), disk(close_r))


def clean_mask(mask, open_r=2, close_r=3, min_size=30):
    """Remove small objects, then open, then close."""
    return open_close(remove_small(mask, min_size), open_r, close_r)


def corrupt_mask(mask, flip_fraction=0.025, n_holes=40, seed=7):
    """Flip random pixels and punch 6x6 holes, to test the cleaning step."""
    rng = np.random.default_rng(seed)
    out = mask.copy()
    flip = rng.random(mask.shape) < flip_fraction
    out[flip] = ~out[flip]
    for _ in range(n_holes):
        r = rng.integers(20, mask.shape[0] - 22)
        c = rng.integers(20, mask.shape[1] - 22)
        out[r - 3:r + 3, c - 3:c + 3] = False
    return out


def sweep_radii(noisy, reference, open_radii=(1, 2, 3), close_radii=(1, 2, 3, 4)):
    """Return {(open_r, close_r): Dice against the reference mask}."""
    return {(o, c): dice(clean_mask(noisy, o, c), reference)
            for o in open_radii for c in close_radii}
