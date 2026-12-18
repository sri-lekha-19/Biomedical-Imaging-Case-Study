"""Part 1: load images as NumPy arrays and inspect them."""
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import skimage.color
import skimage.data
import skimage.draw


def make_synthetic_nuclei(n=70, shape=(512, 512), seed=5):
    """Return (uint8 image, label image) of elliptical nuclei with known truth.

    Ellipses never overlap, but they may touch, so merged objects can occur.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, float)
    truth = np.zeros(shape, int)
    count = 0
    for _ in range(4000):  # bounded, so a crowded image cannot loop forever
        if count == n:
            break
        r, c = rng.integers(20, shape[0] - 20, 2)
        a, b = rng.uniform(9, 15), rng.uniform(7, 11)
        rr, cc = skimage.draw.ellipse(r, c, a, b, shape=shape,
                                      rotation=rng.uniform(0, np.pi))
        if truth[rr, cc].any():
            continue
        count += 1
        truth[rr, cc] = count
        img[rr, cc] = rng.uniform(0.55, 1.0)
    # Blur imitates the optics; the offset and noise imitate the detector.
    img = ndi.gaussian_filter(img, 1.5) + 0.08 + rng.normal(0, 0.03, shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), truth


def load_ct_slice():
    """Return the pixel array of the CT test file supplied with pydicom."""
    import pydicom
    from pydicom.data import get_testdata_file
    return pydicom.dcmread(get_testdata_file("CT_small.dcm")).pixel_array


LOADERS = {
    "mitosis": lambda: skimage.data.human_mitosis(),
    "ihc": lambda: skimage.data.immunohistochemistry(),
    "cell": lambda: skimage.data.cell(),
    "retina": lambda: skimage.data.microaneurysms(),
    "ct": load_ct_slice,
    "synthetic": lambda: make_synthetic_nuclei()[0],
}


def load_image(name):
    """Load one named image. `mitosis` is downloaded on first use."""
    if name not in LOADERS:
        raise ValueError(f"Unknown image {name!r}; choose from {sorted(LOADERS)}")
    return LOADERS[name]()


def describe_images(images):
    """Tabulate shape, dtype, range and memory for a {name: array} dict."""
    return pd.DataFrame([
        {"name": name, "shape": img.shape, "ndim": img.ndim, "dtype": str(img.dtype),
         "min": img.min(), "max": img.max(), "memory_kb": img.nbytes / 1024}
        for name, img in images.items()
    ])


def separate_stains(rgb):
    """Unmix an RGB histology image into stain images (optical density)."""
    hed = skimage.color.rgb2hed(rgb)
    return {"haematoxylin": hed[..., 0], "eosin": hed[..., 1], "dab": hed[..., 2]}
