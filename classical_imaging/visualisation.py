"""Figure helpers. Each one saves a file, so it also works without a display."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_panels(images, path):
    """Save a {title: image} dict as one row.

    Each grayscale panel is scaled to its own range, so brightness is NOT
    comparable between panels.
    """
    fig, axes = plt.subplots(1, len(images), figsize=(3.6 * len(images), 3.9), squeeze=False)
    for ax, (title, img) in zip(axes[0], images.items()):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    _save(fig, path)


def save_histograms(images, path, vline=None, log=False, bins=64):
    """Save intensity histograms of a {title: image} dict as one row."""
    fig, axes = plt.subplots(1, len(images), figsize=(4.2 * len(images), 3), squeeze=False)
    for ax, (title, img) in zip(axes[0], images.items()):
        ax.hist(img.ravel(), bins=bins, log=log)
        if vline is not None:
            ax.axvline(vline, color="red")
        ax.set(title=title, xlabel="Intensity", ylabel="Pixel count")
    _save(fig, path)


def save_shape_scatter(df, path):
    """Eccentricity against circularity, coloured by mean intensity."""
    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(df["eccentricity"], df["circularity"], c=df["mean_intensity"])
    fig.colorbar(points, label="Mean intensity")
    ax.set(xlabel="Eccentricity", ylabel="Circularity", title="Shape of detected objects")
    _save(fig, path)
