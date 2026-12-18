"""Part 6: label objects and measure them."""
import numpy as np
import pandas as pd
from skimage import measure

PROPERTIES = ("label", "area", "perimeter", "eccentricity", "solidity",
              "axis_major_length", "axis_minor_length", "intensity_mean")
RENAME = {"axis_major_length": "major_axis_length",
          "axis_minor_length": "minor_axis_length",
          "intensity_mean": "mean_intensity"}


def label_objects(mask, connectivity=2):
    """Number each connected object. 2 = diagonals touch, 1 = edges only."""
    return measure.label(mask, connectivity=connectivity)


def measure_objects(labels, intensity_image):
    """Return one row of shape and intensity features per object.

    Circularity is 4*pi*A/P^2, or NaN where the perimeter is zero. It can
    slightly exceed 1 because a perimeter on a pixel grid is an estimate.
    """
    props = measure.regionprops_table(labels, intensity_image=intensity_image,
                                      properties=PROPERTIES)
    df = pd.DataFrame(props).rename(columns=RENAME)
    df["circularity"] = 4 * np.pi * df["area"] / df["perimeter"].replace(0, np.nan) ** 2
    return df


def flag_elongated(df, threshold=0.85):
    """Boolean Series: eccentricity above threshold.

    Elongated does NOT mean mitotic: touching nuclei that merged into one
    object are also elongated, usually with low solidity.
    """
    return df["eccentricity"] > threshold
