"""Part 7.1: the complete pipeline, from grayscale image to table."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .filtering import gaussian_smooth
from .measurement import label_objects, measure_objects
from .morphology import open_close, remove_small
from .thresholding import otsu_mask


@dataclass(frozen=True)
class PipelineConfig:
    """Every tunable parameter, kept together so a run can be reproduced."""
    gauss_sigma: float = 1.0
    open_r: int = 2
    close_r: int = 3
    min_area: int = 50


@dataclass
class PipelineResult:
    """Keeps the intermediate images so that each step can be inspected."""
    config: PipelineConfig
    smoothed: np.ndarray
    threshold: float
    mask: np.ndarray
    labels: np.ndarray
    table: pd.DataFrame


def analyse_cells(gray_img, config=PipelineConfig()):
    """Smooth -> Otsu -> open/close -> drop small objects -> label -> measure."""
    if gray_img.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {gray_img.shape}")
    smoothed = gaussian_smooth(gray_img, config.gauss_sigma)
    raw_mask, threshold = otsu_mask(smoothed)
    mask = remove_small(open_close(raw_mask, config.open_r, config.close_r),
                        config.min_area)
    labels = label_objects(mask)
    # Intensity is measured on the original image, not the smoothed one.
    table = measure_objects(labels, gray_img)
    return PipelineResult(config, smoothed, float(threshold), mask, labels, table)
