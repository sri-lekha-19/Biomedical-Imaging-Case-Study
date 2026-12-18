"""Scores used to compare images and masks."""
import numpy as np


def dice(a, b):
    """Overlap 2|A & B| / (|A| + |B|); defined as 1 when both are empty."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def pixel_accuracy(a, b):
    """Fraction of equal pixels; misleading when background dominates."""
    return float(np.mean(np.asarray(a, bool) == np.asarray(b, bool)))


def rmse(a, b):
    """Root-mean-square error, computed in float."""
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def correlation(a, b):
    """Pearson correlation of pixels; ignores linear gain and offset."""
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
