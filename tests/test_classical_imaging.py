"""Each test checks behaviour that can be predicted by reasoning alone."""
import sys
from pathlib import Path

import numpy as np
import pytest
from skimage import exposure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classical_imaging import (data, filtering, intensity, measurement, metrics,  # noqa: E402
                               morphology, pipeline, reporting, thresholding)


@pytest.fixture(scope="module")
def nuclei():
    return data.make_synthetic_nuclei()


def test_dice_known_values():
    a = np.array([1, 1, 0, 0], bool)
    assert metrics.dice(a, a) == 1
    assert metrics.dice(a, ~a) == 0
    assert metrics.dice(a, np.array([1, 0, 0, 0], bool)) == pytest.approx(2 / 3)


def test_stretch_matches_skimage(nuclei):
    low = intensity.simulate_low_contrast(nuclei[0])
    bounds = tuple(np.percentile(low, [2, 98]))
    expected = exposure.rescale_intensity(low, in_range=bounds, out_range=(0, 255))
    np.testing.assert_array_equal(intensity.stretch_contrast(low), expected.astype(np.uint8))


def test_median_removes_an_isolated_spike():
    img = np.full((5, 5), 10, np.uint8)
    img[2, 2] = 255
    assert (filtering.median_smooth(img) == 10).all()


def test_laplacian_keeps_negative_values():
    img = np.zeros((5, 5), np.uint8)
    img[2, 2] = 10
    assert filtering.laplacian(img)[2, 2] == -40


def test_otsu_threshold_lies_between_two_groups():
    img = np.array([[10, 12, 11], [200, 205, 198]], np.uint8)
    mask, threshold = thresholding.otsu_mask(img)
    assert 12 <= threshold < 198
    np.testing.assert_array_equal(mask, img >= threshold)  # the lab's rule


def test_positive_offset_admits_more_background(nuclei):
    assert (thresholding.adaptive_mask(nuclei[0], offset=8).sum()
            > thresholding.adaptive_mask(nuclei[0], offset=-5).sum())


def test_remove_small_keeps_objects_of_exactly_min_size():
    mask = np.zeros((20, 20), bool)
    mask[2:8, 2:7] = True   # 30 px
    mask[12, 12:15] = True  # 3 px
    assert morphology.remove_small(mask, 30).sum() == 30
    assert morphology.remove_small(mask, 31).sum() == 0


def test_cleaning_improves_dice(nuclei):
    mask, _ = thresholding.otsu_mask(nuclei[0])
    noisy = morphology.corrupt_mask(mask)
    assert metrics.dice(morphology.clean_mask(noisy), mask) > metrics.dice(noisy, mask)


def test_connectivity_and_one_pixel_circularity():
    mask = np.eye(2, dtype=bool)  # two pixels touching diagonally
    assert measurement.label_objects(mask, 2).max() == 1
    labels = measurement.label_objects(mask, 1)
    assert labels.max() == 2
    assert measurement.measure_objects(labels, mask.astype(float))["circularity"].isna().all()


def test_pipeline_against_truth(nuclei):
    img, truth = nuclei
    result = pipeline.analyse_cells(img)
    assert metrics.dice(result.mask, truth > 0) > 0.9
    assert len(result.table) <= truth.max()  # touching nuclei can only merge
    assert (result.table["area"] >= result.config.min_area).all()


def test_pipeline_rejects_rgb():
    with pytest.raises(ValueError):
        pipeline.analyse_cells(np.zeros((5, 5, 3)))


def test_prompt_states_the_parameters_used(nuclei):
    config = pipeline.PipelineConfig(gauss_sigma=1.5, open_r=1)
    prompt = reporting.build_prompt(pipeline.analyse_cells(nuclei[0], config), "test")
    assert "sigma=1.5" in prompt and "opening r=1" in prompt
