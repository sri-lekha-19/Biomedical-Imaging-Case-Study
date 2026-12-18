"""Run every stage on one image; save figures, the table and the prompt.

    python scripts/run_lab.py                     # human mitosis image
    python scripts/run_lab.py --image synthetic   # works offline
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from skimage.color import label2rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classical_imaging import (data, filtering, intensity, measurement, metrics,  # noqa: E402
                               morphology, pipeline, reporting, thresholding,
                               visualisation as vis)


def part1_arrays(img, out):
    ihc = data.load_image("ihc")
    print(data.describe_images({"input": img, "ihc": ihc, "ct": data.load_image("ct")})
          .to_string(index=False))
    vis.save_panels({"IHC": ihc, "Red": ihc[..., 0], "Green": ihc[..., 1], "Blue": ihc[..., 2]},
                    out / "1_channels.png")
    stains = data.separate_stains(ihc)
    vis.save_panels(stains, out / "1_stains.png")
    print(f"Eosin channel mean = {stains['eosin'].mean():.4f}")


def part2_intensity(img, out):
    low = intensity.simulate_low_contrast(img)
    stretched = intensity.stretch_contrast(low)
    equalised, clahe = intensity.equalise(low), intensity.clahe(low)
    versions = {"Low contrast": low, "Stretched": stretched, "HE": equalised, "CLAHE": clahe}
    vis.save_panels(versions, out / "2_contrast.png")
    vis.save_histograms(versions, out / "2_histograms.png")
    for gamma in (0.4, 1.0, 2.5):
        r = metrics.correlation(intensity.gamma_correct(low, gamma), img)
        print(f"gamma={gamma}: correlation with original = {r:.3f}")
    patch = (slice(0, 40), slice(0, 40))
    for name, im in (("original", low / 255), ("HE", equalised), ("CLAHE", clahe)):
        print(f"{name:9s} background std = {im[patch].std():.3f}")


def part3_filtering(img, out):
    noisy = filtering.add_noise(img)
    results = {f"sigma={s}": filtering.gaussian_smooth(noisy, s) for s in (0.5, 1.0, 2.0, 4.0)}
    results["3x3 median"] = filtering.median_smooth(noisy)
    for name, im in {"noisy": noisy, **results}.items():
        print(f"{name:11s} RMSE = {metrics.rmse(im, img):.2f}")
    vis.save_panels({"Noisy": noisy, **results}, out / "3_denoising.png")
    smooth = filtering.gaussian_smooth(img, 1.0)
    vis.save_panels({"Smoothed": smooth, "Sobel": filtering.sobel_magnitude(smooth),
                     "|Laplacian|": np.abs(filtering.laplacian(smooth))}, out / "3_edges.png")


def part4_thresholding(img, out):
    mask, threshold = thresholding.otsu_mask(img)
    print(f"Otsu threshold = {threshold}, foreground = {mask.mean():.1%}")
    vis.save_histograms({"Otsu (log count)": img}, out / "4_histogram.png",
                        vline=threshold, log=True, bins=128)
    uneven = thresholding.simulate_uneven_illumination(img)
    masks = {"Global Otsu": thresholding.otsu_mask(uneven)[0],
             "Adaptive +8": thresholding.adaptive_mask(uneven, offset=8),
             "Adaptive -5": thresholding.adaptive_mask(uneven, offset=-5)}
    third = img.shape[1] // 3
    for name, m in masks.items():
        print(f"{name:12s} Dice left = {metrics.dice(m[:, :third], mask[:, :third]):.2f}  "
              f"right = {metrics.dice(m[:, 2 * third:], mask[:, 2 * third:]):.2f}")
    vis.save_panels({"Uneven": uneven, "Reference": mask, **masks}, out / "4_thresholds.png")
    return mask


def part5_morphology(mask, out):
    noisy = morphology.corrupt_mask(mask)
    cleaned = morphology.clean_mask(noisy)
    empty = np.zeros_like(mask)
    for name, m in (("noisy", noisy), ("cleaned", cleaned), ("all background", empty)):
        print(f"{name:15s} accuracy = {metrics.pixel_accuracy(m, mask):.3f}  "
              f"Dice = {metrics.dice(m, mask):.3f}")
    for (o, c), score in morphology.sweep_radii(noisy, mask).items():
        print(f"open_r={o} close_r={c}: Dice = {score:.3f}")
    vis.save_panels({"Noisy": noisy, "Cleaned": cleaned, "Reference": mask},
                    out / "5_morphology.png")


def parts6_7_objects(img, name, out):
    result = pipeline.analyse_cells(img)
    df = result.table
    four = measurement.label_objects(result.mask, connectivity=1).max()
    flagged = measurement.flag_elongated(df)
    print(f"objects = {len(df)} (connectivity=1: {four}), median area = {df['area'].median():.0f} px")
    print(f"elongated objects = {flagged.sum()}, median solidity = "
          f"{df[flagged]['solidity'].median():.2f} (all: {df['solidity'].median():.2f})")
    if name == "synthetic":
        truth = data.make_synthetic_nuclei()[1]
        true_area = np.bincount(truth.ravel())[1:].mean()
        print(f"truth = {truth.max()} nuclei, mean area {true_area:.1f} px; "
              f"measured mean {df['area'].mean():.1f} px")
    vis.save_panels({"Image": img, "Mask": result.mask,
                     "Objects": label2rgb(result.labels, bg_label=0)}, out / "6_objects.png")
    vis.save_shape_scatter(df, out / "6_shapes.png")
    df.round(3).to_csv(out / "measurements.csv", index=False)
    (out / "prompt.txt").write_text(reporting.build_prompt(result, f"{name} image"),
                                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", choices=["mitosis", "synthetic"], default="mitosis")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    img = data.load_image(args.image)

    print("\n== Part 1: images as arrays ==")
    part1_arrays(img, args.out)
    print("\n== Part 2: intensity transforms ==")
    part2_intensity(img, args.out)
    print("\n== Part 3: spatial filtering ==")
    part3_filtering(img, args.out)
    print("\n== Part 4: thresholding ==")
    mask = part4_thresholding(img, args.out)
    print("\n== Part 5: morphology ==")
    part5_morphology(mask, args.out)
    print("\n== Parts 6-7: objects, table and prompt ==")
    parts6_7_objects(img, args.image, args.out)
    print(f"\nFigures, measurements.csv and prompt.txt saved in {args.out}/")


if __name__ == "__main__":
    main()
