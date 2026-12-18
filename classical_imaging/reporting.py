"""Part 7.2: build an LLM prompt whose every number can be traced."""
FEATURES = ["area", "eccentricity", "solidity", "circularity", "mean_intensity"]

TEMPLATE = """You are a quantitative cell biology analyst.
Describe the measurements below in objective language. Do not diagnose disease.

Source: {source}
Method: Gaussian sigma={c.gauss_sigma} -> Otsu threshold (T={threshold:.1f}) -> opening r={c.open_r} -> closing r={c.close_r} -> remove objects < {c.min_area} px -> connected components -> regionprops.

Columns:
  label          - object identifier in the label image
  area           - pixels
  eccentricity   - 0 = circle, near 1 = elongated
  solidity       - area / convex-hull area; low = indented or merged objects
  circularity    - 4*pi*A/P^2; 1 = circle
  mean_intensity - mean pixel brightness

SELECTED OBJECTS ({n} brightest with area >= {min_area} px):
{selected}

POPULATION REFERENCE (all {total} objects with area >= {min_area} px):
{population}

Task:
1. Describe the overall morphology of the selected objects in 2-3 sentences.
2. Identify any clear outlier relative to the population. State its label, the metric, its value, and the population mean and standard deviation.
3. Use ONLY numbers that appear above. Do NOT give a clinical interpretation.
"""


def build_prompt(result, source, min_area=100, n=8):
    """Format the brightest objects and population statistics as a prompt."""
    big = result.table[result.table["area"] >= min_area]
    if big.empty:
        raise ValueError(f"No objects with area >= {min_area} px")
    selected = big.nlargest(n, "mean_intensity")[["label"] + FEATURES].round(3)
    population = big[FEATURES].agg(["mean", "std", "min", "max"]).T.round(3)
    return TEMPLATE.format(
        source=source, c=result.config, threshold=result.threshold,
        n=len(selected), total=len(big), min_area=min_area,
        selected=selected.to_markdown(index=False), population=population.to_markdown())
