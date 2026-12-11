"""BD metrics of the ablation-study models (paper Tables 3 and 4, rows C-H) against the pixel-domain reference.

For each model group and metric, the BD value is the average metric difference (group - reference) over the
overlapping rate range: both curves use the measured mean bpp of the dataset's JPEG AI ``results_summary.csv``
(linear axis), are interpolated with PCHIP and integrated with Simpson's rule (``scipy.integrate.simps``, 100 points).
The ablation models are single runs; rows B and Proposed come from ``BD_AP_Calculation_MultiRun.py``.
Trials: ``results_paths.py`` (``ablation_paths_<Lucchi|Kasthuri>``, reference ``reference_paths_<Lucchi|Kasthuri>``).

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``; ``simps``
was removed in SciPy 1.14). Output: ``${CDIP_RESULTS}/Detectron2/results/bd_metrics_from_means_bpp_<Lucchi|Kasthuri>_AbSt<out_suffix>.csv``
(default ``out_suffix`` ``_Test``; ``""`` overwrites the published CSV).
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Utils.results_paths import (reference_paths_Lucchi, reference_paths_Kasthuri,
                                                           ablation_paths_Lucchi, ablation_paths_Kasthuri)
import json
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simps

REFERENCE_PATHS = {"Lucchi++": reference_paths_Lucchi, "Kasthuri++": reference_paths_Kasthuri}
ABLATION_PATHS = {"Lucchi++": ablation_paths_Lucchi, "Kasthuri++": ablation_paths_Kasthuri}


def load_curve(rate_paths, csv_file, metric):
    """(measured mean bpp, metric) per rate; ``rate_paths`` maps target rate x 100 to an ``inference_results.json``."""
    csv_data = pd.read_csv(csv_file)
    bpp, values = [], []
    for target_bpp, json_file in rate_paths.items():
        if target_bpp == "csv_file":
            continue
        bpp_mean = csv_data.loc[csv_data["Target Bpp"] == float(target_bpp), "Bpp Mean"].values
        if len(bpp_mean) > 0:
            with open(json_file, "r") as f:
                values.append(json.load(f)[metric])
            bpp.append(bpp_mean[0])
    return zip(*sorted(zip(bpp, values)))


def calculate_bd_metric(bpp1, metric1, bpp2, metric2):
    """BD of curve 2 against curve 1 (PCHIP, Simpson's rule with 100 points over the overlapping range)."""
    interp1 = PchipInterpolator(bpp1, metric1)
    interp2 = PchipInterpolator(bpp2, metric2)

    bpp_min = max(min(bpp1), min(bpp2))
    bpp_max = min(max(bpp1), max(bpp2))
    bpp_common = np.linspace(bpp_min, bpp_max, num=100)

    integral = simps(interp2(bpp_common), bpp_common) - simps(interp1(bpp_common), bpp_common)
    return integral / (bpp_max - bpp_min)


def ablation_bd_table(dataset, metrics=("AP50", "AP75", "AP")):
    """DataFrame (rows: ``Decoded_Images`` then the ablation groups; columns: metrics) of BD values."""
    reference = REFERENCE_PATHS[dataset]
    groups = {"Decoded_Images": reference, **ABLATION_PATHS[dataset]}
    bd_values = {}
    for metric in metrics:
        bpp_ref, metric_ref = load_curve(reference, reference["csv_file"], metric)
        bd_values[metric] = {group: calculate_bd_metric(bpp_ref, metric_ref,
                                                        *load_curve(paths, reference["csv_file"], metric))
                             for group, paths in groups.items()}
    return pd.DataFrame(bd_values)


if __name__ == "__main__":
    dataset = "Kasthuri++"          # "Lucchi++" or "Kasthuri++"
    metrics = ["AP50", "AP75", "AP"]
    out_suffix = "_Test"            # "" overwrites the published CSV

    output_csv = (cdip_paths.RESULTS + f"/Detectron2/results/bd_metrics_from_means_bpp_{dataset.rstrip('+')}"
                  f"_AbSt{out_suffix}.csv")
    ablation_bd_table(dataset, metrics).to_csv(output_csv, index=True, decimal=".", sep=";")
    print(f"Saved: {output_csv}")
