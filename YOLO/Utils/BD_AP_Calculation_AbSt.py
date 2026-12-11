"""BD metrics of the YOLO ablation-study models (paper Table 5, CVC-ClinicDB, rows C-H) against the pixel-domain reference.

For each model group and metric, the BD value is the average metric difference (group - reference) over the
overlapping rate range: both curves use the measured mean bpp of the JPEG AI test-set ``results_summary.csv`` (linear
axis), are interpolated with PCHIP and integrated with Simpson's rule (``scipy.integrate.simps``, 100 points). Metrics
are in [0, 1] (×100 for pp). The ablation models are single runs; rows B and Proposed come from
``BD_AP_Calculation_MultiRun.py``. Trials: ``results_paths.py`` (``ablation_paths_CVC``, reference ``reference_paths_CVC``).

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``; ``simps`` was
removed in SciPy 1.14). Output: ``${CDIP_RESULTS}/Segmentation/YOLO/results/bd_values_CVC_ClinicDB_AbSt<out_suffix>.csv``
(``out_suffix = ""`` overwrites the published CSV).
"""
from cdip_core import paths as cdip_paths
from cdip_detection.YOLO.Utils.results_paths import reference_paths_CVC, ablation_paths_CVC
import json
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simps


def load_curve(rate_paths, csv_file, metric):
    """(measured mean bpp, metric) per rate, sorted by bpp; ``rate_paths`` maps the target rate (``"012"``, ...) to an
    ``inference_results.json`` (other keys, e.g. ``csv_file``, are skipped)."""
    csv_data = pd.read_csv(csv_file)
    bpp, values = [], []
    for target_bpp, json_file in rate_paths.items():
        if target_bpp == "csv_file":
            continue
        with open(json_file, "r") as f:
            value = json.load(f)[metric]
        bpp_mean = csv_data.loc[csv_data["Target Bpp"] == float(target_bpp), "Bpp Mean"].values
        if len(bpp_mean) > 0:
            bpp.append(bpp_mean[0])
            values.append(value)
    bpp, values = zip(*sorted(zip(bpp, values)))
    return bpp, values


def calculate_bd_metric(bpp1, metric1, bpp2, metric2):
    """Average difference curve 2 - curve 1 over the common bpp range (PCHIP, Simpson on 100 points)."""
    interp1 = PchipInterpolator(bpp1, metric1)
    interp2 = PchipInterpolator(bpp2, metric2)
    bpp_min = max(min(bpp1), min(bpp2))
    bpp_max = min(max(bpp1), max(bpp2))
    bpp_common = np.linspace(bpp_min, bpp_max, num=100)
    integral = simps(interp2(bpp_common), bpp_common) - simps(interp1(bpp_common), bpp_common)
    return integral / (bpp_max - bpp_min)


def ablation_bd_table(metrics=("map50", "map75", "map", "precision", "recall")):
    """DataFrame (rows: ``Decoded_Images`` then the ablation groups; columns: metrics) of BD values."""
    csv_file = reference_paths_CVC["csv_file"]
    groups = {"Decoded_Images": reference_paths_CVC, **ablation_paths_CVC}
    bd_values = {}
    for metric in metrics:
        bpp_ref, metric_ref = load_curve(reference_paths_CVC, csv_file, metric)
        bd_values[metric] = {group: calculate_bd_metric(bpp_ref, metric_ref, *load_curve(paths, csv_file, metric))
                             for group, paths in groups.items()}
    return pd.DataFrame(bd_values)


if __name__ == "__main__":
    metrics = ["map50", "map75", "map", "precision", "recall"]
    out_suffix = "_Check"           # "" overwrites the published CSV

    output_csv = cdip_paths.RESULTS + f"/Segmentation/YOLO/results/bd_values_CVC_ClinicDB_AbSt{out_suffix}.csv"
    ablation_bd_table(metrics).to_csv(output_csv, index=True, decimal=".", sep=";")
    print(f"Saved: {output_csv}")
