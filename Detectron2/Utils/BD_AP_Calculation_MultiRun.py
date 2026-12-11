"""BD metrics of the seed-mean curves (``get_stddev_seeds.py``) against the pixel-domain reference, per metric.

For each model group (rows of ``VarSeed_<Dataset>_<metric>_Opt[_wMultiScale].csv``) and metric, the BD value is the
average metric difference (group - reference) over the overlapping rate range: both curves use the measured mean bpp
of the JPEG AI ``results_summary.csv`` (linear axis), are interpolated with PCHIP and integrated with Simpson's rule
(``scipy.integrate.simps``, 200 points). The reference (best ImgDom model per rate on decoded images) and the bpp
mapping come from ``results_paths.py`` (``reference_paths_<Lucchi|Kasthuri>``).

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``; ``simps``
was removed in SciPy 1.14):

- ``multi_scale = True``: ``VarSeed_<Lucchi|Kasthuri>_<metric>_Opt_wMultiScale.csv`` (groups ProMIC, CD_Baseline,
  CD_Baseline_MultiScale) → ``MultiScale/BD_Metrics/bd_metrics_from_means_bpp_<Lucchi|Kasthuri>.csv`` (published).
- ``multi_scale = False``: the CSVs without the multi-scale group (``get_stddev_seeds.FILE_NAMES``) →
  ``bd_metrics_from_means_bpp_<Lucchi|Kasthuri>_woMultiScale.csv`` in the same folder.

``out_suffix`` is appended to the output name (default ``_Test``; ``""`` overwrites the published CSVs).
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Utils.results_paths import reference_paths_Lucchi, reference_paths_Kasthuri
from cdip_detection.Detectron2.Utils.get_stddev_seeds import FILE_NAMES
import json
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simps


# ------------------------------------------------------
# BD metric computation between two curves
# ------------------------------------------------------

def calculate_bd_from_curves(bpp1, metric1, bpp2, metric2):
    # Sort paired values
    bpp1, metric1 = zip(*sorted(zip(bpp1, metric1)))
    bpp2, metric2 = zip(*sorted(zip(bpp2, metric2)))

    interp1 = PchipInterpolator(bpp1, metric1)
    interp2 = PchipInterpolator(bpp2, metric2)

    # Overlapping integration interval
    bpp_min = max(min(bpp1), min(bpp2))
    bpp_max = min(max(bpp1), max(bpp2))
    x = np.linspace(bpp_min, bpp_max, 200)

    int1 = simps(interp1(x), x)
    int2 = simps(interp2(x), x)

    return (int2 - int1) / (bpp_max - bpp_min)


# ------------------------------------------------------
# Load curve for reference model (one test result per rate)
# ------------------------------------------------------

def load_reference_model_curve(reference_dict, metric):
    csv_data = pd.read_csv(reference_dict["csv_file"], sep=",")

    bpp_values = []
    metric_values = []

    for bpp_key, json_path in reference_dict.items():
        if bpp_key == "csv_file":
            continue

        target_bpp = float(bpp_key)

        # Get Bpp Mean from reference CSV file
        bpp_mean = csv_data.loc[
            csv_data["Target Bpp"] == target_bpp, "Bpp Mean"
        ].values

        if len(bpp_mean) == 0:
            raise ValueError(f"No Bpp Mean found for Target Bpp={target_bpp}")

        bpp_values.append(bpp_mean[0])

        # Get metric value from the JSON evaluation file
        with open(json_path, "r") as f:
            metric_values.append(json.load(f)[metric])

    return np.array(bpp_values), np.array(metric_values)


# ------------------------------------------------------
# Load comparison model curves (mean-based CSV format)
# ------------------------------------------------------

def load_comparison_curves(metric_csv_path, reference_csv_path):
    metric_df = pd.read_csv(metric_csv_path, sep=";")
    bpp_df = pd.read_csv(reference_csv_path, sep=",")

    # Identify mean-value columns: Mean_012, Mean_025…
    metric_cols = [c for c in metric_df.columns if c.startswith("Mean_")]

    # Get Bpp Mean values using reference CSV file
    bpp_values = []
    for col in metric_cols:
        target_bpp = float(col.replace("Mean_", ""))
        bpp_mean = bpp_df.loc[
            bpp_df["Target Bpp"] == target_bpp, "Bpp Mean"
        ].values

        if len(bpp_mean) == 0:
            raise ValueError(f"Bpp Mean missing for Target Bpp={target_bpp}")

        bpp_values.append(bpp_mean[0])

    # Build model curves
    curves = {}
    for i, row in metric_df.iterrows():
        model = row["Model"]
        metric_vals = row[metric_cols].values.astype(float)
        curves[model] = (np.array(bpp_values), metric_vals)

    return curves


# ------------------------------------------------------
# Compute BD metrics for a single metric
# ------------------------------------------------------

def compute_bd_for_metric(metric_name, metric_csv_path, reference_dict):
    bpp_ref, metric_ref = load_reference_model_curve(reference_dict, metric_name)

    comparison_curves = load_comparison_curves(
        metric_csv_path,
        reference_dict["csv_file"]
    )

    results = {}
    for model, (bpp_m, metric_m) in comparison_curves.items():
        bd_val = calculate_bd_from_curves(bpp_ref, metric_ref, bpp_m, metric_m)
        results[model] = bd_val

    return results


# ------------------------------------------------------
# Compute BD-metrics for all metrics and save to CSV
# ------------------------------------------------------

def compute_all_bd_metrics(statistic_data, metrics, reference_dict, output_csv):
    results = {}

    for metric in metrics:
        metric_csv = statistic_data[metric]

        print(f"Processing BD for {metric} ...")

        results[metric] = compute_bd_for_metric(
            metric_name=metric,
            metric_csv_path=metric_csv,
            reference_dict=reference_dict
        )

    df = pd.DataFrame(results)
    df.to_csv(output_csv, sep=";", decimal=".")

    print(f"Saved BD-metrics to: {output_csv}")

if __name__ == "__main__":
    dataset = "Lucchi++"            # "Lucchi++" or "Kasthuri++"
    multi_scale = True              # False: seed statistics without the CD_Baseline_MultiScale group
    metrics = ["AP50", "AP75", "AP"]
    out_suffix = "_Test"            # "" overwrites the published CSVs

    results_dir = cdip_paths.RESULTS + "/Detectron2/results"
    statistic_data = {metric: results_dir + "/" + FILE_NAMES[(dataset, multi_scale)].format(metric=metric, suffix="")
                      for metric in metrics}
    reference_dict = {"Lucchi++": reference_paths_Lucchi, "Kasthuri++": reference_paths_Kasthuri}[dataset]
    output_csv = (f"{results_dir}/MultiScale/BD_Metrics/bd_metrics_from_means_bpp_{dataset.rstrip('+')}"
                  f"{'' if multi_scale else '_woMultiScale'}{out_suffix}.csv")
    compute_all_bd_metrics(statistic_data=statistic_data, metrics=metrics, reference_dict=reference_dict,
                           output_csv=output_csv)
