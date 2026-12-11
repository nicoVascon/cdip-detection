"""Mean and std over the data-loader seeds of every YOLO test metric, per model group and rate (CVC-ClinicDB).

Reads the runs of ``results_paths.paths_dict_CVC`` (groups ``CD_GDTT``, ``ProMIC (2 Phases)``, ``CD_Baseline``) and
writes one CSV per metric, ``Model;Mean_<bpp>;Std_Dev_<bpp>;...`` (``;``-separated, population std ``np.std``).

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``). Output:
``${CDIP_RESULTS}/Segmentation/YOLO/results/VarSeed_<metric>_Opt<out_suffix>.csv``; with ``out_suffix = ""`` the
published CSVs are overwritten.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.YOLO.Utils.results_paths import paths_dict_CVC
import os
import json
import numpy as np
import pandas as pd


def aggregate_results(paths_dict, output_dir, file_name):
    os.makedirs(output_dir, exist_ok=True)

    # Metrics: keys of the first json file
    first_path = next(path for group_data in paths_dict.values()
                      for bpp_data in group_data.values() for path in bpp_data.values())
    with open(first_path, "r") as f:
        metrics_list = list(json.load(f).keys())

    # results[metric][group][bpp] = (mean, std) over the seeds
    results = {metric: {} for metric in metrics_list}
    for group, bpp_dict in paths_dict.items():
        for metric in metrics_list:
            results[metric][group] = {}
        for bpp, seed_dict in bpp_dict.items():
            metric_values = {metric: [] for metric in metrics_list}
            for seed, path in seed_dict.items():
                with open(path, "r") as f:
                    for metric, value in json.load(f).items():
                        metric_values[metric].append(value)
            for metric in metrics_list:
                results[metric][group][bpp] = (np.mean(metric_values[metric]), np.std(metric_values[metric]))

    # One CSV per metric
    for metric, groups_data in results.items():
        rows = []
        for group, bpp_data in groups_data.items():
            row = {"Model": group}
            for bpp, (mean_val, std_val) in sorted(bpp_data.items()):
                row[f"Mean_{bpp}"] = mean_val
                row[f"Std_Dev_{bpp}"] = std_val
            rows.append(row)
        filepath = os.path.join(output_dir, file_name.format(metric=metric))
        pd.DataFrame(rows).to_csv(filepath, index=False, sep=';')
        print(f"Saved: {filepath}")

if __name__ == "__main__":
    out_suffix = "_Check"   # "" overwrites the published CSVs

    aggregate_results(paths_dict_CVC, cdip_paths.RESULTS + "/Segmentation/YOLO/results",
                      "VarSeed_{metric}_Opt" + out_suffix + ".csv")
