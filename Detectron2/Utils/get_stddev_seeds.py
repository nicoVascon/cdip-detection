"""Mean and std over the 5 data-loader seeds of every test metric, per model group and rate (the paper's "mean ± std").

``aggregate_results(paths_dict, output_dir, file_name)``: ``paths_dict[group][bpp][seed]`` is the path of a test
``inference_results.json`` (``ms_inference_results.json`` for the multi-scale baseline); writes one CSV per metric
(``Model;Mean_<bpp>;Std_Dev_<bpp>;...``, ``;``-separated) named ``file_name.format(metric=...)``. The std is the
population std (``np.std``, ``ddof=0``).

The trials behind the published results are listed in ``results_paths.py`` (``paths_dict_Lucchi`` /
``paths_dict_Kasthuri``; groups ``ProMIC (2 Phases)``, ``CD_Baseline``, ``CD_Baseline_MultiScale``). Edit the variables under
``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``):

- ``multi_scale = True``: all three groups → ``VarSeed_<Lucchi|Kasthuri>_<metric>_Opt_wMultiScale.csv``.
- ``multi_scale = False``: without ``CD_Baseline_MultiScale`` → the earlier ``VarSeed_<metric>_Opt.csv`` (Lucchi++) /
  ``VarSeed_Kasthuri_<metric>_Opt.csv`` (Kasthuri++).

``out_suffix`` is appended to the file names (default ``_Test``); with ``""`` the published CSVs in
``${CDIP_RESULTS}/Detectron2/results`` (read by the ``BD_AP_Calculation*.py`` scripts) are overwritten.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Utils.results_paths import paths_dict_Lucchi, paths_dict_Kasthuri
import os
import json
import numpy as np
import pandas as pd

FILE_NAMES = {
    # (dataset, multi_scale): CSV file name of the published results
    ("Lucchi++", True):    "VarSeed_Lucchi_{metric}_Opt_wMultiScale{suffix}.csv",
    ("Kasthuri++", True):  "VarSeed_Kasthuri_{metric}_Opt_wMultiScale{suffix}.csv",
    ("Lucchi++", False):   "VarSeed_{metric}_Opt{suffix}.csv",
    ("Kasthuri++", False): "VarSeed_Kasthuri_{metric}_Opt{suffix}.csv",
}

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
    dataset = "Lucchi++"    # "Lucchi++" or "Kasthuri++"
    multi_scale = True      # include the CD_Baseline_MultiScale group (see the module docstring)
    out_suffix = "_Test"    # "" overwrites the published CSVs

    paths_dict = {"Lucchi++": paths_dict_Lucchi, "Kasthuri++": paths_dict_Kasthuri}[dataset]
    if not multi_scale:
        paths_dict = {group: d for group, d in paths_dict.items() if group != "CD_Baseline_MultiScale"}
    file_name = FILE_NAMES[(dataset, multi_scale)].replace("{suffix}", out_suffix)
    aggregate_results(paths_dict, cdip_paths.RESULTS + "/Detectron2/results", file_name)
