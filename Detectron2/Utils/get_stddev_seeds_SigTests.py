"""Mean ± std over the data-loader seeds plus a significance test of each group against a baseline group, per rate.

``aggregate_results(paths_dict, output_dir, file_name, baseline_group, test_type)``: like
``get_stddev_seeds.aggregate_results`` (population std, ``np.std``) with a ``P-value_<bpp>`` column after
``Mean_<bpp>`` / ``Std_Dev_<bpp>``; the baseline group gets p = 1. CSVs use ``;`` and decimal ``,`` and are read by
``get_p-value_table.py``.

``test_type``:

- ``"paired_t"``: paired Student's t-test (``scipy.stats.ttest_rel``); values are paired by position (seed order).
- ``"wilcoxon"``: Wilcoxon signed-rank test (paired, by position).
- ``"mann_whitney"``: Mann-Whitney U test (independent).
- any other value: Welch's t-test (``ttest_ind``, ``equal_var=False``). ``paired_t`` and ``wilcoxon`` also fall back
  to Welch's test when the two groups have a different number of values.

The trials come from ``results_paths.py`` (groups ``ProMIC (2 Phases)`` and ``CD_Baseline``; see ``sig_tests_paths``).
Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``). Output:
``${CDIP_RESULTS}/Detectron2/results/Significance_Tests/VarSeed_<Lucchi|Kasthuri>_<metric>_SigTests<out_suffix>.csv``
(default ``out_suffix`` ``_Test``; ``""`` overwrites the published CSVs).
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Utils.results_paths import paths_dict_Lucchi, paths_dict_Kasthuri
from copy import deepcopy
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

def sig_tests_paths(dataset):
    """Trials of the published significance tests: ``ProMIC (2 Phases)`` and ``CD_Baseline`` of ``results_paths.py``."""
    paths_dict = deepcopy({"Lucchi++": paths_dict_Lucchi, "Kasthuri++": paths_dict_Kasthuri}[dataset])
    paths_dict = {group: paths_dict[group] for group in ("ProMIC (2 Phases)", "CD_Baseline")}
    if dataset == "Lucchi++":
        seeds = paths_dict["CD_Baseline"]["012"]
        paths_dict["CD_Baseline"]["012"] = {"seed_1": seeds["seed_1"], "seed_2": seeds["seed_2"], "seed_4": seeds["seed_4"],
                                            "seed_4_copy": seeds["seed_4"], "seed_5": seeds["seed_5"]}
    return paths_dict

def aggregate_results(paths_dict, output_dir, file_name, baseline_group="CD_Baseline", test_type="paired_t"):
    os.makedirs(output_dir, exist_ok=True)

    # Metrics: keys of the first json file
    first_path = next(path for group_data in paths_dict.values()
                      for bpp_data in group_data.values() for path in bpp_data.values())
    with open(first_path, "r") as f:
        metrics_list = list(json.load(f).keys())

    # data_store[metric][group][bpp] = [values over the seeds]
    data_store = {metric: {group: {} for group in paths_dict.keys()} for metric in metrics_list}
    for group, bpp_dict in paths_dict.items():
        for bpp, seed_dict in bpp_dict.items():
            for seed, path in seed_dict.items():
                with open(path, "r") as f:
                    for metric, value in json.load(f).items():
                        data_store[metric][group].setdefault(bpp, []).append(value)

    # One CSV per metric
    for metric in metrics_list:
        rows = []
        for group in paths_dict.keys():
            row = {"Model": group}
            for bpp in sorted(data_store[metric][group].keys()):
                current_values = data_store[metric][group][bpp]
                p_val = 1.0  # baseline group, or no baseline values at this rate
                if group != baseline_group:
                    baseline_values = data_store[metric][baseline_group].get(bpp, [])
                    if len(baseline_values) > 0:
                        can_pair = len(baseline_values) == len(current_values)
                        try:
                            if test_type == "paired_t" and can_pair:
                                _, p_val = stats.ttest_rel(baseline_values, current_values)
                            elif test_type == "wilcoxon" and can_pair:
                                _, p_val = stats.wilcoxon(baseline_values, current_values)
                            elif test_type == "mann_whitney":
                                _, p_val = stats.mannwhitneyu(baseline_values, current_values)
                            else:
                                _, p_val = stats.ttest_ind(baseline_values, current_values, equal_var=False)
                        except Exception as e:
                            print(f"Warning: Could not compute {test_type} for {metric} {bpp}: {e}")
                            p_val = np.nan
                row[f"Mean_{bpp}"] = np.mean(current_values)
                row[f"Std_Dev_{bpp}"] = np.std(current_values)
                row[f"P-value_{bpp}"] = p_val
            rows.append(row)

        filepath = os.path.join(output_dir, file_name.format(metric=metric))
        pd.DataFrame(rows).to_csv(filepath, index=False, sep=';', decimal=',')
        print(f"Saved: {filepath}")

if __name__ == "__main__":
    dataset = "Lucchi++"            # "Lucchi++" or "Kasthuri++"
    baseline_group = "CD_Baseline"
    test_type = "paired_t"          # "paired_t", "wilcoxon", "mann_whitney" or Welch's t-test (module docstring)
    out_suffix = "_Test"            # "" overwrites the published CSVs

    file_name = f"VarSeed_{dataset.rstrip('+')}_{{metric}}_SigTests{out_suffix}.csv"
    aggregate_results(sig_tests_paths(dataset), cdip_paths.RESULTS + "/Detectron2/results/Significance_Tests",
                      file_name, baseline_group=baseline_group, test_type=test_type)
