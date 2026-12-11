"""Paths of your Detectron2 results and trained models (Lucchi++, Kasthuri++), read by the scripts of ``Detectron2/``.

The trained checkpoints and the result files of the paper are not distributed (see the README), so these dicts are
empty: fill them with the paths of your own runs, then run the analysis scripts. Build the paths with ``cdip_paths``
(e.g. ``cdip_paths.RESULTS + "/Detectron2/results/optuna/<study>/trial_<n>/..."``). A script that reads an entry you
did not fill stops with an error (``KeyError`` or file not found).

Rates: the JPEG AI target rates x 100, as ``"012" "025" "050" "075" "100"``, or ``"12" "25" "50" "75" "100"`` where
noted. A test result is the ``inference_results.json`` that ``Train_Detectron2_Main_Func.py`` writes in
``<run>/[phase_<k>/]inference_<dataset>_Dataset_LatRep_test/`` (``Train_DT_Main_Func.py``: ``<run>/inference_test/``).
"""
from cdip_core import paths as cdip_paths

# Seed runs behind the mean ± std results, BD-AP and p-values (Figures 12-13; one run per data-loader seed):
# group -> rate ("012" ... "100") -> seed ("seed_1" ... "seed_5") -> test result. Groups:
#   "ProMIC (2 Phases)":      Train_Detectron2_Optuna.py, setup "ProMIC" (test result of phase_2/)
#   "CD_Baseline":            Train_Detectron2_Optuna.py, setup "Baseline" (phase_1/)
#   "CD_Baseline_MultiScale": MultiScale_Inference.py, run "Run<seed>" (ms_inference_results.json)
# e.g. {"ProMIC (2 Phases)": {"012": {"seed_1": "...", ..., "seed_5": "..."}, ...}, "CD_Baseline": {...}, ...}
# Read by get_stddev_seeds.py and get_stddev_seeds_SigTests.py.
paths_dict_Lucchi = {}
paths_dict_Kasthuri = {}

# Pixel-domain reference of the BD metrics: the detector trained and tested on the decoded images of each rate.
# "csv_file": the results_summary.csv of the JPEG AI encoding of the test set (columns "Target Bpp", "Bpp Mean"),
# then rate ("12" ... "100") -> test result.
# e.g. {"csv_file": "...", "12": "...", "25": "...", "50": "...", "75": "...", "100": "..."}
# Read by BD_AP_Calculation_MultiRun.py, BD_AP_Calculation_AbSt.py and plot_results_tikz.py.
reference_paths_Lucchi = {}
reference_paths_Kasthuri = {}

# Ablation-study models C-H (Tables 3 and 4, one run each): group -> rate ("12" ... "100") -> test result.
# Groups: "CD_Baseline_MFT", "CD_Baseline_GDTT", "CD_Baseline_GDTT_MFT", "CD_LRB", "CD_LRB_MFT", "CD_LRB_GDTT".
# Read by BD_AP_Calculation_AbSt.py.
ablation_paths_Lucchi = {}
ablation_paths_Kasthuri = {}

# Detector trained and tested on the uncompressed images (one test result; dashed line of Figures 12-13).
# Read by plot_results_tikz.py.
orig_images_path_Lucchi = ""
orig_images_path_Kasthuri = ""

# Trained models that later stages start from: rate ("012" ... "100") -> checkpoint.
#   imgdom_models_*:   pixel-domain detector of the rate, trained on the decoded images (model_best.pth);
#                      read by Train_DT_Optuna.py (GDTT teacher) and Train_Detectron2_Optuna.py (setups "ProMIC",
#                      "MultiScale_3up")
#   gdtt_dt_models_*:  GDTT-trained LRB DT of the rate (Train_DT_Optuna.py, checkpoints/best_model.pt);
#                      read by Train_Detectron2_Optuna.py (setup "ProMIC")
#   base_gdtt_dt_models_*: GDTT-trained baseline DT of the rate (Train_DT_Optuna.py --baseline);
#                      read by Train_Detectron2_Optuna.py (setup "Baseline_GDTT_MFT", ablation row E)
imgdom_models_Lucchi = {}
imgdom_models_Kasthuri = {}
gdtt_dt_models_Lucchi = {}
gdtt_dt_models_Kasthuri = {}
base_gdtt_dt_models_Lucchi = {}
base_gdtt_dt_models_Kasthuri = {}

# Models of the MS(2+3up) multi-scale baseline, read by MultiScale_Inference.py:
#   ms_models_2up_*: rate ("012" ... "100") -> 2up model (Train_Detectron2_Optuna.py setup "Baseline", model_best.pth)
#   ms_models_3up_*: run ("Run1" ... "Run5") -> rate -> 3up model (setup "MultiScale_3up", phase_1/model_best.pth)
ms_models_2up_Lucchi = {}
ms_models_3up_Lucchi = {}
ms_models_2up_Kasthuri = {}
ms_models_3up_Kasthuri = {}
