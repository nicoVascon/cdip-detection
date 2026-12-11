"""Paths of your YOLO results and trained models (CVC-ClinicDB), read by the scripts of ``YOLO/``.

The trained checkpoints and the result files of the paper are not distributed (see the README), so these dicts are
empty: fill them with the paths of your own runs, then run the analysis scripts. Build the paths with ``cdip_paths``
(e.g. ``cdip_paths.RESULTS + "/Segmentation/YOLO/results/optuna/<study>/trial_<n>/..."``). A script that reads an entry
you did not fill stops with an error (``KeyError`` or file not found).

Rates: the JPEG AI target rates x 100, ``"012" "025" "050" "075" "100"``. A test result is the
``inference_results.json`` that ``Train_YOLO_Main_Func.py`` writes in ``<run>/phase_<k>/inference_test/``
(``Train_DT_Main_Func.py``: ``<run>/inference_test/``).
"""
from cdip_core import paths as cdip_paths

# Seed runs behind the mean ± std results, BD metrics and p-values (Figure 14; one run per data-loader seed):
# group -> rate -> seed ("seed_1", "seed_2", ...) -> test result. Groups:
#   "CD_GDTT":           GDTT-trained LRB DT without MFT (Train_DT_Optuna.py)
#   "ProMIC (2 Phases)": Train_YOLO_Optuna.py, ProMIC setup (test result of phase_2/)
#   "CD_Baseline":       Train_YOLO_Optuna.py, baseline setup (phase_1/)
# e.g. {"ProMIC (2 Phases)": {"012": {"seed_1": "...", ..., "seed_5": "..."}, ...}, "CD_Baseline": {...}, ...}
# Read by get_stddev_seeds.py and get_stddev_seeds_SigTests.py.
paths_dict_CVC = {}

# Pixel-domain reference of the BD metrics: YOLO fine-tuned and tested on the decoded images of each rate.
# "csv_file": the results_summary.csv of the JPEG AI encoding of the test set (columns "Target Bpp", "Bpp Mean"),
# then rate -> test result.
# e.g. {"csv_file": "...", "012": "...", "025": "...", "050": "...", "075": "...", "100": "..."}
# Read by BD_AP_Calculation_MultiRun.py, BD_AP_Calculation_AbSt.py and plot_results_tikz.py.
reference_paths_CVC = {}

# Ablation models of Table 5 (rows C-H, one run each): group -> rate -> test result. Groups: "CD_Baseline_MFT" (C),
# "CD_Baseline_GDTT" (D), "CD_Baseline_GDTT_MFT" (E), "CD_LRB" (F), "CD_LRB_MFT" (G), "CD_LRB_GDTT" (H).
# Read by BD_AP_Calculation_AbSt.py.
ablation_paths_CVC = {}

# YOLO tested on the uncompressed images (one test result; dashed line of Figure 14). Read by plot_results_tikz.py.
orig_images_path_CVC = ""

# Trained models that later stages start from (rate -> checkpoint), read by Train_YOLO_Optuna.py:
#   bestImgDomModels_dict:  pixel-domain YOLO of the rate (pixel_domain = True runs, weights/best.pt);
#                           used with load_pretrained_weights = True
#   GDTT_weights_dict:      GDTT-trained LRB DT of the rate (Train_DT_Optuna.py, checkpoints/best_model.pt);
#                           initialises the DT of the ProMIC setup (gdtt_enabled = True)
#   Base_GDTT_weights_dict: GDTT-trained baseline DT of the rate (Train_DT_Optuna.py with baseline = True)
bestImgDomModels_dict = {}
GDTT_weights_dict = {}
Base_GDTT_weights_dict = {}

# YOLO checkpoints of the qualitative figure (Figure 19), read by get_visualizations.py:
# model ("ProMIC", "Baseline") -> rate -> checkpoint (weights/best.pt of a run)
figure_models_CVC = {}
