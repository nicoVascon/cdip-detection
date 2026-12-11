# YOLO: ProMIC on CVC-ClinicDB

YOLOv8m ([cdip-yolo](https://github.com/nicoVascon/cdip-yolo), an Ultralytics 8.3.148 fork) whose first two layers
are replaced by a Domain Translator reading the JPEG AI latents. Dataset: CVC-ClinicDB (colonoscopy polyps). Install
with `pip install -e ".[yolo]"` from the repository root and set the paths (main [README](../README.md#paths)). The
published results were obtained in a Python 3.8 environment (`venv_SAM2_py3.8` in the `run_*.sh` scripts; edit their
`source` line for yours); Python 3.11 also works. The pixel-domain starting model is the YOLOv8m of YOLO-SAM 2
(`${CDIP_YOLO_SAM2}`, see the main [README](../README.md#data)).

Scripts are run from the repository's parent folder as modules (`python -m cdip_detection.YOLO.<folder>.<script>`) or
through the `run_*.sh` scripts in `Training/`. Most of them are **edit-and-run**: set the variables in their
`if __name__ == "__main__":` block first. Scripts that write results have an `out_suffix` setting (default `_Check` or
`_Test`) so that a rerun does not overwrite earlier outputs; set it to `""` to write the final files.

## Training

The paper's models were found by Optuna searches (one study per rate and data-loader seed, `DL_Seed` 101–105), stored in
`sqlite:///${CDIP_OPTUNA_DB}`; runs go to `${CDIP_RESULTS}/Segmentation/YOLO/results/optuna/<study>/trial_<n>/`.

The Optuna scripts take their settings from the command line (defaults: their `if __name__ == "__main__":` block);
run them from `Training/`.

Pixel-domain models and GDTT (run first; the later setups start from them):

| Step | Command (in `Training/`) | Next |
|---|---|---|
| 1. Pixel-domain reference (YOLOv8m fine-tuned on the decoded images of each rate) | `./run_Train_YOLO_Optuna.sh --setup PixelDomain --bpp <rate>` | best model → `Utils/results_paths.py` `bestImgDomModels_dict` |
| 2. GDTT of the LRB DT (row H) | `./run_Train_DT_Optuna.sh --dt LRB --bpp <rate>` | best DT → `GDTT_weights_dict` |
| 3. GDTT of the baseline DT (row D) | `./run_Train_DT_Optuna.sh --dt Baseline --bpp <rate>` | best DT → `Base_GDTT_weights_dict` |

Rows of the ablation table (Table 5; B and Proposed: one study per data-loader seed 101 … 105, the other rows one run
each):

| Row | DT | GDTT | MFT | Command (in `Training/`) |
|---|---|---|---|---|
| B (baseline) | baseline | — | — | `./run_Train_YOLO_Optuna.sh --setup Baseline --bpp <rate> --seed <seed>` |
| C | baseline | — | ✓ | `./run_Train_YOLO_Optuna.sh --setup Baseline_MFT --bpp <rate> --seed <seed>` |
| D | baseline | ✓ | — | step 3 (the GDTT DT with the frozen pixel-domain YOLO) |
| E | baseline | ✓ | ✓ | `./run_Train_YOLO_Optuna.sh --setup Baseline_GDTT_MFT --bpp <rate> --seed <seed>` |
| F | LRB | — | — | `./run_Train_YOLO_Optuna.sh --setup LRB --bpp <rate> --seed <seed>` |
| G | LRB | — | ✓ | `./run_Train_YOLO_Optuna.sh --setup LRB_MFT --bpp <rate> --seed <seed>` |
| H | LRB | ✓ | — | step 2 |
| Proposed (ProMIC) | LRB | ✓ | ✓ | `./run_Train_YOLO_Optuna.sh --setup ProMIC --bpp <rate> --seed <seed>` |

`<rate>` is `012` … `100`. With MFT or GDTT, YOLO starts from the pixel-domain model of step 1 and, with GDTT, the DT
from step 2 / 3 (otherwise from `MODEL.weights` of the config, the YOLOv8m of YOLO-SAM 2); MFT trains in two phases
(`phase_1/`, `phase_2/`). Baseline DT = `arch_idx` 0, LRB DT = `arch_idx` 1.

A single training or evaluation: `./run_Train_YOLO_Main_Func.sh --Section.Key value ...` (config
`cfgs/CVC-ClinicDB/parameters_LatRep_Train.json`). The `run_*.sh` scripts activate their environment (`source` line),
export the paths and run from `${CDIP_RESULTS}/Segmentation/YOLO/results`. The original-image reference is an
evaluation of the YOLO-SAM 2 `CVC_ClinicDB_yolov8m.pt` on the uncompressed images:
`./run_Train_YOLO_Main_Func.sh --config "$PWD/../cfgs/CVC-ClinicDB/parameters_ImgDom_OrigImgs_Train.json" --General.Train ""
--MODEL.validate_on_base_model true` (in `Training/`; the script runs from the results folder, so pass `--config` as an
absolute path).

## Evaluating a checkpoint

See the main [README](../README.md#evaluating-a-yolo-checkpoint). The trained checkpoints of the article are available
on request ([Checkpoints and results](../README.md#checkpoints-and-results)).

## Reproducing the tables and figures

First fill `Utils/results_paths.py` with the test results of your runs (one run per rate and seed, the pixel-domain
reference, the original-image result and the ablation models C–H; each entry says what to put in it). Run the steps in this order; each one reads the
outputs of the previous ones. Outputs go to `${CDIP_RESULTS}/Segmentation/YOLO/results/`.

| Step | Command (`python -m cdip_detection.YOLO.Utils.<script>`) | Settings | Output | Paper |
|---|---|---|---|---|
| 1. Mean ± std over the seeds | `get_stddev_seeds` | `out_suffix` | `VarSeed_<metric>_Opt.csv` | tables |
| 2. BD metrics of the seed means (Baseline, Proposed) | `BD_AP_Calculation_MultiRun` | `metrics` | `bd_metrics_from_means_bpp.csv` | Tables 2 and 5 |
| 3. BD metrics of the ablation models C–H | `BD_AP_Calculation_AbSt` | `metrics` | `bd_values_CVC_ClinicDB_AbSt.csv` | Table 5 |
| 4. Significance tests (paired t-test vs the baseline) | `get_stddev_seeds_SigTests` | `out_suffix` | `Significance_Tests/VarSeed_CVC_ClinicDB_<metric>_SigTests.csv` | — |
| 5. p-value table | `get_p-value_table` | `out_suffix` | `Significance_Tests/p_values_table_CVC_ClinicDB.tex` | p-value table |
| 6. Performance vs bpp | `plot_results_tikz` | `figures` (`fig14`) | `graphs/CVC_ClinicDB/plot_CVC_ClinicDB_<metric>_stats.tex` | Figure 14 |
| Qualitative detections | `get_visualizations` | `model` (`ProMIC` / `Baseline`), `rates` | `Visualizations/CVC_ClinicDB_YOLO_<rate>bpp_<model>/` | Figure 19 |
| Complexity (GMACs, parameters) | `compute_flops` | — | printed | Table 9 |

`get_visualizations` reads its models from `figure_models_CVC` (model → rate → checkpoint). BD metrics use the measured mean bpp of the
JPEG AI test-set `results_summary.csv`, PCHIP interpolation and Simpson integration (`scipy.integrate.simps`, which
needs SciPy < 1.14). Method: main [README](../README.md#analysis-pipeline).
