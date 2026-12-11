# Detectron2: ProMIC on Lucchi++ and Kasthuri++

Faster R-CNN R50-FPN ([cdip-detectron2](https://github.com/nicoVascon/cdip-detectron2)) whose stem and `res2` are
replaced by a Domain Translator reading the JPEG AI latents. Datasets: Lucchi++ and Kasthuri++ (electron-microscopy
mitochondria). Install with `pip install -e ".[detectron2]"` from the repository root and set the paths (main
[README](../README.md#paths)). The published results were obtained in a Python 3.8 environment (`venv_Detection_py3.8`
in the `run_*.sh` scripts; edit their `source` line for yours).

Scripts are run from the repository's parent folder as modules (`python -m cdip_detection.Detectron2.<folder>.<script>`)
or through the `run_*.sh` scripts in `Training/`. Most of them are **edit-and-run**: set the variables in their
`if __name__ == "__main__":` block first. Scripts that write results have an `out_suffix` setting (default `_Test` or
`_Check`) so that a rerun does not overwrite earlier outputs; set it to `""` to write the final files.

## Training

The paper's models were found by Optuna searches (one study per rate and data-loader seed, `DL_Seed` 101–105). Studies
are stored in `sqlite:///${CDIP_OPTUNA_DB}`; runs go to `${CDIP_RESULTS}/Detectron2/results/optuna/<study>/trial_<n>/`.

The Optuna scripts take their settings from the command line (defaults: their `if __name__ == "__main__":` block);
run them from `Training/`. Keep a `--study_suffix` (default `_Test`) so that a rerun never resumes an existing study.

Pixel-domain models and GDTT (run first; the later setups start from them):

| Step | Command (in `Training/`) | Next |
|---|---|---|
| 1. Pixel-domain reference (trained on the decoded images of each rate) | `./run_Train_Detectron2_Main_Func.sh --config "$PWD/../cfgs/<dataset>/parameters_ImgDom_Train_DecImgs.json" --General.Train true --Dataset.Formatting.Input_bpp <rate> --General.Experiment_Name <name>` | best model → `Utils/results_paths.py` `imgdom_models_<Lucchi\|Kasthuri>` |
| 2. GDTT of the LRB DT (row H) | `./run_Train_DT_Optuna.sh --dataset <dataset> --bpp <rate> --dt LRB` | best DT → `gdtt_dt_models_<Lucchi\|Kasthuri>` |
| 3. GDTT of the baseline DT (row D) | `./run_Train_DT_Optuna.sh --dataset <dataset> --bpp <rate> --dt Baseline` | best DT → `base_gdtt_dt_models_<Lucchi\|Kasthuri>` |

Rows of the ablation tables (Tables 3–4; B and Proposed: one study per data-loader seed 101 … 105, the other rows one
run each):

| Row | DT | GDTT | MFT | Command (in `Training/`) |
|---|---|---|---|---|
| B (baseline) | baseline | — | — | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup Baseline --seed <seed>` |
| C | baseline | — | ✓ | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup Baseline_MFT --seed <seed>` |
| D | baseline | ✓ | — | step 3 (the GDTT DT with the frozen pixel-domain detector) |
| E | baseline | ✓ | ✓ | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup Baseline_GDTT_MFT --seed <seed>` |
| F | LRB | — | — | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup LRB --seed <seed>` |
| G | LRB | — | ✓ | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup LRB_MFT --seed <seed>` |
| H | LRB | ✓ | — | step 2 |
| Proposed (ProMIC) | LRB | ✓ | ✓ | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup ProMIC --seed <seed>` |
| MS(2+3up) baseline, 3up model | multi-scale | — | — | `./run_Train_Detectron2_Optuna.sh --dataset <dataset> --bpp <rate> --setup MultiScale_3up --seed <seed>` |

`<dataset>` is `Lucchi++` or `Kasthuri++`, `<rate>` `012` … `100`. With MFT or GDTT the detector starts from the
pixel-domain model of step 1 and, with GDTT, the DT from step 2 / 3; MFT trains in two phases (`phase_1/`, `phase_2/`).
Baseline DT = `arch_idx` 0, LRB DT = `arch_idx` 1. The MS(2+3up) baseline fuses a `Baseline` model (2up) and a
`MultiScale_3up` model by box voting: `Training/MultiScale_Inference.py` (settings `dataset`, `runs`, `bpps`, `gpu`;
models: `ms_models_2up_<dataset>` and `ms_models_3up_<dataset>` in `Utils/results_paths.py`).

A single training or evaluation: `./run_Train_Detectron2_Main_Func.sh --config <absolute path of cfg.json> --Section.Key value ...`
(the script runs from the results folder, so a relative `--config` path does not resolve).
The `run_*.sh` scripts activate their environment (`source` line), export the paths
(`eval "$(python3 -m cdip_core.paths)"`) and run from `${CDIP_RESULTS}/Detectron2/results/`:
`run_Train_Detectron2_Main_Func.sh` (`Train_Detectron2_Main_Func.py`, default config
`cfgs/Lucchi++/parameters_LatRep_Train.json`), `run_Train_Detectron2_Optuna.sh` (`Train_Detectron2_Optuna.py`) and
`run_Train_DT_Optuna.sh` (`Train_DT_Optuna.py`).

## Evaluating a checkpoint

See the main [README](../README.md#evaluating-a-detectron2-checkpoint). The trained checkpoints of the article are
available on request ([Checkpoints and results](../README.md#checkpoints-and-results)).

## Reproducing the tables and figures

First fill `Utils/results_paths.py` with the test results of your runs (one run per rate and seed, the pixel-domain
reference, the original-image result and the ablation models C–H; each entry says what to put in it). Run the steps in this order; each one reads the
outputs of the previous ones. Outputs go to `${CDIP_RESULTS}/Detectron2/results/`.

| Step | Command (`python -m cdip_detection.Detectron2.Utils.<script>`) | Settings | Output | Paper |
|---|---|---|---|---|
| 1. Mean ± std over the seeds | `get_stddev_seeds` | `dataset`, `multi_scale = True` | `VarSeed_<Lucchi\|Kasthuri>_<metric>_Opt_wMultiScale.csv` | tables |
| 2. BD-AP of the seed means (Baseline, MS(2+3up), Proposed) | `BD_AP_Calculation_MultiRun` | `dataset`, `multi_scale = True` | `MultiScale/BD_Metrics/bd_metrics_from_means_bpp_<Lucchi\|Kasthuri>.csv` | Tables 2–4 |
| 3. BD-AP of the ablation models C–H | `BD_AP_Calculation_AbSt` | `dataset` | `bd_metrics_from_means_bpp_<Lucchi\|Kasthuri>_AbSt.csv` | Tables 3–4 |
| 4. Significance tests (paired t-test vs the baseline) | `get_stddev_seeds_SigTests` | `dataset` | `Significance_Tests/VarSeed_<…>_<metric>_SigTests.csv` | — |
| 5. p-value table | `get_p-value_table` | `dataset` | `Significance_Tests/p_values_table_<Lucchi\|Kasthuri>.tex` | p-value tables |
| 6. Performance vs bpp | `plot_results_tikz` | `figures` (`fig12`, `fig13`) | `graphs/paper/<dataset>/plot_<dataset>_<metric>_stats_wMultiScale.tex` | Figures 12–13 |
| Complexity (GMACs, parameters) | `compute_flops` | `model` (`DT` / `Detectron2`), `dataset`, `arch_idx` | printed | Table 9 |

BD metrics use the measured mean bpp of the JPEG AI test-set `results_summary.csv`, PCHIP interpolation and Simpson
integration (`scipy.integrate.simps`, which needs SciPy < 1.14). Method: main [README](../README.md#analysis-pipeline).
