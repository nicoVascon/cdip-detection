# cdip-detection: ProMIC object detection on JPEG AI latents

Code of the object-detection experiments of

> N. D. Vasconcellos, L. M. N. Tavora, R. Miragaia, C. Grilo and L. A. Thomaz,
> **"Efficient Medical Image Analysis in the JPEG-AI Compressed Domain"**, *IEEE Access*, vol. 14, pp. 148358–148380, 2026.
> [IEEE Xplore](https://ieeexplore.ieee.org/document/11703593) · doi:[10.1109/ACCESS.2026.3736317](https://doi.org/10.1109/ACCESS.2026.3736317)

**ProMIC** (Processing of Medical Images in the Compressed domain) runs computer-vision models directly on the
JPEG AI (VM 6.1) luma latent representation ŷ (160 channels, 1/16 of the image resolution), without decoding the
image. A **Domain Translator** (DT) replaces the first layers of a pixel-domain model and maps ŷ to the feature space
at the cut point; ProMIC's DT has a Lightweight Residual Block (LRB). It is trained by **GDTT** (Guided DT Training,
against the frozen first layers of the pixel-domain model) and merged with the pruned model by **MFT** (Merging
Fine-Tuning, two phases). This repository holds the detection part:

| Folder | Content |
|---|---|
| `Detectron2/` | Faster R-CNN R50-FPN with the DT, on **Lucchi++** and **Kasthuri++** (electron-microscopy mitochondria); also the compressed-domain baseline and its multi-scale version |
| `YOLO/` | YOLOv8m with the DT, on **CVC-ClinicDB** (colonoscopy polyps) |

Each model folder has `Models/` (the DT), `Training/` (training, Optuna searches, run scripts), `Utils/` (statistics,
BD metrics, p-values, figures, complexity), `cfgs/` (experiment configs) and a README with the instructions to train
the models and reproduce the results: [Detectron2/README.md](Detectron2/README.md), [YOLO/README.md](YOLO/README.md).

## Installation

```bash
git clone https://github.com/nicoVascon/cdip-detection.git cdip-detection
pip install -e "cdip-detection[detectron2]"   # Detectron2 part
pip install -e "cdip-detection[yolo]"         # YOLO part
```

The package is `cdip_detection` (e.g. `from cdip_detection.Detectron2.Models.DomainTranslator import DomainTranslator`).
Import project modules only through it: `Detectron2/Models/DomainTranslator.py` registers the DT in cdip-detectron2,
and a second import path would register it twice.

Dependencies (installed by the extras, pinned by git tag):

- [`cdip-core`](https://github.com/nicoVascon/cdip-core): paths, shared training utilities, `CustomTrainer`;
- [`cdip-detectron2`](https://github.com/nicoVascon/cdip-detectron2): Detectron2 fork that reads latent representations;
- [`cdip-yolo`](https://github.com/nicoVascon/cdip-yolo): Ultralytics 8.3.148 fork that reads latent representations.

The published results were obtained with Python 3.8 (PyTorch, CUDA GPUs); the YOLO part also runs with Python 3.11.
The `run_*.sh` scripts activate `venv_Detection_py3.8` (Detectron2 part, also used by the plotly / tikzplotly figure
scripts) or `venv_SAM2_py3.8` (YOLO part). On GPUs with compute capability ≥ 12 use a Python 3.11 environment and set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Paths

Nothing is hard-coded: data, results and external software locations come from `cdip_core.paths`. Copy
[`cdip_paths.example.yaml`](https://github.com/nicoVascon/cdip-core/blob/main/cdip_paths.example.yaml) to
`cdip_paths.yaml` in this repository (or a parent folder, or `~/.config/cdip/`) and fill in your folders, or set the
matching `CDIP_<NAME>` environment variables. JSON configs use `${CDIP_<NAME>}` placeholders. The `run_*.sh` scripts
activate their environment from a `venvs/` folder next to the repositories (`source …/venvs/<venv>/bin/activate`);
edit that line for your environment.

## Data

The models read the JPEG AI VM 6.1 luma latents (`YHat_*.pt`) and, for the pixel-domain references and GDTT, the
decoded images (`VM_*.png`) at five rates (0.12, 0.25, 0.50, 0.75 and 1.00 bpp, tagged `012` … `100`), plus the
JPEG AI `results_summary.csv` of each test set (target rate → measured bpp). The data are not distributed; all
locations come from the `cdip_core.paths` roots (`${CDIP_DATA}`, `${CDIP_JPEGAI_DATA}`, `${CDIP_WORKSPACE}`,
`${CDIP_RESULTS}`, `${CDIP_YOLO_SAM2}`).

| Dataset | Model | Images | Annotations |
|---|---|---|---|
| Lucchi++ (EM, mitochondria) | Detectron2 | `${CDIP_DATA}/Lucchi++/For_JPEG_AI/{train,val}`, test `${CDIP_DATA}/Lucchi++/Lucchi++/Test_In` (1024×768) | COCO JSON `${CDIP_WORKSPACE}/Detectron2/{train,valid,test}_detetron2_lucchi.json` |
| Kasthuri++ (EM, mitochondria) | Detectron2 | `${CDIP_DATA}/Kasthuri++/For_JPEG_AI/{split}_Padding_1664x1536` (padded to 1664×1536) | COCO JSON `…/{split}_Padding_1664x1536.json` |
| CVC-ClinicDB (colonoscopy, polyps) | YOLOv8m | `${CDIP_WORKSPACE}/Segmentation/datasets/CVC-ClinicDB/CVC_clinicdb/` (640×480 for JPEG AI) | YOLO txt labels (`labels/<split>/*.txt`: `cls cx cy w h`, normalised) |

**JPEG AI encodings** (`${CDIP_JPEGAI_DATA}`, JPEG AI VM 6.1, high operation point, tools on), one folder per split:
`results_Test_In_<Dataset>/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_<split>Set/` (Lucchi++) or
`…_LatRep_<split>_Padding_1664x1536/` (Kasthuri++), with
- `lat_rep/YHat_<name>_<W>x<H>_8bit_sRGB_<bpp>.pt`: the luma latent, a tensor `[1, 160, H/16, W/16]`;
- `rec/` decoded images `VM_<name>_<W>x<H>_8bit_sRGB_<bpp>.png` (pixel-domain references and GDTT);
- `results_summary.csv`: per target rate (`Target Bpp` = 12, 25, …) the measured `Bpp Mean` (x axis of the rate
  curves and BD metrics).

CVC-ClinicDB uses a YOLO-style tree: `JPEG-AI/<bpp>bpp/{LatRep,ImgDom}/{images,labels}/{train,val,test}` (`YHat_…pt`,
`VM_….png`), and `OrigImgs/` for the uncompressed images; the dataset YAMLs read by Ultralytics are
`${CDIP_WORKSPACE}/Segmentation/datasets/cfgs/CVC-ClinicDB/*.yaml` (`path:` contains `###bpp`, replaced by the rate).
The data loaders find each latent from the image name in the annotations with the `Dataset.Formatting` settings of the
config (`<Input_Prefix><stem>_<W>x<H>_<Input_Format>_<Input_bpp>.<Input_Extension>`).

**Outputs** (`Directories.base_algorithm_dir` + `General.Experiment_Name`; Optuna trials: `optuna/<study>/trial_<n>`):
- Detectron2, `${CDIP_RESULTS}/Detectron2/results/`: detector runs `phase_1/` (and `phase_2/` with MFT) with
  `config.json`, `model_best.pth`, `metrics.json`, `inference_<DatasetName>_<split>/inference_results.json`; GDTT runs
  `config.json`, `checkpoints/best_model.pt` (DT state dict), `inference_<split>/inference_results.json`;
- YOLO, `${CDIP_RESULTS}/Segmentation/YOLO/results/`: `phase_{1,2}/weights/best.pt` and
  `inference_<split>/inference_results.json` (`map`, `map50`, `map75`, `precision`, `recall`).

## Reproducing the article

Step-by-step instructions (training, evaluation, then seed statistics → BD metrics → p-values → figures) are in the
README of each model folder; the analysis method is summarised in [Analysis pipeline](#analysis-pipeline).

| Article | Detectron2 (Lucchi++, Kasthuri++) | YOLO (CVC-ClinicDB) |
|---|---|---|
| Models: ProMIC (GDTT + MFT), baseline, pixel-domain references | `Detectron2/Training/` | `YOLO/Training/` |
| Multi-scale baseline MS(2+3up) | `Detectron2/Training/MultiScale_Inference.py` | — |
| Tables 2–5: BD metrics | `Detectron2/Utils/BD_AP_Calculation_MultiRun.py`, `BD_AP_Calculation_AbSt.py` (Tables 2–4) | `YOLO/Utils/BD_AP_Calculation_MultiRun.py`, `BD_AP_Calculation_AbSt.py` (Tables 2, 5) |
| Table 9: complexity (GMACs) | `Detectron2/Utils/compute_flops.py` | `YOLO/Utils/compute_flops.py` |
| p-value tables | `Detectron2/Utils/get_stddev_seeds_SigTests.py` → `get_p-value_table.py` | `YOLO/Utils/get_stddev_seeds_SigTests.py` → `get_p-value_table.py` |
| Performance vs bpp | `Detectron2/Utils/plot_results_tikz.py` (Figures 12–13) | `YOLO/Utils/plot_results_tikz.py` (Figure 14) |
| Qualitative detections | — | `YOLO/Utils/get_visualizations.py` (Figure 19) |

### Analysis pipeline

The `Utils/` scripts read the test results of your runs from the dicts of `Utils/results_paths.py`
(`group → rate → path` or `group → rate → seed → path`, pointing at `inference_results.json` files); a setting in their
`__main__` block selects the dataset, and a run recomputes everything from those files.

1. **Per-run results**: `inference_results.json` (Detectron2: `AP`, `AP50`, `AP75`, … in %; YOLO: `map`, `map50`,
   `map75`, `precision`, `recall` in [0, 1]).
2. **Seed statistics** (`get_stddev_seeds.py`): mean and std over the 5 data-loader seeds of each group and rate, one
   CSV per metric (`;`-separated; columns `Model`, `Mean_<bpp>`, `Std_Dev_<bpp>`). `get_stddev_seeds_SigTests.py` adds
   the p-values (paired t-test by default) against the compressed-domain baseline.
3. **p-value tables** (`get_p-value_table.py`): LaTeX table of the p-values per rate.
4. **BD metrics** (`BD_AP_Calculation_MultiRun.py` from the seed means, `BD_AP_Calculation_AbSt.py` for the ablation
   models C–H): x = measured bpp (`Bpp Mean` of `results_summary.csv`), y = metric; each curve is interpolated with
   PCHIP and integrated (Simpson) over the common bpp range; BD = (∫curve − ∫reference) / range, the average metric
   difference against the pixel-domain model on the decoded images.
5. **Figures** (`plot_results_tikz.py`): PGFPlots `.tex` of the mean ± std curves; **complexity**
   (`compute_flops.py`): GMACs and parameters of the DT and of the pixel-domain layers it replaces.

## Checkpoints and results

The trained checkpoints and the result files of the article (test results, statistics, figure data) are not
distributed with this repository. **The checkpoints are available on request:** write to the corresponding author,
Nicolas D. Vasconcellos (nicolas.vasconcellos@ulo.pt).

To reproduce the results with your own runs:

1. Prepare the data ([Data](#data)) and train the models with the scripts of `Detectron2/Training/` and `YOLO/Training/`.
   The README of each model folder lists the steps in order: pixel-domain reference, GDTT, then ProMIC and the baseline
   for each rate and data-loader seed.
2. Fill the path file of the model folder with the paths of your runs: `Detectron2/Utils/results_paths.py` and
   `YOLO/Utils/results_paths.py`. Each entry says what to put in it and which script reads it. The trained models
   that a later stage starts from (the pixel-domain reference for GDTT, the GDTT-trained DT for MFT) are entries of
   the same files, so fill them as you go.
3. Run the analysis steps of the model folder's README (seed statistics → BD metrics → p-values → figures).

### Evaluating a Detectron2 checkpoint

Evaluate a model on the train, val and test sets of its dataset with the config it was trained with
(`--General.Train ""` = evaluation only; extra `--Section.Key value` arguments override config entries):

```bash
cd "$CDIP_RESULTS/Detectron2/results"
python /path/to/cdip-detection/Detectron2/Training/Train_Detectron2_Main_Func.py --config <config.json> \
    --General.Train "" --General.Experiment_Name <name> --inference_ckpt <checkpoint.pth>
```

- The datasets must be at the locations in the config (`${CDIP_DATA}`, `${CDIP_JPEGAI_DATA}` and the COCO annotation
  files under `${CDIP_RESULTS}/Detectron2/`), see [Paths](#paths).
- Results: `<name>/phase_1/inference_<split>/` (`inference_results.json` with AP, AP50, AP75, …;
  `coco_instances_results.json` with the predictions; a few visualisations). `--eval_saved_predictions True` re-scores
  saved predictions without running the model.

### Evaluating a YOLO checkpoint

YOLO checkpoints contain the whole model, Domain Translator included. Put the checkpoint at
`<base>/<name>/phase_1/weights/best.pt` and run, e.g. for a 0.12 bpp model:

```bash
cd YOLO/Training
./run_Train_YOLO_Main_Func.sh --General.Train "" --General.Experiment_Name <name> --Directories.base_algorithm_dir <base>/ \
    --Dataset.latRepCfg.Formatting.Input_bpp 012 --Dataset.latRepCfg.load_PD_data.Formatting.Input_bpp 012
```

Results: `<base>/<name>/phase_1/inference_<split>/inference_results.json` (`map50`, `map75`, `map`, …). The DT is
saved in the checkpoint with its weights, so `Domain_Translator.arch_idx` does not matter here.

## Citation

If you use this code, please cite the article ([CITATION.cff](CITATION.cff)):

```bibtex
@article{vasconcellos2026promic,
  author  = {Vasconcellos, Nicolas D. and Tavora, Luis M. N. and Miragaia, Rolando and Grilo, Carlos and Thomaz, Lucas A.},
  title   = {Efficient Medical Image Analysis in the {JPEG-AI} Compressed Domain},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {148358--148380},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3736317}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). The dependencies keep their own licenses:
cdip-detectron2 (Detectron2) is Apache-2.0 and cdip-yolo (Ultralytics) is AGPL-3.0, which Ultralytics also applies
to models derived from its YOLO models, such as the YOLO checkpoints trained with this code. Models trained on Lucchi++,
Kasthuri++ and CVC-ClinicDB are subject to the terms of use of those datasets (CVC-ClinicDB: research use only).
