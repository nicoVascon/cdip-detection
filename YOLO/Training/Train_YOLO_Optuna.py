"""Optuna studies for YOLOv8 on CVC-ClinicDB (``Train_YOLO_Main_Func.main``), objective: val ``map50``.

Each trial searches the batch size (``1 … max_batch_size``), the learning rate and, with MFT, the 2nd-phase learning
rate. Latent domain (default): the data-loader seed is fixed by ``seed`` (``None``: unseeded). ``setup`` selects the
experiment (``SETUPS``; letters: rows of the ablation table; rows D and H, GDTT only, are ``Train_DT_Optuna.py``):
- ``"Baseline"`` (B): baseline DT (``arch_idx`` 0), YOLO from the config's ``MODEL.weights``, no MFT
  → study ``Train_CVC_ClinicDB_LatRep_bpp<rate>_YOLO_Baseline[_DLSeed<seed>]``;
- ``"Baseline_MFT"`` (C), ``"Baseline_GDTT_MFT"`` (E), ``"LRB"`` (F), ``"LRB_MFT"`` (G): DT, GDTT initialisation and
  MFT as named → study ``…_YOLO_<setup>[_DLSeed<seed>]``;
- ``"ProMIC"`` (Proposed): LRB DT (``arch_idx`` 1) initialised from ``GDTT_weights_dict``, MFT
  → study ``Train_CVC_ClinicDB_LatRep_bpp<rate>_YOLO_2Phases_2LR[_DLSeed<seed>]``;
- ``"PixelDomain"``: see below.
With MFT or GDTT, YOLO starts from the pixel-domain model of the rate (``bestImgDomModels_dict``,
``load_pretrained_weights``) instead of the config's ``MODEL.weights``; GDTT initialises the DT from
``GDTT_weights_dict`` (LRB) or ``Base_GDTT_weights_dict`` (baseline).
Pixel domain (``pixel_domain=True``, config ``parameters_ImgDom_Train.json``): fine-tune ``MODEL.weights`` on the
decoded images of the rate → study ``Train_CVC_ClinicDB_ImgDom_bpp<rate>_FromPreTrain_YOLO`` (the decoded-image
reference and ``bestImgDomModels_dict``).
The per-rate models (``bestImgDomModels_dict``, ``GDTT_weights_dict``, ``Base_GDTT_weights_dict``) are read from
``YOLO/Utils/results_paths.py``: fill them with your trained models.

Settings: the variables under ``if __name__ == "__main__":``, overridden by the command-line options, e.g.
``./run_Train_YOLO_Optuna.sh --setup LRB_MFT --bpp 050 --seed 101``; ``run_Train_YOLO_Optuna.sh`` runs from (cwd
``${CDIP_RESULTS}/Segmentation/YOLO/results``; trials go to ``optuna/<study>/trial_<n>/``). Studies are stored in
``cdip_paths.OPTUNA_DB`` and resumed when they exist.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.YOLO.Training.Train_YOLO_Main_Func import main
from cdip_detection.YOLO.Utils.results_paths import bestImgDomModels_dict, GDTT_weights_dict, Base_GDTT_weights_dict
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy

# setup: (baseline DT, MFT, start from the pixel-domain model of the rate, DT initialised from GDTT)
SETUPS = {
    "Baseline":          (True,  False, False, False),  # B
    "Baseline_MFT":      (True,  True,  True,  False),  # C
    "Baseline_GDTT_MFT": (True,  True,  True,  True),   # E
    "LRB":               (False, False, False, False),  # F
    "LRB_MFT":           (False, True,  True,  False),  # G
    "ProMIC":            (False, True,  True,  True),   # Proposed
    "PixelDomain":       (False, False, False, False),  # fine-tuning on the decoded images (pixel_domain)
}


def seed_arg(s):
    """Command-line seed: an integer or "None"."""
    return None if s.lower() == "none" else int(s)


def get_study_name(bpp, baseline, fine_tuning, gdtt_enabled, seed, pixel_domain=False):
    """Study name; the setups of the paper keep their published names (``Baseline``, ``2Phases_2LR``, ``FromPreTrain``)."""
    if pixel_domain:
        return f"Train_CVC_ClinicDB_ImgDom_bpp{bpp}_FromPreTrain_YOLO"
    if baseline and not fine_tuning and not gdtt_enabled:
        variant = "Baseline"
    elif not baseline and fine_tuning and gdtt_enabled:
        variant = "2Phases_2LR"
    else:
        variant = f"{'Baseline' if baseline else 'LRB'}{'_GDTT' if gdtt_enabled else ''}{'_MFT' if fine_tuning else ''}"
    return f"Train_CVC_ClinicDB_LatRep_bpp{bpp}_YOLO_{variant}" + (f"_DLSeed{seed}" if seed is not None else "")


def build_config(trial, orig_config_dict, study_name, gpu, bpp, seed, baseline, fine_tuning,
                 load_pretrained_weights, gdtt_enabled, pixel_domain=False, max_batch_size=20):
    """Config of one trial (``trial``: an Optuna trial, or ``optuna.trial.FixedTrial`` to rebuild a run's config).

    ``pixel_domain``: ``orig_config_dict`` is ``parameters_ImgDom_Train.json``; only the decoded-image rate, the search
    and single-phase training are set (``seed``, ``baseline``, ``fine_tuning``, ``load_pretrained_weights`` and
    ``gdtt_enabled`` are ignored).
    """
    config_dic = deepcopy(orig_config_dict)
    config_dic["Directories"]["base_algorithm_dir"] = "optuna/" + study_name + "/"
    config_dic["General"]["Experiment_Name"] = "trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    if not pixel_domain:
        config_dic["Dataset"]["latRepCfg"]["Formatting"]["Input_bpp"] = bpp
    config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["Formatting"]["Input_bpp"] = bpp
    config_dic["General"]["Train"] = True
    config_dic["SOLVER"]["early_stopping"]["enabled"] = True

    config_dic["SOLVER"]["IMS_PER_BATCH"] = trial.suggest_int("Batch_Size", 1, max_batch_size)
    config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-8, 1e-1, log=True)
    if pixel_domain:
        config_dic["Fine_Tuning"] = {"enable": False}  # read by Train_YOLO_Main_Func.main
        return config_dic
    if fine_tuning:
        config_dic["SOLVER"]["2ndPhase_LR"] = trial.suggest_float("Learning_Rate_2ndPhase", 1e-7, 1e-4, log=True)
    config_dic["Dataset"]["latRepCfg"]["DL_Seed"] = seed

    if load_pretrained_weights:
        config_dic["MODEL"]["weights"] = bestImgDomModels_dict[bpp]
        if gdtt_enabled:
            weights = Base_GDTT_weights_dict if baseline else GDTT_weights_dict
            config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["weights"] = weights[bpp]
    config_dic["Fine_Tuning"]["enable"] = fine_tuning
    # config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 2 if baseline else 1  (previous numbering)
    config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 0 if baseline else 1  # baseline / LRB DT
    return config_dic


if __name__ == "__main__":
    # pixel_domain = False            # True: fine-tune on the decoded images (parameters_ImgDom_Train.json)
    # config_path = cdip_paths.here(__file__, "../cfgs/CVC-ClinicDB/" + ("parameters_ImgDom_Train.json" if pixel_domain
    #                                                                   else "parameters_LatRep_Train.json"))
    setup = "Baseline"              # one of SETUPS (see the module docstring)
    gpu = 0
    bpp = "100"                     # "012", "025", "050", "075" or "100"
    seed = None                     # data-loader seed (paper seed runs: 101 ... 105); None: unseeded
    # baseline = True                 # True: baseline DT (arch_idx 0); False: LRB DT (arch_idx 1)
    # fine_tuning = False             # MFT (2 phases)
    # load_pretrained_weights = False  # True: start from the pixel-domain model of the rate; False: MODEL.weights
    # gdtt_enabled = False            # initialise the DT from its GDTT weights (needs load_pretrained_weights)
    max_batch_size = 20             # Batch_Size search range 1 ... max_batch_size
    n_trials = 1

    # Command-line options override the settings above
    parser = argparse.ArgumentParser(description="Optuna search for YOLO (see the module docstring)")
    parser.add_argument("--setup", default=setup, choices=list(SETUPS))
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--seed", type=seed_arg, default=seed)
    parser.add_argument("--max_batch_size", type=int, default=max_batch_size)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    setup, bpp, gpu, seed, max_batch_size, n_trials = (args.setup, args.bpp, args.gpu, args.seed, args.max_batch_size,
                                                       args.n_trials)
    baseline, fine_tuning, load_pretrained_weights, gdtt_enabled = SETUPS[setup]
    pixel_domain = setup == "PixelDomain"
    config_path = cdip_paths.here(__file__, "../cfgs/CVC-ClinicDB/" + ("parameters_ImgDom_Train.json" if pixel_domain
                                                                      else "parameters_LatRep_Train.json"))

    orig_config_dict = cdip_paths.load_config(config_path)
    study_name = get_study_name(bpp, baseline, fine_tuning, gdtt_enabled, seed, pixel_domain)
    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=True),
                                load_if_exists=True)

    def objective(trial):
        config_dic = build_config(trial, orig_config_dict, study_name, gpu, bpp, seed, baseline, fine_tuning,
                                  load_pretrained_weights, gdtt_enabled, pixel_domain, max_batch_size)
        results = main(config_dic)
        print("Results: ", results)
        return results["val"]["map50"]

    study.optimize(objective, n_trials=n_trials)
    print("Script Finished")
