"""Optuna search for GDTT with YOLO on CVC-ClinicDB latents (``Train_DT_Main_Func.main``), objective: val ``map50``.

Each trial searches the batch size and the learning rate; the DT is ``arch_idx`` 0 (``baseline=True``) or 1 (LRB) and
the pixel-domain YOLO of the rate comes from ``bestImgDomModels_dict``. ``seed`` is the data-loader seed
(``Dataset.DL_Seed``; ``None``: unseeded, ultralytics' fixed default loader seed). A failed trial writes
``error.txt`` in its folder and is pruned.

The GDTT-trained DTs are rows D (``--dt Baseline``) and H (``--dt LRB``) of the ablation table (the DT with the frozen
pixel-domain YOLO), and initialise the DT of the setups ``Baseline_GDTT_MFT`` and ``ProMIC`` of ``Train_YOLO_Optuna.py``.

Settings: the variables under ``if __name__ == "__main__":``, overridden by the command-line options, e.g.
``./run_Train_DT_Optuna.sh --bpp 050 --dt Baseline`` (venv ``venv_SAM2_py3.8``). Trials go to
``<base_algorithm_dir>optuna/<study>/trial_<n>/``; studies are stored in ``cdip_paths.OPTUNA_DB`` and resumed when
they exist.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.YOLO.Training.Train_DT_Main_Func import main
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy
import os
import traceback
import datetime

# CVC_ClinicDB Dataset
bestImgDomModels_dict = {
    "012": (cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"),
    "025": (cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"),
    "050": (cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"),
    "075": (cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"),
    "100": (cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"),
}


def get_study_name(bpp, baseline):
    return f"Train_CVC_ClinicDB_GDTT_bpp{bpp}_{'Base' if baseline else 'LRB'}_YOLO"


def build_config(trial, orig_config_dict, study_name, gpu, bpp, baseline, seed):
    """Config of one trial (``trial``: an Optuna trial, or ``optuna.trial.FixedTrial`` to rebuild a run's config)."""
    config_dic = deepcopy(orig_config_dict)
    config_dic["General"]["Experiment_Name"] = "optuna/" + study_name + "/trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    config_dic["Dataset"]["latRepCfg"]["Formatting"]["Input_bpp"] = bpp
    config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["Formatting"]["Input_bpp"] = bpp
    config_dic["General"]["Train"] = True
    config_dic["SOLVER"]["early_stopping"]["enabled"] = True

    config_dic["SOLVER"]["IMS_PER_BATCH"] = trial.suggest_int("Batch_Size", 16, 64)
    config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-4, 1, log=True)
    if seed is None:
        config_dic["Dataset"].pop("DL_Seed", None)
    else:
        config_dic["Dataset"]["DL_Seed"] = seed

    config_dic["MODEL"]["weights"] = bestImgDomModels_dict[bpp]
    config_dic["General"]["Plot Pairs"] = True
    # config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 2 if baseline else 1  (previous numbering)
    config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 0 if baseline else 1  # baseline / LRB DT
    return config_dic



def seed_arg(s):
    """Command-line seed: an integer or "None"."""
    return None if s.lower() == "none" else int(s)

if __name__ == "__main__":
    config_path = cdip_paths.here(__file__, "../cfgs/CVC-ClinicDB/parameters_GDTT.json")
    gpu = 1
    bpp = "100"         # "012", "025", "050", "075" or "100"
    baseline = False    # True: baseline DT (arch_idx 0); False: LRB DT (arch_idx 1)
    seed = 123          # data-loader seed; None: unseeded
    n_trials = 30

    # Command-line options override the settings above
    parser = argparse.ArgumentParser(description="Optuna search for GDTT with YOLO (see the module docstring)")
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--dt", default="Baseline" if baseline else "LRB", choices=["LRB", "Baseline"])
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--seed", type=seed_arg, default=seed)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    bpp, baseline, gpu, seed, n_trials = args.bpp, args.dt == "Baseline", args.gpu, args.seed, args.n_trials

    orig_config_dict = cdip_paths.load_config(config_path)
    study_name = get_study_name(bpp, baseline)
    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=True),
                                load_if_exists=True)

    def objective(trial):
        config_dic = build_config(trial, orig_config_dict, study_name, gpu, bpp, baseline, seed)
        try:
            results = main(config_dic)
            print("Results: ", results)
            return results["val"]["map50"]
        except Exception:
            output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"]
            os.makedirs(output_dir, exist_ok=True)
            with open(output_dir + "/error.txt", "w") as f:
                f.write("\nDate: " + str(datetime.datetime.now()) + '\n\n')
                f.write("Exception in user code:\n")
                f.write("-" * 60 + '\n')
                traceback.print_exc(file=f)
                f.write("-" * 60 + '\n')
            raise optuna.TrialPruned()

    study.optimize(objective, n_trials=n_trials)
    print("Script Finished")
