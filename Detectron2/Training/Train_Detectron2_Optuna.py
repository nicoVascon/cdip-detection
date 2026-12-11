"""Optuna search for the Detectron2 detector on JPEG AI latents (``Train_Detectron2_Main_Func.main``).

Each trial trains a Faster R-CNN with a Domain Translator (DT) and returns its val AP50. ``setup`` selects one of the
experiments of the paper (letters: rows of the ablation tables; rows D and H, GDTT only, are ``Train_DT_Optuna.py``):

- ``"ProMIC"`` (Proposed): LRB DT (``arch_idx`` 1), detector initialised with the pixel-domain model of the rate
  (``Utils/results_paths.py`` ``imgdom_models_<Lucchi|Kasthuri>``), DT initialised with the GDTT-trained DT of the rate
  (``gdtt_dt_models_<Lucchi|Kasthuri>``), MFT (two phases; also searches ``Learning_Rate_2ndPhase``).
- ``"Baseline"`` (row B): baseline DT (``arch_idx`` 0), detector initialised from the template's COCO weights, no MFT.
- ``"Baseline_MFT"`` (C): baseline DT, detector initialised with the pixel-domain model of the rate, MFT.
- ``"Baseline_GDTT_MFT"`` (E): as C, DT initialised with the GDTT-trained baseline DT of the rate
  (``base_gdtt_dt_models_<Lucchi|Kasthuri>``).
- ``"LRB"`` (F): LRB DT (``arch_idx`` 1), detector initialised from the COCO weights, no MFT.
- ``"LRB_MFT"`` (G): LRB DT, detector initialised with the pixel-domain model of the rate, MFT.
- ``"MultiScale_3up"``: 3up model of the MS(2+3up) baseline (``arch_idx`` 5, scale 2.0, ``Directory["2x"]``), detector
  initialised with the pixel-domain model of the rate, no MFT. Its 2up model is the ``"Baseline"`` setup
  (see ``MultiScale_BoxVoting.py``).

Search space: ``Batch_Size`` (Lucchi++ 1-12, Kasthuri++ 1-2), ``Learning_Rate`` 1e-6-1e-1 (log), ``Final_Learning_Rate``
(subtracted from the LR; Lucchi++ 1e-6-1e-3, Kasthuri++ 1e-8-1e-6, log), ``Initial_Iteration`` 100-2000,
``Number_of_Steps`` 0-100, ``Iteration_Step`` 100-1000. The best checkpoint is selected on val AP50.

Settings: the variables under ``if __name__ == "__main__":`` (dataset, rate, setup, GPU, seed, study suffix, number
of trials), overridden by the command-line options of the same names, e.g.
``./run_Train_Detectron2_Optuna.sh --dataset Lucchi++ --bpp 050 --setup LRB_MFT --seed 101``.
The study is stored in ``${CDIP_OPTUNA_DB}`` and resumed if it exists (``load_if_exists=True``): keep a
``study_suffix`` so that a rerun never adds trials to the published studies.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Training.Train_Detectron2_Main_Func import main
from cdip_detection.Detectron2.Utils.results_paths import (imgdom_models_Lucchi, imgdom_models_Kasthuri,
                                                          gdtt_dt_models_Lucchi, gdtt_dt_models_Kasthuri,
                                                          base_gdtt_dt_models_Lucchi, base_gdtt_dt_models_Kasthuri)
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy
import traceback
import datetime

SETUPS = {
    # setup: (arch_idx, init from the pixel-domain model, init the DT from GDTT, MFT, multi-scale)
    "ProMIC":            (1, True,  True,  True,  False),   # Proposed
    "Baseline":          (0, False, False, False, False),  # B
    "Baseline_MFT":      (0, True,  False, True,  False),  # C
    "Baseline_GDTT_MFT": (0, True,  True,  True,  False),  # E
    "LRB":               (1, False, False, False, False),  # F
    "LRB_MFT":           (1, True,  False, True,  False),  # G
    "MultiScale_3up":    (5, True,  False, False, True),
}

def objective(trial):
    config_dic = deepcopy(orig_config_dict)
    arch_idx, load_pretrained_weights, gdtt_enabled, fine_tune, multi_scale = SETUPS[setup]

    config_dic["General"]["Experiment_Name"] = "optuna/" + study_name + "/trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    config_dic["Dataset"]["Formatting"]["Input_bpp"] = bpp
    config_dic["General"]["Train"] = True
    config_dic["SOLVER"]["early_stopping"]["enabled"] = True
    if load_pretrained_weights:
        imgdom_models = {"Lucchi++": imgdom_models_Lucchi, "Kasthuri++": imgdom_models_Kasthuri}[dataset]
        config_dic["MODEL"]["Detectron2_checkpoint_url"] = imgdom_models[bpp]
    if gdtt_enabled:
        # gdtt_dt_models = {"Lucchi++": gdtt_dt_models_Lucchi, "Kasthuri++": gdtt_dt_models_Kasthuri}[dataset]
        if arch_idx == 0:  # baseline DT
            gdtt_dt_models = {"Lucchi++": base_gdtt_dt_models_Lucchi, "Kasthuri++": base_gdtt_dt_models_Kasthuri}[dataset]
        else:
            gdtt_dt_models = {"Lucchi++": gdtt_dt_models_Lucchi, "Kasthuri++": gdtt_dt_models_Kasthuri}[dataset]
        config_dic["MODEL"]["LatentRepBridge"]["weights"] = gdtt_dt_models[bpp]
    config_dic["Fine_Tuning"]["Fine_Tune"] = fine_tune
    config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["arch_idx"] = arch_idx
    if multi_scale:
        config_dic["MODEL"]["LatentRepBridge"]["MultiScale"]["scale"] = 2.0
        config_dic["INPUT"]["MIN_SIZE_TRAIN"] = ()
        config_dic["Dataset"]["Directory"] = config_dic["Dataset"]["Directory"]["2x"]

    config_dic["SOLVER"]["BEST_CHECKPOINTER"]["METRIC"] = f"{dataset}_Dataset_LatRep_val/bbox/AP50"
    if dataset == "Lucchi++":
        config_dic["SOLVER"]["IMS_PER_BATCH"] = trial.suggest_int("Batch_Size", 1, 12)
        config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-6, 1e-1, log=True)
        config_dic["SOLVER"]["final_lr"] = config_dic["SOLVER"]["BASE_LR"] - trial.suggest_float("Final_Learning_Rate", 1e-6, 1e-3, log=True)
    else: # Kasthuri++
        config_dic["SOLVER"]["IMS_PER_BATCH"] = trial.suggest_int("Batch_Size", 1, 2)
        config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-6, 1e-1, log=True)
        config_dic["SOLVER"]["final_lr"] = config_dic["SOLVER"]["BASE_LR"] - trial.suggest_float("Final_Learning_Rate", 1e-8, 1e-6, log=True)
    config_dic["SOLVER"]["initial_iter"] = trial.suggest_int("Initial_Iteration", 100, 2000)
    config_dic["SOLVER"]["num_steps"] = trial.suggest_int("Number_of_Steps", 0, 100)
    config_dic["SOLVER"]["iter_step"] = trial.suggest_int("Iteration_Step", 100, 1000)
    if fine_tune:
        config_dic["SOLVER"]["2ndPhase_LR"] = trial.suggest_float("Learning_Rate_2ndPhase", 1e-6, 1e-1, log=True)

    config_dic["Dataset"]["DL_Seed"] = seed
    try:
        results = main(config_dic)
        print("Results: ", results)
        return results["val"]["AP50"]
    except Exception as e:
        output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"]
        with open(output_dir + "/error.txt", "w") as f:
            curr_dt_time = datetime.datetime.now()
            f.write("\nDate: " + str(curr_dt_time) + '\n\n')
            f.write("Exception in user code:\n")
            f.write("-"*60 + '\n')
            traceback.print_exc(file=f)
            f.write("-"*60 + '\n')
        raise optuna.TrialPruned()


def seed_arg(s):
    """Command-line seed: an integer or "None"."""
    return None if s.lower() == "none" else int(s)

if __name__ == "__main__":
    dataset = "Kasthuri++"  # "Lucchi++" or "Kasthuri++"
    bpp = "012"             # "012", "025", "050", "075", "100"
    setup = "ProMIC"        # one of SETUPS (see the module docstring)
    gpu = 0
    seed = 101              # Dataset.DL_Seed; the published runs used 101-105, one study per seed
    study_suffix = "_Test"  # keep a suffix: the published studies must not be resumed by mistake
    n_trials = 30

    # Command-line options override the settings above
    parser = argparse.ArgumentParser(description="Optuna search for the Detectron2 detector (see the module docstring)")
    parser.add_argument("--dataset", default=dataset, choices=["Lucchi++", "Kasthuri++"])
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--setup", default=setup, choices=list(SETUPS))
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--seed", type=seed_arg, default=seed)
    parser.add_argument("--study_suffix", default=study_suffix)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    dataset, bpp, setup, gpu, seed = args.dataset, args.bpp, args.setup, args.gpu, args.seed
    study_suffix, n_trials = args.study_suffix, args.n_trials

    template = "parameters_LatRep_Train_MultiScale.json" if SETUPS[setup][4] else "parameters_LatRep_Train.json"
    config_path = cdip_paths.here(__file__, f"../cfgs/{dataset}/{template}")
    orig_config_dict = cdip_paths.load_config(config_path)

    study_name = f"Train_{dataset.rstrip('+')}_LatRep_bpp{bpp}_{setup}_DLSeed{seed}{study_suffix}"

    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=True),
                                load_if_exists=True)

    study.optimize(objective, n_trials=n_trials)
    print("Script Finished")
