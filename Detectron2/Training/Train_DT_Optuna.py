"""Optuna search for GDTT (Guided Domain Translator Training, ``Train_DT_Main_Func.main``).

Each trial trains a DT against the frozen pixel-domain layers of the pixel-domain detector of the rate
(``Utils/results_paths.py`` ``imgdom_models_<Lucchi|Kasthuri>``) and returns the val AP50 of the detector with that DT.
Search space: batch size 1-4, ``BASE_LR`` in {1e-4, ..., 1} (``suggest_int(1, 10000) / 10000``); momentum fixed at 0.949.

The GDTT-trained DTs are rows D (``--dt Baseline``) and H (``--dt LRB``) of the ablation tables (the DT with the
frozen pixel-domain detector), and initialise the DT of the setups ``Baseline_GDTT_MFT`` and ``ProMIC`` of
``Train_Detectron2_Optuna.py``.

Settings: the variables under ``if __name__ == "__main__":`` (dataset, rate, DT architecture, GPU, seed, study suffix,
number of trials), overridden by the command-line options, e.g.
``./run_Train_DT_Optuna.sh --dataset Lucchi++ --bpp 050 --dt Baseline``.
The study is stored in ``${CDIP_OPTUNA_DB}`` and resumed if it exists (``load_if_exists=True``): keep a
``study_suffix`` so that a rerun never adds trials to the published studies.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Training.Train_DT_Main_Func import main
from cdip_detection.Detectron2.Utils.results_paths import imgdom_models_Lucchi, imgdom_models_Kasthuri
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy
import traceback
import datetime

def objective(trial):
    config_dic = deepcopy(orig_config_dict)

    config_dic["General"]["Experiment_Name"] = "optuna/" + study_name + "/trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    config_dic["Dataset"]["Formatting"]["Input_bpp"] = bpp
    if baseline:
        config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["arch_idx"] = 0 # Baseline DT
    else:
        config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["arch_idx"] = 1 # LRB DT
    config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_bpp"] = config_dic["Dataset"]["Formatting"]["Input_bpp"]
    config_dic["General"]["Train"] = True

    # For Latent Representation Domain:
    config_dic["SOLVER"]["IMS_PER_BATCH"] = trial.suggest_int("Batch_Size", 1, 4)
    config_dic["SOLVER"]["BASE_LR"] = trial.suggest_int("Learning_Rate", 1, 10000) / 10000
    config_dic["SOLVER"]["MOMENTUM"] = 0.949
    # Pixel-domain detector of the rate (its stem + res2 are the GDTT targets)
    config_dic["MODEL"]["Detectron2_checkpoint_url"] = {"Lucchi++": imgdom_models_Lucchi,
                                                         "Kasthuri++": imgdom_models_Kasthuri}[dataset][bpp]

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
    bpp = "100"             # "012", "025", "050", "075", "100"
    baseline = False        # True: baseline DT (arch_idx 0); False: LRB DT (arch_idx 1, ProMIC)
    gpu = 0
    seed = None             # Dataset.DL_Seed; None = random sampler seed (as in the published GDTT runs)
    study_suffix = "_Test"  # keep a suffix: the published studies must not be resumed by mistake
    n_trials = 30

    # Command-line options override the settings above
    parser = argparse.ArgumentParser(description="Optuna search for GDTT (see the module docstring)")
    parser.add_argument("--dataset", default=dataset, choices=["Lucchi++", "Kasthuri++"])
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--dt", default="Baseline" if baseline else "LRB", choices=["LRB", "Baseline"])
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--seed", type=seed_arg, default=seed)
    parser.add_argument("--study_suffix", default=study_suffix)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    dataset, bpp, baseline, gpu, seed = args.dataset, args.bpp, args.dt == "Baseline", args.gpu, args.seed
    study_suffix, n_trials = args.study_suffix, args.n_trials

    config_path = cdip_paths.here(__file__, f"../cfgs/{dataset}/parameters_GDTT.json")
    orig_config_dict = cdip_paths.load_config(config_path)

    study_name = f"Train_{dataset.rstrip('+')}_GDTT_bpp{bpp}_{'Base' if baseline else 'LRB'}{study_suffix}"

    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=True),
                                load_if_exists=True)

    study.optimize(objective, n_trials=n_trials)
    print("Script Finished")
