"""Runs the MS(2+3up) multi-scale baseline (``MultiScale_BoxVoting.main``) for every rate and run.

For each run (``Run1``...``Run5``: five 3up trials of one Optuna study per rate) and each rate, fills
``Box_Voting.model_2up_weights`` / ``model_3up_weights`` from ``Utils/results_paths.py``
(``ms_models_2up_<Lucchi|Kasthuri>``, ``ms_models_3up_<Lucchi|Kasthuri>``: fill them with your trained models) and writes
the results to
``${CDIP_RESULTS}/Detectron2/results/MultiScale/MultiScale_Inference_<Lucchi|Kasthuri>_LatRep_bpp<bpp>_<run><suffix>/``.

Edit the variables under ``if __name__ == "__main__":`` (dataset, GPU, runs, rates, output suffix), then run
``python MultiScale_Inference.py`` from this folder's environment. Keep an ``out_suffix``: without one a rerun
overwrites the published outputs (read by ``Utils/get_stddev_seeds.py``).
"""
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Training.MultiScale_BoxVoting import main
from cdip_detection.Detectron2.Utils.results_paths import (ms_models_2up_Lucchi, ms_models_3up_Lucchi,
                                                          ms_models_2up_Kasthuri, ms_models_3up_Kasthuri)

weights_dicts = {
    "Lucchi++": (ms_models_2up_Lucchi, ms_models_3up_Lucchi),
    "Kasthuri++": (ms_models_2up_Kasthuri, ms_models_3up_Kasthuri),
}

if __name__ == "__main__":
    dataset = "Kasthuri++"                         # "Lucchi++" or "Kasthuri++"
    gpu = 0
    runs = ["Run1", "Run2", "Run3", "Run4", "Run5"]
    bpps = ["012", "025", "050", "075", "100"]
    out_suffix = "_Test"                           # "" writes into the published output folders

    cfg_dict_path = cdip_paths.here(__file__, f"../cfgs/{dataset}/parameters_LatRep_Train_MultiScale.json")
    weights_2up_dict, weights_3up_dict = weights_dicts[dataset]
    out_base_dir = cdip_paths.RESULTS + "/Detectron2/results/MultiScale"

    for run in runs:
        for bpp in bpps:
            print(f"Running MultiScale Inference for Run: {run} and bpp: {bpp}")
            struc_config_dic = cdip_paths.load_config(cfg_dict_path)
            struc_config_dic["Box_Voting"]["model_2up_weights"] = weights_2up_dict[bpp]
            struc_config_dic["Box_Voting"]["model_3up_weights"] = weights_3up_dict[run][bpp]
            struc_config_dic["Dataset"]["Formatting"]["Input_bpp"] = bpp
            struc_config_dic["Hardware"]["GPU"] = gpu
            struc_config_dic["output_dir"] = (f"{out_base_dir}/MultiScale_Inference_{dataset.rstrip('+')}_LatRep_bpp{bpp}_"
                                              f"{run}{out_suffix}")
            main(struc_config_dic)

    print("All done!")
