"""Train and evaluate YOLOv8 (cdip-yolo fork) on images or on JPEG AI latents, with optional MFT.

The DT is inserted by cdip-yolo from ``Dataset.latRepCfg``. With ``Fine_Tuning.enable`` (MFT), phase 1 trains with
the first 10 layers frozen (``freeze_layer``); phase 2 restarts from ``MODEL.weights`` with ``latRepCfg.Model_Ckpt``
= phase 1's ``best.pt``, nothing frozen and ``lr0 = SOLVER.2ndPhase_LR``. Each phase folder
(``<base_algorithm_dir><Experiment_Name>/phase_<n>/``) gets the ``config.json`` it ran with. Then ``weights/best.pt``
of the last phase is evaluated on train, val and test → ``inference_<split>/inference_results.json``.

Run: ``python Train_YOLO_Main_Func.py --config ../cfgs/<dataset>/parameters_*.json --Section.Key value``, or ``main()``
from ``Train_YOLO_Optuna.py``.
"""
from cdip_core import paths as cdip_paths
import os
import json
from ultralytics import YOLO
from yaml_config_override import add_arguments
import torch


def on_val_start_callback(validator):
    validator.args.latRepCfg["load_PD_data"]["enable"] = True


def on_val_end_callback(validator):
    validator.args.latRepCfg["load_PD_data"]["enable"] = False


def print_dict_recursive(d, indent=0):
    for key, value in d.items():
        prefix = "\t" * indent
        if isinstance(value, dict):
            print(f"{prefix}{key} :")
            print_dict_recursive(value, indent + 1)
        else:
            print(f"{prefix}{key} : {value} \tType: {type(value)}")


def freeze_layer(trainer):
    """``on_train_start`` callback: freeze layers ``model.0.`` … ``model.9.`` if ``latRepCfg.Freeze_Backbone``."""
    if not trainer.args.latRepCfg["Freeze_Backbone"]:
        print("########## Not freezing any layer ##########")
        return
    model = trainer.model
    num_freeze = 10
    print(f"Freezing {num_freeze} layers")
    freeze = [f'model.{x}.' for x in range(num_freeze)]  # layers to freeze
    for k, v in model.named_parameters():
        v.requires_grad = True  # train all layers
        if any(x in k for x in freeze):
            print(f'freezing {k}')
            v.requires_grad = False
    print(f"{num_freeze} layers are freezed.")


def set_phase(config_dic, phase):
    """Set ``Directories.output_dir`` to the folder of ``phase`` (e.g. ``"/phase_1/"``), create it, save the config."""
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + phase
    config_dic["Directories"]["output_dir"] = output_dir
    os.makedirs(output_dir, exist_ok=True)
    with open(output_dir + "config.json", 'w') as f:
        json.dump(config_dic, f, indent=4)


def train(config_dic, phase, freeze=False):
    """Train ``YOLO(MODEL.weights)`` into ``<base_algorithm_dir><Experiment_Name><phase>``; returns the model."""
    model = YOLO(config_dic["MODEL"]["weights"])
    if not config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["enable"]:
        model.add_callback("on_val_start", on_val_start_callback)
        model.add_callback("on_val_end", on_val_end_callback)
    if freeze:
        model.add_callback("on_train_start", freeze_layer)
    model.train(
        data=config_dic["Dataset"]["yaml_file_path"],  # dataset YAML
        epochs=config_dic["SOLVER"]["epochs"],
        imgsz=max(config_dic["Dataset"]["image_size"]),
        device=config_dic["Hardware"]["GPU"],  # e.g. 'cpu', 0, [0,1,2,3]
        augment=False,
        batch=config_dic["SOLVER"]["IMS_PER_BATCH"],
        lr0=config_dic["SOLVER"]["BASE_LR"],  # initial learning rate
        patience=config_dic["SOLVER"]["early_stopping"]["patience"],
        project=config_dic["Directories"]["base_algorithm_dir"],
        name=config_dic["General"]["Experiment_Name"] + phase,
        plots=True,
        exist_ok=True,  # allow overwriting existing results
        latRepCfg=config_dic["Dataset"]["latRepCfg"],  # latent representation configuration
    )
    return model


def main(config_dic):
    print("Configuration Dictionary:")
    print_dict_recursive(config_dic)
    phase = "/phase_1/"
    set_phase(config_dic, phase)

    if config_dic["General"]["Train"]:
        if config_dic["Fine_Tuning"]["enable"]:
            # MFT phase 1: backbone frozen
            config_dic["Dataset"]["latRepCfg"]["Freeze_Backbone"] = True
            train(config_dic, phase, freeze=True)
            # MFT phase 2: everything trained, from phase 1's best checkpoint, at 2ndPhase_LR
            config_dic["Dataset"]["latRepCfg"]["Freeze_Backbone"] = False
            config_dic["SOLVER"]["BASE_LR"] = config_dic["SOLVER"]["2ndPhase_LR"]
            config_dic["Dataset"]["latRepCfg"]["Model_Ckpt"] = os.path.join(config_dic["Directories"]["output_dir"],
                                                                            "weights", "best.pt")
            phase = "/phase_2/"
            set_phase(config_dic, phase)
        model = train(config_dic, phase)
        model.to('cpu')  # free GPU memory before the evaluation
        del model
        torch.cuda.empty_cache()

    if config_dic["MODEL"].get("validate_on_base_model", False):
        model = YOLO(config_dic["MODEL"]["weights"])
    else:
        model = YOLO(os.path.join(config_dic["Directories"]["output_dir"], "weights", "best.pt"))
    if config_dic["Dataset"]["latRepCfg"]["enable"]:
        config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["enable"] = True
    results_out = {}
    print("------------------ Starting Inference ------------------")
    for inference_dataset in ["train", "val", "test"]:
        results = model.val(
            data=config_dic["Dataset"]["yaml_file_path"],
            imgsz=max(config_dic["Dataset"]["image_size"]),
            batch=config_dic["SOLVER"]["IMS_PER_BATCH"],
            save_json=False,
            conf=0.5,
            iou=0.7,
            max_det=300,
            half=False,
            device=config_dic["Hardware"]["GPU"],
            dnn=False,
            plots=True,
            classes=None,
            rect=True,
            split=inference_dataset,  # 'train', 'val' or 'test'
            project=config_dic["Directories"]["output_dir"],
            name="inference_" + inference_dataset,
            verbose=True,
            save_txt=False,
            save_conf=False,
            workers=8,
            augment=False,
            agnostic_nms=False,
            single_cls=False,
            latRepCfg=config_dic["Dataset"]["latRepCfg"],  # latent representation configuration
        )
        results_dict = {
            "map": results.box.map,  # mAP@0.5:0.95
            "map50": results.box.map50,  # mAP@0.5
            "map75": results.box.map75,  # mAP@0.75
            "precision": results.box.p[0],
            "recall": results.box.r[0],
        }
        print("Results Dictionary: ", results_dict)
        results_out[inference_dataset] = results_dict
        inference_output_dir = os.path.join(config_dic["Directories"]["output_dir"], "inference_" + inference_dataset)
        output_file = os.path.join(inference_output_dir, "inference_results.json")
        os.makedirs(inference_output_dir, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results_dict, f, indent=4)
        print("Results saved in: ", output_file)

    return results_out


if __name__ == "__main__":
    config_dic = cdip_paths.expand(add_arguments())
    main(config_dic)
    print("Training Script finished successfully!")
