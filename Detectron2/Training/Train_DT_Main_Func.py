"""GDTT (Guided Domain Translator Training) for Detectron2.

Trains the Domain Translator (DT) alone so that ``DT(latent)`` matches the output of the frozen pixel-domain layers it
replaces (``PD_L`` = stem + ``res2`` of the pixel-domain detector ``MODEL.Detectron2_checkpoint_url``, fed with the
decoded image), with an MSE loss. After each epoch the full detector with the current DT is evaluated (COCO AP) and the
activation MSE is computed on val/test; ``ReduceLROnPlateau`` and early stopping follow the val MSE.

Outputs in ``<base_algorithm_dir>/<Experiment_Name>/``: ``config.json``, ``checkpoints/best_model.pt`` (DT state dict),
``history.pkl``, ``inference_<split>/inference_results.json``; TensorBoard logs in
``<base_algorithm_dir>/Tensorboard/<Experiment_Name>/{train,val,test}``.

With ``General.Train`` false, only the evaluation runs, on ``checkpoints/best_model.pt`` of the experiment folder.

Run: ``python Train_DT_Main_Func.py --config ../cfgs/Lucchi++/parameters_GDTT.json [--Section.Key value ...]``
(booleans: ``--Section.Key ""`` for false), or through ``Train_DT_Optuna.py``.
"""
from cdip_core import paths as cdip_paths
import json
import os
import gc
import torch
from torch import nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from yaml_config_override import add_arguments
import logging

from typing import Dict, List

# import some common libraries
import numpy as np
import random
import pickle
import time

# import some common detectron2 utilities
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg

from detectron2.evaluation import COCOEvaluator
from detectron2.evaluation import inference_on_dataset
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.config import CfgNode
from detectron2.data import MetadataCatalog, DatasetCatalog

from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone.resnet import build_resnet_backbone
from detectron2.structures import ImageList
from detectron2.checkpoint import DetectionCheckpointer

from cdip_detection.Detectron2.Models.DomainTranslator import DomainTranslator
import cdip_core.utils.Generic_Functions as gf

# NumPy >= 1.24 removed np.float, still used by pycocotools / Detectron2
np.float = float

pil_logger = logging.getLogger('PIL')
pil_logger.setLevel(logging.INFO)

class Backbone_Holder(nn.Module):

    class BottomUp_Holder(nn.Module):
        def __init__(self, bottom_up):
            super(Backbone_Holder.BottomUp_Holder, self).__init__()
            self.bottom_up = bottom_up

        def forward(self, x):
            return self.bottom_up(x)

    def __init__(self, backbone):
        super(Backbone_Holder, self).__init__()
        self.backbone = Backbone_Holder.BottomUp_Holder(backbone)

    def forward(self, x):
        return self.backbone(x)

def object_detection_assessment(config_dic, domain_translator, set_stuff, set_name):
    print("----------------- Object Detection Assessment -----------------")
    # Object Detection Assessment
    # Load the pretrained model
    config_dic["cfg"].mapper = "DatasetMapper_LatentRep"
    config_dic["cfg"].TEST.batch_size = 1
    predictor = DefaultPredictor(config_dic["cfg"])
    # Load the Trained Domain Translator
    DT_model = predictor.model.backbone.bottom_up.stages[0]
    if isinstance(domain_translator, str):
        print("Loading Domain Translator from: ", domain_translator)
        DT_model.load_state_dict(torch.load(domain_translator))
    else:
        print("Loading Domain Translator from the model")
        DT_model.load_state_dict(domain_translator.state_dict())
    DT_model.eval()

    inference_output_dir = os.path.join(config_dic["cfg"].OUTPUT_DIR, "inference_" + set_stuff["InferenceDatasets"][set_name])
    evaluator = COCOEvaluator(set_stuff["InferenceDatasets"][set_name], output_dir= inference_output_dir)
    test_loader = build_detection_test_loader(config_dic["cfg"], set_stuff["InferenceDatasets"][set_name])
    results = inference_on_dataset(predictor.model, test_loader, evaluator)
    for metric in results["bbox"]:
        set_stuff["AverageMeters"][set_name][metric].update(results["bbox"][metric])

    return DT_model

def activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, set_name, epoch = 0):
    print("----------------- Activations Optimization Assessment -----------------")
    device = next(domain_translator.parameters()).device
    # Get Preprocessing Parameters
    pixel_mean = config_dic["MODEL"]["Preprocessing"]["pixel_mean"]
    pixel_std = config_dic["MODEL"]["Preprocessing"]["pixel_std"]
    size_divisibility = config_dic["MODEL"]["Preprocessing"]["size_divisibility"]
    padding_constraints = config_dic["MODEL"]["Preprocessing"]["padding_constraints"]

    criterion = nn.MSELoss()

    # Activations optimization assessment
    domain_translator.eval()
    start = time.time()
    str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg))
    config_dic["cfg"].TEST.batch_size = config_dic["SOLVER"]["IMS_PER_BATCH"]
    inference_loader = build_detection_test_loader(config_dic["cfg"], set_stuff["InferenceDatasets"][set_name])
    inference_dl_iter = iter(inference_loader)
    with torch.no_grad():
        for cd_data_dicts in gf.progressbar(inference_dl_iter, "%s. \tEpoch %d: " % (set_name, epoch + 1), str_holder, 40):
            pd_data_dicts = [cd_data_dict["PD_datadict"] for cd_data_dict in cd_data_dicts]

            images = preprocess_image(pd_data_dicts, device, pixel_mean, pixel_std, size_divisibility, padding_constraints).tensor
            lat_reps = preprocess_image(cd_data_dicts, device, pixel_mean, pixel_std, size_divisibility, padding_constraints).tensor


            pd_outputs = pd_model(images)
            cd_outputs = domain_translator(lat_reps)

            # Loss Calculation
            pd_outputs = pd_outputs.view(pd_outputs.shape[0], -1)
            cd_outputs = cd_outputs.view(cd_outputs.shape[0], -1)
            loss = criterion(cd_outputs, pd_outputs)

            set_stuff["AverageMeters"][set_name]["loss"].update(loss.item())

            str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg)

            gc.collect()


    end = time.time()
    print(f"{set_name} Activation Optimization Assessment Time: {end-start}")

def train_model(pd_model, domain_translator, resultsDir, train_dataset_name, valid_dataset_name, test_dataset_name, config_dic):
    checkpoints_dir = resultsDir + '/checkpoints/'
    if not os.path.exists(checkpoints_dir):
        os.makedirs(checkpoints_dir)

    criterion = nn.MSELoss()

    non_frozen_parameters = [p for p in domain_translator.parameters() if p.requires_grad]
    optimizer = optim.SGD(non_frozen_parameters, lr=config_dic["SOLVER"]["BASE_LR"],
                          momentum=config_dic["SOLVER"]["MOMENTUM"])
    scheduler = ReduceLROnPlateau(optimizer, mode=config_dic["ReduceLROnPlateau"]["mode"], factor=config_dic["ReduceLROnPlateau"]["factor"], patience=config_dic["ReduceLROnPlateau"]["patience"],
                                  threshold=config_dic["ReduceLROnPlateau"]["threshold"], threshold_mode=config_dic["ReduceLROnPlateau"]["threshold_mode"],
                                  cooldown=config_dic["ReduceLROnPlateau"]["cooldown"], min_lr=config_dic["ReduceLROnPlateau"]["min_lr"], eps=config_dic["ReduceLROnPlateau"]["eps"],
                                  )

    filepath = checkpoints_dir + 'best_model.pt'
    earlyStopping = gf.EarlyStopping(patience=config_dic["SOLVER"]["early_stopping"]["patience"], verbose=config_dic["SOLVER"]["early_stopping"]["verbose"],
                                        delta=config_dic["SOLVER"]["early_stopping"]["delta"], path=filepath, trace_func=print)

    device = next(domain_translator.parameters()).device

    # Get Preprocessing Parameters
    pixel_mean = config_dic["MODEL"]["Preprocessing"]["pixel_mean"]
    pixel_std = config_dic["MODEL"]["Preprocessing"]["pixel_std"]
    size_divisibility = config_dic["MODEL"]["Preprocessing"]["size_divisibility"]
    padding_constraints = config_dic["MODEL"]["Preprocessing"]["padding_constraints"]

    # Metrics and Set Names
    metrics = ["loss", "AP", "AP50", "AP75", "APs", "APm", "APl"]
    set_names = ["train", "val", "test"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name, "test": test_dataset_name}

    # History
    history = {set_name: {metric: [] for metric in metrics} for set_name in set_names}
    history["train"]["lr"] = []

    num_epochs = config_dic["SOLVER"]["epochs"]
    train_loader = build_detection_train_loader(config_dic["cfg"])
    train_dl_iter = iter(train_loader)
    for epoch in range(num_epochs):

        avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
        avgMeters_dict["train"]["lr"] = gf.AverageMeter() # Learning Rate Average Meter only for training
        set_stuff = {"AverageMeters": avgMeters_dict,
                     "InferenceDatasets": inference_datasets}

        # Training loop
        domain_translator.train()
        start = time.time()
        str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg))
        iter_num = 0
        num_batches = np.ceil(config_dic["Dataset"]["Num_Imgs"]["train"] / config_dic["SOLVER"]["IMS_PER_BATCH"])
        for cd_data_dicts in gf.progressbar(train_dl_iter, "Train\tEpoch %d: " % (epoch + 1), str_holder, 40, count=num_batches):

            pd_data_dicts = [cd_data_dict["PD_datadict"] for cd_data_dict in cd_data_dicts]

            images = preprocess_image(pd_data_dicts, device, pixel_mean, pixel_std, size_divisibility, padding_constraints).tensor
            lat_reps = preprocess_image(cd_data_dicts, device, pixel_mean, pixel_std, size_divisibility, padding_constraints).tensor

            optimizer.zero_grad()

            with torch.no_grad():
                pd_outputs = pd_model(images)
            cd_outputs = domain_translator(lat_reps)

            # Loss Calculation
            pd_outputs = pd_outputs.view(pd_outputs.shape[0], -1)
            cd_outputs = cd_outputs.view(cd_outputs.shape[0], -1)
            loss = criterion(cd_outputs, pd_outputs)

            loss.backward()

            optimizer.step()

            batch_loss = loss.item() # loss per batch
            if torch.isnan(loss):
                import optuna
                raise optuna.TrialPruned()

            set_stuff["AverageMeters"]["train"]["loss"].update(batch_loss)

            str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg)

            gc.collect()

            iter_num += 1
            if iter_num == num_batches:
                break

        end = time.time()
        print("Train Epoch Time: " + str(end-start))

        for inference_dataset in set_stuff["InferenceDatasets"]:
            # Object Detection Assessment
            object_detection_assessment(config_dic, domain_translator, set_stuff, inference_dataset)
            # Activations optimization assessment
            if inference_dataset == "train":
                continue
            activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, inference_dataset, epoch)

        scheduler.step(set_stuff["AverageMeters"]["val"]["loss"].avg)
        set_stuff["AverageMeters"]["train"]["lr"].update(optimizer.param_groups[0]["lr"])
        print("Current Lr: " + str(optimizer.param_groups[0]["lr"]))

        # Save Train and Validation Metrics' History
        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                history[set_name][metric].append(set_stuff["AverageMeters"][set_name][metric].avg)

        # Save Train and Validation Metrics
        if config_dic["General"]["TensorBoard"]:
            for set_name in set_stuff["AverageMeters"]:
                writer = config_dic["TensorBoard"][set_name + "_summary_writer"]
                for metric in set_stuff["AverageMeters"][set_name]:
                    writer.add_scalar(metric, set_stuff["AverageMeters"][set_name][metric].avg, epoch)
                writer.flush()

        # Report Validation Loss if Trial is in kwargs
        if config_dic["General"].get("Trial") is not None:
            config_dic["General"]["Trial"].report(set_stuff["AverageMeters"]["val"]["loss"].avg, epoch)

        print(f"Epoch {epoch+1}/{num_epochs}:")
        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                print(f"\t{set_name} {metric}: {set_stuff['AverageMeters'][set_name][metric].avg}", end="")
            print("")

        # Earliy Stopping and Saving best model based on validation loss
        earlyStopping(set_stuff["AverageMeters"]["val"]["loss"].avg, domain_translator)

        if earlyStopping.early_stop:
            print("\nEarly stopping!!!")
            break

    with open(resultsDir + '/history.pkl', 'wb') as f:
        pickle.dump(history, f)

    return history, earlyStopping.val_loss_min

def preprocess_image(batched_inputs: List[Dict[str, torch.Tensor]], device,
                     pixel_mean, pixel_std, size_divisibility, padding_constraints):
    """
    Normalize, pad and batch the input images.
    """
    images = [x["image"].to(device) for x in batched_inputs]
    if images[0].shape[-3] == 3:
        images = [(x - pixel_mean) / pixel_std for x in images]

    images = ImageList.from_tensors(
        images,
        size_divisibility if images[0].shape[-3] == 3 else 8,
        padding_constraints=padding_constraints,
    )

    if images[0].shape[-3] != 3:
        image_sizes = [(bi["height"], bi["width"]) for bi in batched_inputs]

        # handle weirdness of scripting and tracing ...
        if not torch.jit.is_scripting() and torch.jit.is_tracing():
            from detectron2.layers.wrappers import shapes_to_tensor
            image_sizes_tensor = [shapes_to_tensor(x) for x in image_sizes]
            image_sizes = image_sizes_tensor
        images.image_sizes = image_sizes
    return images

def main(config_dic):
    for key, value in config_dic.items():
        if isinstance(value, dict):
            print(key, ":")
            for key2, value2 in value.items():
                print("\t", key2, ":", value2, "\tType:", type(value2))
        else:
            print(key, ":", value, "\tType:", type(value))

    # Reproducibility (Deterministic) Setup
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    random.seed(config_dic["Dataset"]["Seed"])
    torch.manual_seed(config_dic["Dataset"]["Seed"])
    torch.cuda.manual_seed(config_dic["Dataset"]["Seed"])
    np.random.seed(config_dic["Dataset"]["Seed"])

    # Register the datasets
    train_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_train"
    valid_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_val"
    test_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_test"
    trainPath = config_dic["Dataset"]["Directory"]["train"]["images_dir"]
    trainJSONPath = config_dic["Dataset"]["Directory"]["train"]["json_file"]
    validPath = config_dic["Dataset"]["Directory"]["val"]["images_dir"]
    validJSONPath = config_dic["Dataset"]["Directory"]["val"]["json_file"]
    testPath = config_dic["Dataset"]["Directory"]["test"]["images_dir"]
    testJSONPath = config_dic["Dataset"]["Directory"]["test"]["json_file"]

    config_dic["Dataset"]["Num_Imgs"] = {"train": len(json.load(open(trainJSONPath))["images"]),
                                        "val": len(json.load(open(validJSONPath))["images"]),
                                        "test": len(json.load(open(testJSONPath))["images"])}
    if os.path.exists(trainJSONPath):
        print("Registering datasets")
        if train_dataset_name in DatasetCatalog.keys():
            print("Removing dataset ", train_dataset_name)
            DatasetCatalog.remove(train_dataset_name)
            MetadataCatalog.remove(train_dataset_name)
        register_coco_instances(name=train_dataset_name, metadata={},json_file=trainJSONPath, image_root= trainPath)
    if os.path.exists(validJSONPath):
        if valid_dataset_name in DatasetCatalog.keys():
            DatasetCatalog.remove(valid_dataset_name)
            MetadataCatalog.remove(valid_dataset_name)
        register_coco_instances(name=valid_dataset_name, metadata={},json_file=validJSONPath, image_root= validPath)
    if os.path.exists(testJSONPath):
        if test_dataset_name in DatasetCatalog.keys():
            DatasetCatalog.remove(test_dataset_name)
            MetadataCatalog.remove(test_dataset_name)
        register_coco_instances(name=test_dataset_name, metadata={},json_file=testJSONPath, image_root= testPath)

    device="cuda" + ":" + str(config_dic["Hardware"]["GPU"])

    # Output directory
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/"

    # Save the configuration dictionary
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    config_dic_save_path=output_dir+"config.json"
    with open(config_dic_save_path, 'w') as f:
        json.dump(config_dic, f, indent=4)

    # Set the configuration parameters
    # The latent mapper (DatasetMapper_LatentRep) applies no resize, crop or flip, so the INPUT.* size / crop / flip
    # settings are not used here.
    config_file_path= config_dic["MODEL"]["Detectron2_config_file_path"]
    cfg=get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_file_path))
    cfg.OUTPUT_DIR=output_dir
    cfg.DATASETS.TRAIN = (train_dataset_name,)
    cfg.DATASETS.TEST = (valid_dataset_name, train_dataset_name, test_dataset_name,)
    cfg.DATALOADER.NUM_WORKERS = config_dic["DATALOADER"]["NUM_WORKERS"]
    cfg.SOLVER.IMS_PER_BATCH = config_dic["SOLVER"]["IMS_PER_BATCH"] # train loader batch size
    if config_dic["MODEL"]["Detectron2_checkpoint_url"].endswith(".yaml"):
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_dic["MODEL"]["Detectron2_checkpoint_url"])
    else:
        cfg.MODEL.WEIGHTS = config_dic["MODEL"]["Detectron2_checkpoint_url"]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = config_dic["MODEL"]["ANCHOR_GENERATOR"]["SIZES"]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = config_dic["MODEL"]["ANCHOR_GENERATOR"]["ASPECT_RATIOS"]
    cfg.MODEL.RPN.IN_FEATURES = config_dic["MODEL"]["RPN"]["IN_FEATURES"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = config_dic["MODEL"]["ROI_HEADS"]["NUM_CLASSES"]
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST= config_dic["MODEL"]["ROI_HEADS"]["SCORE_THRESH_TEST"]
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = config_dic["MODEL"]["ROI_HEADS"]["NMS_THRESH_TEST"]
    cfg.MODEL.DEVICE=device
    # No freezing (overrides the model-zoo default FREEZE_AT = 2, which would also freeze the DT's BatchNorm layers)
    cfg.MODEL.BACKBONE.FREEZE_FROM = 0
    cfg.MODEL.BACKBONE.FREEZE_AT = 0
    # Formatting
    if config_dic["Dataset"].get("Formatting") is not None:
        cfg.Formatting = CfgNode()
        cfg.Formatting.Input_Prefix = config_dic["Dataset"]["Formatting"]["Input_Prefix"]
        cfg.Formatting.Input_Suffix = config_dic["Dataset"]["Formatting"]["Input_Suffix"]
        cfg.Formatting.Input_Format = config_dic["Dataset"]["Formatting"]["Input_Format"]
        cfg.Formatting.Input_bpp = config_dic["Dataset"]["Formatting"]["Input_bpp"]
        cfg.Formatting.Input_Extension = config_dic["Dataset"]["Formatting"]["Input_Extension"]
    # Domain Translator architecture
    if config_dic["Dataset"]["Use_LatRep"] and config_dic["MODEL"].get("LatentRepBridge") is not None:
        cfg.MODEL.LatentRepBridge = CfgNode()
        cfg.MODEL.LatentRepBridge.GDTT = CfgNode()
        cfg.MODEL.LatentRepBridge.GDTT.arch_idx = config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["arch_idx"]
    # Load Pixel Domain Data (the latent mapper also returns the decoded image as "PD_datadict")
    cfg.INPUT.load_PD_data = CfgNode()
    cfg.INPUT.load_PD_data.enabled = True
    cfg.INPUT.load_PD_data.replace = False # True would feed the decoded image instead of the latent
    cfg.INPUT.load_PD_data.Formatting = CfgNode()
    cfg.INPUT.load_PD_data.Formatting.Input_Prefix = config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_Prefix"]
    cfg.INPUT.load_PD_data.Formatting.Input_Suffix = config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_Suffix"]
    cfg.INPUT.load_PD_data.Formatting.Input_Format = config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_Format"]
    cfg.INPUT.load_PD_data.Formatting.Input_bpp = config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_bpp"]
    cfg.INPUT.load_PD_data.Formatting.Input_Extension = config_dic["INPUT"]["load_PD_data"]["Formatting"]["Input_Extension"]

    # DataLoader Seed (missing or None: random sampler seed)
    cfg.DATALOADER.DL_Seed = config_dic["Dataset"].get("DL_Seed")

    if config_dic["General"]["TensorBoard"]:
        # TensorBoard: Set up summary writers
        tensorBoardDir = config_dic["Directories"]["base_algorithm_dir"] + "/Tensorboard/" + config_dic["General"]["Experiment_Name"]
        config_dic["TensorBoard"] = {set_name + "_summary_writer": SummaryWriter(os.path.join(tensorBoardDir, set_name))
                                     for set_name in ["train", "val", "test"]}

    # Hardware Definition
    device_indx = config_dic["Hardware"]["GPU"]
    avail_devices_count = torch.cuda.device_count()
    actual_device_indx = device_indx if device_indx < avail_devices_count else avail_devices_count - 1
    torch_device = "cuda:" + str(actual_device_indx)
    device = torch.device(torch_device if torch.cuda.is_available() else "cpu")

    # Initialize the Pixel Domain Model
    cfg.mapper = None
    input_shape = ShapeSpec(channels=3)
    bottom_up = build_resnet_backbone(cfg, input_shape)
    backbone_holder = Backbone_Holder(bottom_up)
    DetectionCheckpointer(backbone_holder).load(cfg.MODEL.WEIGHTS) # Load the pretrained model weights
    bottom_up.eval() # Set the pretrained model to evaluation mode

    # Preprocessing Parameters
    pixel_mean = cfg.MODEL.PIXEL_MEAN
    pixel_std = cfg.MODEL.PIXEL_STD
    pixel_mean = torch.tensor(pixel_mean).view(-1, 1, 1).to(device)
    pixel_std = torch.tensor(pixel_std).view(-1, 1, 1).to(device)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    input_shapes = bottom_up.output_shape()
    strides = [input_shapes[f].stride for f in in_features]
    size_divisibility = strides[-1]
    padding_constraints = {"square_size": 0}
    # Save Preprocessing Parameters in config_dic
    config_dic["MODEL"]["Preprocessing"] = {"pixel_mean": pixel_mean, "pixel_std": pixel_std,
                                            "size_divisibility": size_divisibility, "padding_constraints": padding_constraints}

    # Create Pixel Domaini Processing Layers (PD_L)
    PD_L = nn.Sequential(
        bottom_up.stem,
        bottom_up.stages[0],
    ).to(device)
    PD_L.eval()
    del bottom_up

    config_dic["cfg"] = cfg
    cfg.preprocessing = CfgNode()
    cfg.preprocessing.pixel_mean = cfg.MODEL.PIXEL_MEAN
    cfg.preprocessing.pixel_std = cfg.MODEL.PIXEL_STD
    cfg.preprocessing.size_divisibility = size_divisibility
    # Training
    if config_dic["General"]["Train"]:
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        cfg.mapper = "DatasetMapper_LatentRep"
        DT_model = DomainTranslator(cfg_dict = cfg).to(device)
        train_model(PD_L, DT_model, output_dir, train_dataset_name, valid_dataset_name, test_dataset_name, config_dic)

    if config_dic["General"]["TensorBoard"]:
        for writer in config_dic["TensorBoard"].values():
            writer.close()

    # Metrics and Set Names
    metrics = ["loss", "AP", "AP50", "AP75", "APs", "APm", "APl"]
    set_names = ["train", "val", "test"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name, "test": test_dataset_name}
    # Set Stuff
    avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
    set_stuff = {"AverageMeters": avgMeters_dict,
                    "InferenceDatasets": inference_datasets}
    dt_checkpoint_path = output_dir + "checkpoints/best_model.pt"

    results_out = {}
    print("------------------ Starting Inference ------------------")
    for inference_dataset in set_stuff["InferenceDatasets"]:
        # Object Detection Assessment
        domain_translator = object_detection_assessment(config_dic, dt_checkpoint_path, set_stuff, inference_dataset)
        # Activations optimization assessment
        activations_optimization_assessment(config_dic, domain_translator, PD_L, set_stuff, inference_dataset)

        results_dict = {metric: set_stuff["AverageMeters"][inference_dataset][metric].avg for metric in set_stuff["AverageMeters"][inference_dataset]}
        results_out[inference_dataset] = results_dict
        inference_output_dir = os.path.join(cfg.OUTPUT_DIR, "inference_" + inference_dataset)
        output_file = os.path.join(inference_output_dir, "inference_results.json")
        os.makedirs(inference_output_dir, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results_dict, f, indent=4)
        print("Results saved in: ", output_file)

    return results_out

if __name__ == "__main__":
    config_dic = cdip_paths.expand(add_arguments())
    main(config_dic)
