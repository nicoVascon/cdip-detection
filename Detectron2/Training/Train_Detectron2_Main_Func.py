"""Train and evaluate a Detectron2 Faster R-CNN detector, in the pixel domain or on JPEG AI latents (ProMIC).

Usage:
    python Train_Detectron2_Main_Func.py --config <parameters_*.json> [--Section.Key value ...]

``main(config_dic)`` is also called by the ``Train_Detectron2_Optuna*.py`` scripts. Besides the sections of the
JSON configs in ``../cfgs/``, it accepts two optional top-level keys, used only when ``General.Train`` is false:

- ``inference_ckpt``: path of a checkpoint to evaluate (e.g. a released ProMIC model) instead of
  ``<output_dir>/model_best.pth`` (empty or missing: use ``model_best.pth``). The config must describe the same model (``MODEL.LatentRepBridge.GDTT``,
  ``Dataset.Formatting``, ...) as the one used to train the checkpoint.
- ``eval_saved_predictions``: re-score the predictions already saved by a previous run
  (``<output_dir>/inference_<split>/coco_instances_results.json``) without running the model, e.g. to recompute
  the reported AP values or to score the outputs of ``MultiScale_Inference*.py``. The config is then saved as
  ``config_test.json`` so the original ``config.json`` is kept. Older configs name this key ``use_ints_pred``.

``INPUT.MIN_SIZE_TEST`` is optional: when it is missing or null, test images are not resized.

Command-line overrides (``yaml_config_override``) only apply to keys that exist in the JSON with a non-null value,
and booleans are parsed with ``bool(str)``, so ``--General.Train False`` gives ``True``. To set a boolean to false,
pass an empty string (``--General.Train ""``) or edit the JSON; ``--General.Train True`` (any non-empty text) sets it to true.
"""
from cdip_core import paths as cdip_paths
import json
import os
import torch
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12:
    # # 3. Prevent memory fragmentation on Blackwell 96GB card
    # torch._dynamo.config.disable = True
    # os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import warnings
    # 1. Hide the non-deterministic warning for ROIAlign
    # This keeps your deterministic settings active but stops the console spam
    warnings.filterwarnings("ignore", message=".*roi_align_backward_kernel.*")
    # 2. Hide the Deprecation/FutureWarning for autocast
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*")

from cdip_core.detection.detectron2.CustomTrainer import CustomTrainer
from yaml_config_override import add_arguments
import logging

# import some common libraries
import numpy as np
import random
import cv2

# import some common detectron2 utilities
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg

from detectron2.evaluation import COCOEvaluator
from detectron2.evaluation import inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.config import CfgNode
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.utils.visualizer import Visualizer
from detectron2.structures.instances import Instances
from detectron2.structures.boxes import Boxes
import cdip_detection.Detectron2.Models.DomainTranslator  # registers the DomainTranslator in cdip-detectron2

from pycocotools.cocoeval import COCOeval

# np.float was removed in NumPy 1.24 but is still used by pycocotools / Detectron2 (same patch as in CustomTrainer)
np.float = float

pil_logger = logging.getLogger('PIL')
pil_logger.setLevel(logging.INFO)

def main(config_dic):
    for key, value in config_dic.items():
        if isinstance(value, dict):
            print(key, ":")
            for key2, value2 in value.items():
                print("\t", key2, ":", value2, "\tType:", type(value2))
        else:
            print(key, ":", value, "\tType:", type(value))

    # Re-score saved predictions instead of running the model (see the module docstring; "use_ints_pred" is the old name)
    eval_saved_predictions = config_dic.get("eval_saved_predictions", config_dic.get("use_ints_pred", False))

    ############## In file parameter modifications ##############
    initial_iter = config_dic["SOLVER"]["initial_iter"]
    numSteps = config_dic["SOLVER"]["num_steps"]
    iter_step = config_dic["SOLVER"]["iter_step"]
    config_dic["SOLVER"]["STEPS"] = [i for i in range(initial_iter, initial_iter + numSteps*iter_step, iter_step)]
    numSteps = 1 if numSteps == 0 else numSteps
    initial_lr = config_dic["SOLVER"]["BASE_LR"]
    final_lr = config_dic["SOLVER"]["final_lr"]
    config_dic["SOLVER"]["GAMMA"] = (final_lr/initial_lr)**(1/numSteps)
    ##############################################################

    # Reproducibility (Deterministic) Setup
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(config_dic["Dataset"]["Seed"])
    torch.manual_seed(config_dic["Dataset"]["Seed"])
    torch.cuda.manual_seed(config_dic["Dataset"]["Seed"])
    np.random.seed(config_dic["Dataset"]["Seed"])

    # Register the Lucchi++ dataset    
    train_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_train"
    valid_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_val"
    test_dataset_name = config_dic["Dataset"]["Dataset_Name"] + "_test"
    trainPath = config_dic["Dataset"]["Directory"]["train"]["images_dir"]
    trainJSONPath = config_dic["Dataset"]["Directory"]["train"]["json_file"]
    validPath = config_dic["Dataset"]["Directory"]["val"]["images_dir"]
    validJSONPath = config_dic["Dataset"]["Directory"]["val"]["json_file"]
    testPath = config_dic["Dataset"]["Directory"]["test"]["images_dir"]
    testJSONPath = config_dic["Dataset"]["Directory"]["test"]["json_file"]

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

    if config_dic["Dataset"]["Use_LatRep"]:
        mapper = "DatasetMapper_LatentRep"
    else:
        mapper = None

    device="cuda" + ":" + str(config_dic["Hardware"]["GPU"])

    # Output directory
    phase_name = "phase_1/"
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/" + phase_name

    # Save the configuration dictionary
    if not os.path.exists(output_dir) and not eval_saved_predictions:
        os.makedirs(output_dir)
    if not eval_saved_predictions:
        config_dic_save_path=output_dir+"config.json"
    else:
        config_dic_save_path=output_dir+"config_test.json"
    with open(config_dic_save_path, 'w') as f:
        json.dump(config_dic, f, indent=4)

    # Set the configuration parameters
    config_file_path= config_dic["MODEL"]["Detectron2_config_file_path"]
    cfg=get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_file_path))  
    cfg.mapper=mapper
    cfg.INPUT.CROP.ENABLED = config_dic["INPUT"]["CROP"]["ENABLED"]
    cfg.INPUT.CROP.TYPE= config_dic["INPUT"]["CROP"]["TYPE"]
    cfg.INPUT.CROP.SIZE= config_dic["INPUT"]["CROP"]["SIZE"]
    cfg.INPUT.MIN_SIZE_TRAIN= config_dic["INPUT"]["MIN_SIZE_TRAIN"]

    # None (default): test images are not resized
    cfg.INPUT.MIN_SIZE_TEST= config_dic["INPUT"].get("MIN_SIZE_TEST")
    cfg.TEST.AUG.FLIP = config_dic["TEST"]["AUG"]["FLIP"]
    cfg.TEST.AUG.MIN_SIZES = config_dic["TEST"]["AUG"]["MIN_SIZES"]

    cfg.INPUT.MAX_SIZE_TRAIN= config_dic["INPUT"]["MAX_SIZE_TRAIN"]
    cfg.INPUT.RANDOM_FLIP= config_dic["INPUT"]["RANDOM_FLIP"]
    cfg.OUTPUT_DIR=output_dir
    cfg.DATASETS.TRAIN = (train_dataset_name,)
    cfg.DATASETS.TEST = (valid_dataset_name, train_dataset_name, test_dataset_name,)
    cfg.DATALOADER.NUM_WORKERS = config_dic["DATALOADER"]["NUM_WORKERS"]
    cfg.SOLVER.IMS_PER_BATCH = config_dic["SOLVER"]["IMS_PER_BATCH"]
    cfg.SOLVER.BASE_LR = config_dic["SOLVER"]["BASE_LR"]
    cfg.SOLVER.MAX_ITER = config_dic["SOLVER"]["MAX_ITER"]
    cfg.SOLVER.STEPS = config_dic["SOLVER"]["STEPS"]
    cfg.SOLVER.GAMMA = config_dic["SOLVER"]["GAMMA"]
    cfg.SOLVER.MOMENTUM= config_dic["SOLVER"]["MOMENTUM"]
    cfg.SOLVER.WEIGHT_DECAY= config_dic["SOLVER"]["WEIGHT_DECAY"]
    cfg.SOLVER.AMP.ENABLED = config_dic["SOLVER"]["AMP"]["ENABLED"]
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = config_dic["MODEL"]["ROI_HEADS"]["BATCH_SIZE_PER_IMAGE"]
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
    cfg.TEST.EVAL_PERIOD= config_dic["TEST"]["EVAL_PERIOD"]
    cfg.TEST.MAX_SIZE = config_dic["TEST"]["MAX_SIZE"]
    # Best checkpointer hook
    cfg.SOLVER.BEST_CHECKPOINTER = CfgNode({"ENABLED": config_dic["SOLVER"]["BEST_CHECKPOINTER"]["ENABLED"],})
    cfg.SOLVER.BEST_CHECKPOINTER.METRIC = config_dic["SOLVER"]["BEST_CHECKPOINTER"]["METRIC"]
    cfg.SOLVER.BEST_CHECKPOINTER.MODE = config_dic["SOLVER"]["BEST_CHECKPOINTER"]["MODE"]
    # Fine Tuning
    if config_dic["Fine_Tuning"]["Fine_Tune"]:
        cfg.MODEL.BACKBONE.FREEZE_FROM = config_dic["Fine_Tuning"]["BACKBONE_Freeze_From"]
        cfg.MODEL.BACKBONE.FREEZE_AT = config_dic["Fine_Tuning"]["BACKBONE_Freeze_At"]
        cfg.MODEL.RPN.FREEZE_AT = config_dic["Fine_Tuning"]["RPN_Freeze_At"]
        cfg.MODEL.ROI_BOX_HEAD.FREEZE_AT = config_dic["Fine_Tuning"]["ROI_BOX_HEAD_Freeze_At"]
    else:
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
    # Early Stopping
    if config_dic["SOLVER"].get("early_stopping") is not None and config_dic["SOLVER"]["early_stopping"]["enabled"]:
        cfg.SOLVER.EARLY_STOPPING = CfgNode()
        cfg.SOLVER.EARLY_STOPPING.PATIENCE = config_dic["SOLVER"]["early_stopping"]["patience"]
        cfg.SOLVER.EARLY_STOPPING.VERBOSE = config_dic["SOLVER"]["early_stopping"]["verbose"]
        cfg.SOLVER.EARLY_STOPPING.DELTA = config_dic["SOLVER"]["early_stopping"]["delta"]
        cfg.SOLVER.EARLY_STOPPING.PATH = config_dic["SOLVER"]["early_stopping"]["path"]
        cfg.SOLVER.EARLY_STOPPING.SAVE_BEST = config_dic["SOLVER"]["early_stopping"]["save_best"]
        cfg.SOLVER.EARLY_STOPPING.METRIC = config_dic["SOLVER"]["early_stopping"]["metric"]
    if config_dic["Dataset"]["Use_LatRep"] and config_dic["MODEL"].get("LatentRepBridge") is not None:
        cfg.MODEL.LatentRepBridge = CfgNode()
        latentRepBridge_weights = config_dic["MODEL"]["LatentRepBridge"].get("weights")
        cfg.MODEL.LatentRepBridge.GDTT = CfgNode()
        cfg.MODEL.LatentRepBridge.GDTT.enabled = config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["enabled"]
        cfg.MODEL.LatentRepBridge.GDTT.arch_idx = config_dic["MODEL"]["LatentRepBridge"]["GDTT"]["arch_idx"]
        if config_dic["MODEL"]["LatentRepBridge"].get("MultiScale") is not None:
            cfg.MODEL.LatentRepBridge.MultiScale = CfgNode()
            cfg.MODEL.LatentRepBridge.MultiScale.enabled = config_dic["MODEL"]["LatentRepBridge"]["MultiScale"]["enabled"]
            cfg.MODEL.LatentRepBridge.MultiScale.scale = config_dic["MODEL"]["LatentRepBridge"]["MultiScale"]["scale"]
    else:
        latentRepBridge_weights = None

    # DataLoader Seed (missing in older configs, e.g. the ImgDom ones: None lets the training sampler pick a random seed)
    cfg.DATALOADER.DL_Seed = config_dic["Dataset"].get("DL_Seed")

    # Training
    if config_dic["General"]["Train"]:
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        trainer = CustomTrainer(cfg)
        trainer.resume_or_load(resume=False)
        if latentRepBridge_weights is not None:
            DT_model = trainer.model.backbone.bottom_up.stages[0]
            device = next(DT_model.parameters()).device
            DT_model.load_state_dict(torch.load(latentRepBridge_weights, map_location=device))
        if config_dic["Fine_Tuning"]["Fine_Tune"]:
            trainer.train()
            print("--------------- Starting Whole Model Training ---------------")            
            cfg.MODEL.BACKBONE.FREEZE_FROM = 0
            cfg.MODEL.BACKBONE.FREEZE_AT = 0
            cfg.SOLVER.BASE_LR = config_dic["SOLVER"]["2ndPhase_LR"]
            cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_best.pth") 
            phase_name = "phase_2/"
            output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/" + phase_name
            cfg.OUTPUT_DIR = output_dir
            trainer = CustomTrainer(cfg)
            trainer.resume_or_load(resume=False)
            
        trainer.train()

    # Test the trained model
    results_out = {}
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_best.pth")
    # Evaluate a given checkpoint (e.g. a released model) instead of the one trained in output_dir
    if not config_dic["General"]["Train"] and config_dic.get("inference_ckpt"):
        cfg.MODEL.WEIGHTS = config_dic["inference_ckpt"]
    for inference_dataset_name in [train_dataset_name, valid_dataset_name, test_dataset_name]:
        inference_output_dir = os.path.join(cfg.OUTPUT_DIR, "inference_" + inference_dataset_name)
        evaluator = COCOEvaluator(inference_dataset_name, output_dir= inference_output_dir)
        
        test_loader = build_detection_test_loader(cfg, inference_dataset_name)
        output_file = os.path.join(inference_output_dir, "inference_results.json")
        if not eval_saved_predictions:
            predictor = DefaultPredictor(cfg)
            results = inference_on_dataset(predictor.model, test_loader, evaluator)
            results_dict = results["bbox"]
        else:
            predictor = None
            # Load predictions from the .pth file saved by COCOEvaluator
            pth_file = os.path.join(cfg.OUTPUT_DIR, "inference_" + inference_dataset_name,
                                    "coco_instances_results.json")
            saved_predictions = json.load(open(pth_file))
            evaluator.reset()
            evaluator._predictions = saved_predictions
            coco_gt = evaluator._coco_api
            coco_dt = coco_gt.loadRes(saved_predictions)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

            # Build results_dict directly from coco_eval.stats, matching Detectron2's format
            results_dict = {
                "AP":   coco_eval.stats[0] * 100,
                "AP50": coco_eval.stats[1] * 100,
                "AP75": coco_eval.stats[2] * 100,
                "APs":  coco_eval.stats[3] * 100,
                "APm":  coco_eval.stats[4] * 100,
                "APl":  coco_eval.stats[5] * 100,
            }
            print("Results:", results_dict) 
            
        os.makedirs(inference_output_dir, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results_dict, f, indent=4)
        print("Results saved in: ", output_file)
        results_out[inference_dataset_name.split("_")[-1]] = results_dict
        dataset_custom=DatasetCatalog.get(inference_dataset_name)
        dataset_custom_metadata=MetadataCatalog.get(inference_dataset_name)
        del dataset_custom_metadata.thing_classes
        del dataset_custom_metadata.thing_dataset_id_to_contiguous_id
        dataset_custom_metadata.thing_classes = ["mito", "mito"]
        dataset_custom_metadata.thing_dataset_id_to_contiguous_id = {1: 0, 2: 1}
        dataset_custom_metadata.thing_colors = [(255, 0, 0), (255, 0, 0)]
        scale_imgs = (config_dic["MODEL"].get("LatentRepBridge") is not None and
                    config_dic["MODEL"]["LatentRepBridge"].get("MultiScale") is not None and 
                    config_dic["MODEL"]["LatentRepBridge"]["MultiScale"]["enabled"] and 
                    config_dic["MODEL"]["LatentRepBridge"]["MultiScale"]["scale"] != 1.0)
        n = 5
        for i, dataset_dict in enumerate(random.sample(dataset_custom,n)):
            if cfg.get("Formatting", None) is not None:
                input_prefix = cfg.Formatting.Input_Prefix
                input_suffix = cfg.Formatting.Input_Suffix
                input_format = cfg.Formatting.Input_Format
                input_bpp = cfg.Formatting.Input_bpp
                input_extension = cfg.Formatting.Input_Extension
                input_name = os.path.basename(dataset_dict["file_name"])
                if input_suffix == "standard":
                    orig_suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}'
                    if scale_imgs:
                        orig_suffix = f'_{int(dataset_dict["width"]/2)}x{int(dataset_dict["height"]/2)}_{input_format}'
                    if orig_suffix in input_name:
                        suffix = f'_{input_bpp}.{input_extension}'
                    else:
                        suffix = f'{orig_suffix}_{input_bpp}.{input_extension}'
                elif input_suffix == "bpp":
                    suffix = f'_{input_bpp}.{input_extension}'
                else:
                    suffix = input_suffix
                new_input_name = input_prefix + input_name.split('.')[0] + suffix
                input_dir = os.path.dirname(dataset_dict["file_name"])
                new_file_name = os.path.join(input_dir, new_input_name)
            else:
                new_file_name = dataset_dict["file_name"]
                input_name = os.path.basename(dataset_dict["file_name"])
            if config_dic["Dataset"]["Use_LatRep"]:
                lat_rep = torch.load(new_file_name) # Load latent representation
                inputs = {"image": lat_rep[0], "height": dataset_dict["height"], "width": dataset_dict["width"]}
            else: 
                image=cv2.imread(new_file_name)
                image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
                inputs = {"image": image, "height": dataset_dict["height"], "width": dataset_dict["width"]}
            
            if predictor is not None:
                outputs = predictor.model([inputs])[0]
            else:
                # Filter predictions for this image and reconstruct an Instances object
                image_id = dataset_dict["image_id"]
                image_preds = [p for p in saved_predictions if p["image_id"] == image_id]

                h, w = dataset_dict["height"], dataset_dict["width"]
                instances = Instances((h, w))
                outputs = {"instances": instances}

                if len(image_preds) > 0:
                    # COCOEvaluator stores bbox as [x, y, w, h] — convert to [x1, y1, x2, y2]
                    boxes = [[p["bbox"][0],
                            p["bbox"][1],
                            p["bbox"][0] + p["bbox"][2],
                            p["bbox"][1] + p["bbox"][3]] for p in image_preds]
                    instances.pred_boxes  = Boxes(torch.tensor(boxes, dtype=torch.float32))
                    instances.scores      = torch.tensor([p["score"] for p in image_preds], dtype=torch.float32)
                    instances.pred_classes = torch.tensor([p["category_id"] - 1 for p in image_preds], dtype=torch.int64)
                else:
                    instances.pred_boxes   = Boxes(torch.zeros((0, 4), dtype=torch.float32))
                    instances.scores       = torch.zeros(0, dtype=torch.float32)
                    instances.pred_classes = torch.zeros(0, dtype=torch.int64)
    
            images_set = inference_dataset_name.split("_")[-1]
            orig_imgs_dir = config_dic["Dataset"]["Directory"][images_set]["orig_images_dir"]
            orig_img_path = os.path.join(orig_imgs_dir, input_name)
            original_image = cv2.imread(orig_img_path)
            outputs["instances"].pred_classes += 1 
            v = Visualizer(original_image[:, :, ::-1], metadata=dataset_custom_metadata, scale=0.5)
            out=v.draw_instance_predictions(outputs["instances"].to("cpu"), jittering=False)
            cv2.imwrite(os.path.join(inference_output_dir, "inference_" + str(i) + ".png"), out.get_image()[:, :, ::-1])
            v = Visualizer(original_image[:, :, ::-1], metadata=dataset_custom_metadata, scale=0.5)
            v=v.draw_dataset_dict(dataset_dict)
            cv2.imwrite(os.path.join(inference_output_dir, "groundTruth_" + str(i) + ".png"), v.get_image()[:, :, ::-1])
    
    return results_out
           
if __name__ == "__main__":
    config_dic = cdip_paths.expand(add_arguments())
    main(config_dic)
    print("All done!")
