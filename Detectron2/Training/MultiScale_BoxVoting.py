"""MS(2+3up) multi-scale compressed-domain baseline: two detectors and box-voting fusion.

Box-voting fusion of Alkhateeb et al., "JPEG AI Compressed Domain Face Detection: A Multi-Scale Bridging Perspective"
(IEEE Trans. Multimedia, 2026), adapted from RetinaFace to Detectron2:

- the 2up model (DT ``arch_idx`` 2) predicts in image coordinates;
- the 3up model (DT ``arch_idx`` 5, up-sampling x8, trained with ``MultiScale.scale = 2``) predicts in x2 coordinates,
  so its boxes are multiplied by 0.5;
- both box sets are fused by joint class-aware NMS followed by a score-weighted average of the overlapping candidates;
- the fused boxes are evaluated with ``COCOEvaluator`` on train/val/test.

Use ``main(struct_config)`` with a ``parameters_LatRep_Train_MultiScale.json``-style config whose ``Box_Voting`` section
gives the two checkpoints and the voting thresholds, and ``output_dir`` the output folder; ``MultiScale_Inference.py``
runs it for all rates and runs.
"""

import json
import os
import logging
import random

import cv2
import numpy as np
import torch
import torchvision
from tqdm import tqdm
from typing import Tuple

from detectron2.utils.logger import setup_logger
setup_logger()
from detectron2 import model_zoo
from detectron2.config import get_cfg, CfgNode
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator
from detectron2.structures import Instances, Boxes
from detectron2.utils.visualizer import Visualizer
import cdip_detection.Detectron2.Models.DomainTranslator  # registers the DomainTranslator in cdip-detectron2

np.float = float  # keep legacy compat

pil_logger = logging.getLogger("PIL")
pil_logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===========================================================================
#                          BOX-VOTING IMPLEMENTATION
# ===========================================================================

def _iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU between two sets of boxes.

    Parameters
    ----------
    boxes_a : (N, 4) float tensor  [x1, y1, x2, y2]
    boxes_b : (M, 4) float tensor  [x1, y1, x2, y2]

    Returns
    -------
    iou : (N, M) float tensor
    """
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])  # (N,)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])  # (M,)

    inter_x1 = torch.max(boxes_a[:, None, 0], boxes_b[None, :, 0])  # (N, M)
    inter_y1 = torch.max(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = torch.min(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = torch.min(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h  # (N, M)

    union_area = area_a[:, None] + area_b[None, :] - inter_area
    return inter_area / union_area.clamp(min=1e-6)


def box_voting_fusion(
    boxes_2up:  torch.Tensor,   # (N, 4)  already in image coords
    scores_2up: torch.Tensor,   # (N,)
    classes_2up: torch.Tensor,  # (N,)
    boxes_3up:  torch.Tensor,   # (M, 4)  already scaled to image coords
    scores_3up: torch.Tensor,   # (M,)
    classes_3up: torch.Tensor,  # (M,)
    nms_iou_thresh:   float = 0.3,
    merge_iou_thresh: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fuse detections from two models with the RetinaFace box-voting strategy.

    Steps (mirrors Section III-A / IV-C of the paper):
      1. Concatenate all candidates from both models.
      2. Apply class-aware NMS to obtain a set of 'representative' boxes.
      3. For each representative, collect all candidates (from the full pool)
         whose IoU with it exceeds `merge_iou_thresh`.
      4. Compute the final box as the confidence-weighted average of those
         candidates' coordinates.

    Parameters
    ----------
    boxes_2up / boxes_3up   : float tensor (N|M, 4), [x1, y1, x2, y2]
    scores_2up / scores_3up : float tensor (N|M,)
    classes_2up / classes_3up : long tensor (N|M,)
    nms_iou_thresh   : IoU threshold for joint NMS (step 2).
    merge_iou_thresh : IoU threshold for candidate gathering (step 3-4).

    Returns
    -------
    fused_boxes   : (K, 4)
    fused_scores  : (K,)
    fused_classes : (K,)
    """
    device = boxes_2up.device

    # ── 1. Pool all candidates ───────────────────────────────────────────────
    all_boxes   = torch.cat([boxes_2up,   boxes_3up],   dim=0)   # (N+M, 4)
    all_scores  = torch.cat([scores_2up,  scores_3up],  dim=0)   # (N+M,)
    all_classes = torch.cat([classes_2up, classes_3up], dim=0)   # (N+M,)

    if all_boxes.numel() == 0:
        empty = torch.zeros(0, 4, device=device)
        return empty, torch.zeros(0, device=device), torch.zeros(0, dtype=torch.long, device=device)

    # ── 2. Class-aware NMS to get representatives ────────────────────────────
    # torchvision.ops.batched_nms handles class-awareness via class offset.
    keep = torchvision.ops.batched_nms(all_boxes, all_scores, all_classes, nms_iou_thresh)
    repr_boxes   = all_boxes[keep]    # (K, 4)
    repr_scores  = all_scores[keep]   # (K,)
    repr_classes = all_classes[keep]  # (K,)

    # ── 3-4. Weighted average of overlapping candidates ──────────────────────
    iou = _iou_matrix(repr_boxes, all_boxes)  # (K, N+M)

    fused_boxes  = torch.zeros_like(repr_boxes)
    fused_scores = repr_scores.clone()         # representative score is kept
    for k in range(len(keep)):
        # candidates whose IoU with representative k exceeds the merge threshold
        # AND belong to the same class
        same_class_mask = all_classes == repr_classes[k]           # (N+M,)
        overlap_mask    = iou[k] >= merge_iou_thresh               # (N+M,)
        participant_idx = (same_class_mask & overlap_mask).nonzero(as_tuple=False).squeeze(1)

        if participant_idx.numel() == 0:
            # Fallback: use the representative itself
            fused_boxes[k] = repr_boxes[k]
        else:
            participant_boxes  = all_boxes[participant_idx]    # (P, 4)
            participant_scores = all_scores[participant_idx]   # (P,)
            weights = participant_scores / participant_scores.sum()
            fused_boxes[k] = (weights[:, None] * participant_boxes).sum(dim=0)

    return fused_boxes, fused_scores, repr_classes


# ===========================================================================
#                       CFG BUILDER  (shared between 2up & 3up)
# ===========================================================================

def _build_cfg(weights_path: str, cfg_dict: dict, device: str) -> CfgNode:
    """Build a Detectron2 CfgNode ready for inference."""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(cfg_dict["detectron2_config_file"]))

    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = cfg_dict["batch_size_per_image"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES        = cfg_dict["num_classes"]
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST  = cfg_dict["score_thresh_test"]
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST    = cfg_dict["nms_thresh_test"]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES       = cfg_dict["anchor_sizes"]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = cfg_dict["anchor_aspect_ratios"]
    cfg.MODEL.RPN.IN_FEATURES              = cfg_dict["rpn_in_features"]
    cfg.MODEL.WEIGHTS                      = weights_path
    cfg.MODEL.DEVICE                       = device
    
    cfg.MODEL.LatentRepBridge = CfgNode()
    latentRepBridge_weights = cfg_dict["LatentRepBridge"].get("weights")
    cfg.MODEL.LatentRepBridge.GDTT = CfgNode()
    cfg.MODEL.LatentRepBridge.GDTT.enabled = cfg_dict["LatentRepBridge"]["GDTT"]["enabled"]
    cfg.MODEL.LatentRepBridge.GDTT.arch_idx = cfg_dict["LatentRepBridge"]["GDTT"]["arch_idx"]
    # Hardcode parameters
    cfg.mapper="DatasetMapper_LatentRep"
    cfg.MODEL.BACKBONE.FREEZE_FROM = 0
    cfg.MODEL.BACKBONE.FREEZE_AT = 0

    # Formatting node (used for latent file resolution)
    if cfg_dict.get("input_prefix") is not None:
        cfg.Formatting = CfgNode()
        cfg.Formatting.Input_Prefix    = cfg_dict["input_prefix"]
        cfg.Formatting.Input_Suffix    = cfg_dict["input_suffix"]
        cfg.Formatting.Input_Format    = cfg_dict["input_format"]
        cfg.Formatting.Input_bpp       = cfg_dict["input_bpp"]
        cfg.Formatting.Input_Extension = cfg_dict["input_extension"]

    return cfg


# ===========================================================================
#                         LATENT / IMAGE LOADER HELPER
# ===========================================================================

def _resolve_input_path(dataset_dict: dict, cfg: CfgNode) -> str:
    """
    Resolve the actual file path for a given dataset entry, replicating
    the filename logic in Train_Detectron2_Main_Func.py. Both models read the
    same latent (the 3up DT up-samples it x8 itself).
    """
    if cfg.get("Formatting", None) is None:
        return dataset_dict["file_name"]

    fmt = cfg.Formatting
    input_name = os.path.basename(dataset_dict["file_name"])
    w, h = dataset_dict["width"], dataset_dict["height"]

    if fmt.Input_Suffix == "standard":
        orig_suffix = f"_{w}x{h}_{fmt.Input_Format}"
        if orig_suffix in input_name:
            suffix = f"_{fmt.Input_bpp}.{fmt.Input_Extension}"
        else:
            suffix = f"{orig_suffix}_{fmt.Input_bpp}.{fmt.Input_Extension}"
    elif fmt.Input_Suffix == "bpp":
        suffix = f"_{fmt.Input_bpp}.{fmt.Input_Extension}"
    else:
        suffix = fmt.Input_Suffix

    new_name = fmt.Input_Prefix + input_name.split(".")[0] + suffix
    return os.path.join(os.path.dirname(dataset_dict["file_name"]), new_name)


def _load_input(file_path: str, use_lat_rep: bool, dataset_dict: dict, device: str):
    """Return the model-ready input dict for a single sample."""
    h, w = dataset_dict["height"], dataset_dict["width"]
    if use_lat_rep:
        lat = torch.load(file_path, map_location=device)
        tensor = lat[0] if isinstance(lat, (list, tuple)) else lat
        return {"image": tensor[0], "height": h, "width": w}
    else:
        img = cv2.imread(file_path)
        tensor = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return {"image": tensor, "height": h, "width": w}


# ===========================================================================
#                    SINGLE-IMAGE INFERENCE (no grad)
# ===========================================================================

@torch.no_grad()
def _predict_single(model, input_dict: dict):
    """Run the model on one input dict and return raw Instances."""
    outputs = model([input_dict])[0]
    return outputs["instances"].to("cpu")


# ===========================================================================
#                         MS(2+3up) DATASET EVALUATOR
# ===========================================================================

class MultiScalePredictor:
    """
    Wraps two Detectron2 models (2up and 3up) and fuses their predictions
    via box voting before handing results to a COCOEvaluator.
    """

    def __init__(self, cfg_2up: CfgNode, cfg_3up: CfgNode, config: dict):
        self.cfg_2up = cfg_2up
        self.cfg_3up = cfg_3up
        self.config  = config
        self.device  = cfg_2up.MODEL.DEVICE

        logger.info("Loading 2up model from: %s", cfg_2up.MODEL.WEIGHTS)
        self.predictor_2up = DefaultPredictor(cfg_2up)

        logger.info("Loading 3up model from: %s", cfg_3up.MODEL.WEIGHTS)
        self.predictor_3up = DefaultPredictor(cfg_3up)

    @torch.no_grad()
    def predict_fused(
        self,
        dataset_dict: dict,
    ) -> dict:
        """
        Run both models on `dataset_dict`, fuse via box voting, and return
        a prediction dict compatible with COCOEvaluator.

        The 3up model sees a latent that is 2× larger spatially, so its
        bounding box predictions are in a coordinate space that is 2× bigger
        → divide by 2 to align with the ground-truth image space.
        """
        # ── Load inputs ──────────────────────────────────────────────────────
        path_2up = _resolve_input_path(dataset_dict, self.cfg_2up)
        path_3up = _resolve_input_path(dataset_dict, self.cfg_3up)

        inp_2up = _load_input(path_2up, self.config["use_lat_rep"], dataset_dict, self.device)
        inp_3up = _load_input(path_3up, self.config["use_lat_rep"], dataset_dict, self.device)
        inp_3up["height"], inp_3up["width"] = inp_3up["height"] * 2, inp_3up["width"] * 2

        # ── Inference ────────────────────────────────────────────────────────
        inst_2up = _predict_single(self.predictor_2up.model, inp_2up)
        inst_3up = _predict_single(self.predictor_3up.model, inp_3up)

        # ── Scale 3up boxes down by 0.5 to match image coordinate space ──────
        boxes_2up = inst_2up.pred_boxes.tensor          # (N, 4)
        boxes_3up = inst_3up.pred_boxes.tensor * 0.5   # (M, 4)  ← key correction

        scores_2up  = inst_2up.scores
        scores_3up  = inst_3up.scores
        classes_2up = inst_2up.pred_classes
        classes_3up = inst_3up.pred_classes

        # ── Box voting fusion ─────────────────────────────────────────────────
        fused_boxes, fused_scores, fused_classes = box_voting_fusion(
            boxes_2up,  scores_2up,  classes_2up,
            boxes_3up,  scores_3up,  classes_3up,
            nms_iou_thresh   = self.config["voting_nms_iou"],
            merge_iou_thresh = self.config["voting_merge_iou"],
        )

        # ── Pack into Instances (expected by COCOEvaluator) ───────────────────
        h, w = dataset_dict["height"], dataset_dict["width"]
        fused_inst = Instances((h, w))
        fused_inst.pred_boxes   = Boxes(fused_boxes)
        fused_inst.scores       = fused_scores
        fused_inst.pred_classes = fused_classes

        return {"instances": fused_inst}


# ===========================================================================
#                     CUSTOM INFERENCE LOOP (box-voting aware)
# ===========================================================================

def ms_inference_on_dataset(
    ms_predictor: MultiScalePredictor,
    dataset_name: str,
    evaluator: COCOEvaluator,
    config: dict,
) -> dict:
    """
    Replacement for Detectron2's `inference_on_dataset` that calls
    `ms_predictor.predict_fused()` per sample instead of a single model.
    """
    dataset = DatasetCatalog.get(dataset_name)
    evaluator.reset()

    logger.info("Running MS(2+3up) inference on '%s' (%d images) …", dataset_name, len(dataset))

    for dataset_dict in tqdm(dataset, desc=f"Inference [{dataset_name}]"):
        try:
            output = ms_predictor.predict_fused(dataset_dict)
        except FileNotFoundError as exc:
            logger.warning("Skipping sample — file not found: %s", exc)
            continue

        # COCOEvaluator expects list of outputs paired with list of inputs
        evaluator.process([dataset_dict], [output])

    results = evaluator.evaluate()
    return results if results is not None else {}


# ===========================================================================
#                               VISUALISATION
# ===========================================================================

def _visualise(
    ms_predictor: MultiScalePredictor,
    dataset_name: str,
    output_dir: str,
    config: dict,
    n: int = 5,
):
    """Save n random prediction / ground-truth pairs to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    dataset   = DatasetCatalog.get(dataset_name)
    metadata  = MetadataCatalog.get(dataset_name)

    # Patch metadata for two-class display (GT + pred)
    for attr in ("thing_classes", "thing_dataset_id_to_contiguous_id", "thing_colors"):
        if hasattr(metadata, attr):
            delattr(metadata, attr)
    metadata.thing_classes                  = config["thing_classes"]
    metadata.thing_dataset_id_to_contiguous = config["thing_dataset_id_to_contiguous"]
    metadata.thing_colors                   = config["thing_colors"]

    split = dataset_name.split("_")[-1]
    orig_imgs_dir = config.get(f"{split}_orig_images_dir", "")

    random.seed(config["seed"])
    samples = random.sample(dataset, min(n, len(dataset)))

    for i, dataset_dict in enumerate(samples):
        try:
            output = ms_predictor.predict_fused(dataset_dict)
        except FileNotFoundError as exc:
            logger.warning("Visualisation skipped — %s", exc)
            continue

        input_name   = os.path.basename(dataset_dict["file_name"])
        orig_img_path = os.path.join(orig_imgs_dir, input_name)
        orig_img = cv2.imread(orig_img_path)
        if orig_img is None:
            logger.warning("Original image not found: %s — skipping vis.", orig_img_path)
            continue

        # Prediction
        pred_inst = output["instances"]
        pred_inst.pred_classes += 1  # shift to display index (mirrors original script)
        v = Visualizer(orig_img[:, :, ::-1], metadata=metadata, scale=0.5)
        out = v.draw_instance_predictions(pred_inst.to("cpu"), jittering=False)
        import matplotlib.pyplot as plt
        plt.imshow(out.get_image())
        plt.savefig(os.path.join(output_dir, f"pred_{i}.png"))
        plt.close()

        # Ground truth
        gt_vis = v.draw_dataset_dict(dataset_dict)
        plt.imshow(gt_vis.get_image())
        plt.savefig(os.path.join(output_dir, f"gt_{i}.png"))
        plt.close()


# ===========================================================================
#                                    MAIN
# ===========================================================================

def main(struct_config: dict):
    # ── Extract flat config dict from the structured JSON config ──────────────────
    config = extract_flat_config(struct_config)
    # ── Reproducibility ───────────────────────────────────────────────────────
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    device = f"cuda:{config['gpu_id']}" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # ── Dataset registration ──────────────────────────────────────────────────
    splits = {
        "train": (config["train_images_dir"], config["train_json"]),
        "val":   (config["val_images_dir"],   config["val_json"]),
        "test":  (config["test_images_dir"],  config["test_json"]),
    }
    registered = {}
    for split, (img_dir, json_path) in splits.items():
        dset_name = f"{config['dataset_name']}_{split}"
        registered[split] = dset_name
        if not os.path.exists(json_path):
            logger.warning("JSON not found, skipping split '%s': %s", split, json_path)
            continue
        if dset_name in DatasetCatalog.keys():
            DatasetCatalog.remove(dset_name)
            MetadataCatalog.remove(dset_name)
        register_coco_instances(name=dset_name, metadata={}, json_file=json_path, image_root=img_dir)
        logger.info("Registered dataset '%s'", dset_name)

    # ── Build configs (both models share arch, differ only in weights) ────────
    cfg_2up = _build_cfg(config["model_2up_weights"], config, device)
    cfg_3up = _build_cfg(config["model_3up_weights"], config, device)
    
    # ── Set Bridge Architecture for each Scale ────────────────────────────────
    # cfg_2up.MODEL.LatentRepBridge.GDTT.arch_idx = 0  (previous numbering)
    cfg_2up.MODEL.LatentRepBridge.GDTT.arch_idx = 2
    cfg_3up.MODEL.LatentRepBridge.GDTT.arch_idx = 5

    
    # ── Anchor sizes must be explicitly set to match training config ──────────
    cfg_2up.MODEL.ANCHOR_GENERATOR.SIZES = [[32, 64, 128, 256, 512]]
    cfg_3up.MODEL.ANCHOR_GENERATOR.SIZES = [[32, 64, 128, 256, 512, 1024]]
    cfg_3up.INPUT.MIN_SIZE_TRAIN= ()

    # ── Build multi-scale predictor ───────────────────────────────────────────
    ms_predictor = MultiScalePredictor(cfg_2up, cfg_3up, config)

    # ── Run inference and evaluate ────────────────────────────────────────────
    os.makedirs(config["output_dir"], exist_ok=True)
    all_results = {}

    for split, dset_name in registered.items():
        if dset_name not in DatasetCatalog.keys():
            logger.info("Skipping split '%s' (not registered).", split)
            continue

        inf_out_dir = os.path.join(config["output_dir"], f"inference_{dset_name}")
        os.makedirs(inf_out_dir, exist_ok=True)

        evaluator = COCOEvaluator(dset_name, output_dir=inf_out_dir)
        results   = ms_inference_on_dataset(ms_predictor, dset_name, evaluator, config)

        logger.info("=== Results for split '%s' ===", split)
        logger.info(json.dumps(results, indent=2))

        bbox_results = results.get("bbox", {})
        with open(os.path.join(inf_out_dir, "ms_inference_results.json"), "w") as f:
            json.dump(bbox_results, f, indent=4)

        all_results[split] = bbox_results

        # Visualise a few samples
        vis_dir = os.path.join(inf_out_dir, "visualisations")
        _visualise(ms_predictor, dset_name, vis_dir, config, n=config["num_vis_samples"])

    # ── Summary ───────────────────────────────────────────────────────────────
    summary_path = os.path.join(config["output_dir"], "ms2up3up_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=4)
    logger.info("All results saved to %s", summary_path)

    return all_results

def extract_flat_config(struc_config_dic: dict) -> dict:
    """Extract the flat config dict from the structured JSON config."""
    # This function can be expanded to handle any necessary flattening or
    # remapping of keys from the structured JSON config to the flat dict expected by main().
    flat_config_dic = {
        # ── Dataset ──────────────────────────────────────────────────────────────
        "dataset_name": struc_config_dic["Dataset"]["Dataset_Name"],           # base name; _train/_val/_test appended
        "train_images_dir":   struc_config_dic["Dataset"]["Directory"]["1x"]["train"]["images_dir"],
        "train_json":         struc_config_dic["Dataset"]["Directory"]["1x"]["train"]["json_file"],
        "val_images_dir":     struc_config_dic["Dataset"]["Directory"]["1x"]["val"]["images_dir"],
        "val_json":           struc_config_dic["Dataset"]["Directory"]["1x"]["val"]["json_file"],
        "test_images_dir":    struc_config_dic["Dataset"]["Directory"]["1x"]["test"]["images_dir"],
        "test_json":          struc_config_dic["Dataset"]["Directory"]["1x"]["test"]["json_file"],
        # Original (pixel-domain) images for visualisation only
        "train_orig_images_dir":    struc_config_dic["Dataset"]["Directory"]["1x"]["train"]["orig_images_dir"],
        "val_orig_images_dir":      struc_config_dic["Dataset"]["Directory"]["1x"]["val"]["orig_images_dir"],
        "test_orig_images_dir":     struc_config_dic["Dataset"]["Directory"]["1x"]["test"]["orig_images_dir"],

        # ── Latent-representation flag ───────────────────────────────────────────
        # Set True if inputs are .pt latent tensors, False if standard images.
        "use_lat_rep": True,

        # ── Input file naming (set to None to use dataset file_name as-is) ───────
        # When use_lat_rep=True the loader maps each dataset file_name to a latent
        # file.  Mirror the logic from Train_Detectron2_Main_Func.py exactly:
        #   final_path = input_dir / (input_prefix + stem + suffix)
        # where suffix = f"_{width}x{height}_{input_format}_{input_bpp}.{input_ext}"
        # Set input_suffix to "standard" to use that pattern, "bpp" for just the
        # bpp suffix, or a fixed string for a literal suffix.
        "input_prefix":    struc_config_dic["Dataset"]["Formatting"]["Input_Prefix"],
        "input_suffix":    struc_config_dic["Dataset"]["Formatting"]["Input_Suffix"],          # "standard" | "bpp" | literal string
        "input_format":    struc_config_dic["Dataset"]["Formatting"]["Input_Format"],            # e.g. "yuv400", "yuv420"
        "input_bpp":       struc_config_dic["Dataset"]["Formatting"]["Input_bpp"],              # e.g. "012", "025", "050", "075"
        "input_extension": struc_config_dic["Dataset"]["Formatting"]["Input_Extension"],               # "pt" for torch tensors

        # ── Model paths ───────────────────────────────────────────────────────────
        # Path to Detectron2 config yaml (inside model_zoo)
        "detectron2_config_file": struc_config_dic["MODEL"]["Detectron2_config_file_path"],
        # Checkpoint for the 2up bridge model
        "model_2up_weights": struc_config_dic["Box_Voting"]["model_2up_weights"],
        # Checkpoint for the 3up bridge model
        "model_3up_weights": struc_config_dic["Box_Voting"]["model_3up_weights"],

        # ── Model hyper-parameters (must match what was used during training) ─────
        "batch_size_per_image": struc_config_dic["MODEL"]["ROI_HEADS"]["BATCH_SIZE_PER_IMAGE"],
        "num_classes":          struc_config_dic["MODEL"]["ROI_HEADS"]["NUM_CLASSES"],
        "score_thresh_test":    struc_config_dic["MODEL"]["ROI_HEADS"]["SCORE_THRESH_TEST"],
        "nms_thresh_test":      struc_config_dic["MODEL"]["ROI_HEADS"]["NMS_THRESH_TEST"],
        "anchor_sizes":         struc_config_dic["MODEL"]["ANCHOR_GENERATOR"]["SIZES"],
        "anchor_aspect_ratios": struc_config_dic["MODEL"]["ANCHOR_GENERATOR"]["ASPECT_RATIOS"],
        "rpn_in_features":      struc_config_dic["MODEL"]["RPN"]["IN_FEATURES"],

        # ── Box-voting hyper-parameters ───────────────────────────────────────────
        # NMS IoU threshold applied jointly to both models' raw predictions before
        # the weighted-average merge step (keeps the best representatives).
        "voting_nms_iou":    struc_config_dic["Box_Voting"]["voting_nms_iou"],
        # Minimum IoU a candidate box must have with the selected representative to
        # participate in the weighted average (same role as in RetinaFace).
        "voting_merge_iou":  struc_config_dic["Box_Voting"]["voting_merge_iou"],

        # ── Hardware ──────────────────────────────────────────────────────────────
        "gpu_id": struc_config_dic["Hardware"]["GPU"],

        # ── Output ────────────────────────────────────────────────────────────────
        "output_dir": struc_config_dic["output_dir"],
        "num_vis_samples": 5,       # images to visualise per split
        "seed": struc_config_dic["Dataset"]["Seed"],

        # ── Class metadata for visualisation ─────────────────────────────────────
        "thing_classes":                    ["mito", "mito_pred"],
        "thing_dataset_id_to_contiguous":   {1: 0, 2: 1},
        "thing_colors":                     [(0, 0, 255), (255, 0, 0)],
        
        "LatentRepBridge" : struc_config_dic["MODEL"]["LatentRepBridge"],
    }

    return flat_config_dic
