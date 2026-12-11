"""Model factories for ``compute_flops.py`` (complexity of the Detectron2 detector and of the Domain Translator).

- ``create_DomainTranslator(arch_idx)``: the DT alone (``Detectron2/Models/DomainTranslator.py``), variant ``arch_idx``.
- ``create_Detectron2(config_dic_path)``: the Faster R-CNN of a detector config, built as in
  ``Train_Detectron2_Main_Func`` (same template, anchors, RPN features, ROI heads, weights) with nothing frozen.
"""
from cdip_core import paths as cdip_paths


def create_DomainTranslator(arch_idx=1):
    """DT with 160 input channels; ``arch_idx`` as ``MODEL.LatentRepBridge.GDTT.arch_idx`` (1 = LRB, 0 = baseline)."""
    from detectron2.config import CfgNode
    from cdip_detection.Detectron2.Models.DomainTranslator import DomainTranslator
    cfg = CfgNode({"MODEL": {"LatentRepBridge": {"GDTT": {"arch_idx": arch_idx}}}})
    return DomainTranslator(in_channels=160, cfg_dict=cfg)


def create_Detectron2(config_dic_path):
    """Faster R-CNN of the config at ``config_dic_path`` (loaded with ``cdip_paths.load_config``), on its GPU."""
    import os
    import random
    import logging
    import numpy as np
    import torch
    import cdip_detection.Detectron2.Models.DomainTranslator  # registers the DomainTranslator in cdip-detectron2
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg

    np.float = float
    logging.getLogger('PIL').setLevel(logging.INFO)

    config_dic = cdip_paths.load_config(config_dic_path)

    seed = config_dic["Dataset"]["Seed"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_dic["MODEL"]["Detectron2_config_file_path"]))
    cfg.mapper = "DatasetMapper_LatentRep" if config_dic["Dataset"]["Use_LatRep"] else None  # read by the model build
    if config_dic["MODEL"]["Detectron2_checkpoint_url"].endswith(".yaml"):
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_dic["MODEL"]["Detectron2_checkpoint_url"])
    else:
        cfg.MODEL.WEIGHTS = config_dic["MODEL"]["Detectron2_checkpoint_url"]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = config_dic["MODEL"]["ANCHOR_GENERATOR"]["SIZES"]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = config_dic["MODEL"]["ANCHOR_GENERATOR"]["ASPECT_RATIOS"]
    cfg.MODEL.RPN.IN_FEATURES = config_dic["MODEL"]["RPN"]["IN_FEATURES"]
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = config_dic["MODEL"]["ROI_HEADS"]["BATCH_SIZE_PER_IMAGE"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = config_dic["MODEL"]["ROI_HEADS"]["NUM_CLASSES"]
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = config_dic["MODEL"]["ROI_HEADS"]["SCORE_THRESH_TEST"]
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = config_dic["MODEL"]["ROI_HEADS"]["NMS_THRESH_TEST"]
    cfg.MODEL.DEVICE = "cuda:" + str(config_dic["Hardware"]["GPU"])
    cfg.MODEL.BACKBONE.FREEZE_FROM = 0
    cfg.MODEL.BACKBONE.FREEZE_AT = 0
    return DefaultPredictor(cfg).model
