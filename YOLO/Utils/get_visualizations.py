"""Qualitative YOLO detection figures on the CVC-ClinicDB test set (paper Figure 19).

For each rate, a YOLO model runs on the test latents (``use_latRep``), the decoded images (``use_imgDom``) or the
original images, and its boxes are drawn on the decoded/original image → ``<output_dir>/<id>_yolo.png``; with
``plot_gt_bbxs`` the ground-truth boxes → ``<id>_gt.png``. Predictions run under CUDA bfloat16 autocast (as for the
published figures).

Edit the variables under ``if __name__ == "__main__":`` (``model``: ``"ProMIC"`` or ``"Baseline"``) and run the script
(venv ``venv_SAM2_py3.8``). Checkpoints: ``results_paths.figure_models_CVC`` (model -> rate -> YOLO checkpoint).
Output: ``${CDIP_RESULTS}/Segmentation/YOLO/results/Visualizations/CVC_ClinicDB_YOLO_<rate>bpp_<model><out_suffix>/``.
"""
from cdip_core import paths as cdip_paths
from cdip_detection.YOLO.Utils.results_paths import figure_models_CVC
from ultralytics import YOLO
from ultralytics.utils import ops
from PIL import Image
import cv2
import glob
import os
import numpy as np
import torch

ORIG_IMG_SIZE = [288, 384, 3]  # CVC-ClinicDB image (H, W, C)


def setup_device():
    """CUDA with bfloat16 autocast for the whole run (TF32 on Ampere and newer)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")
    if device.type == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    return device


def main(config_dict):
    """Draw the predicted (and ground-truth) boxes of one model on the test images of one rate."""
    checkpoint_add = config_dict["checkpoint_add"]
    use_latRep = config_dict.get("use_latRep", False)
    use_imgDom = config_dict.get("use_imgDom", False)
    output_dir = config_dict.get("output_dir", "./results")
    bpp = config_dict.get("bpp", "100")
    plot_gt_bbxs = config_dict.get("plot_gt_bbxs", False)

    print("Configuration: ", config_dict)
    os.makedirs(output_dir, exist_ok=True)

    yolo_model = YOLO(checkpoint_add)
    print("YOLO model:", yolo_model)

    root_path = (cdip_paths.WORKSPACE + "/Segmentation/datasets/CVC-ClinicDB")
    if use_latRep:
        image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{bpp}bpp/LatRep/images/test/*.pt")
    elif use_imgDom:
        image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{bpp}bpp/ImgDom/images/test/*.png")
    else:
        image_list = glob.glob(root_path + "/CVC_clinicdb/CVC_clinicdb/valid/images/*.png")

    arr = len(image_list)
    for i in range(arr):
        img_path = image_list[i]
        image_name = img_path.split('/')[-1]
        if use_latRep or use_imgDom:
            image_name = image_name.split('_')[1] + '.png'

        # Load the input and run the model
        if use_latRep:
            latRepCfg = {
                "enable": True,
                "orig_img_size": ORIG_IMG_SIZE,
                "Formatting": {
                    "Input_Prefix": "YHat_",
                    "Input_Suffix": "standard",
                    "Input_Format": "8bit_sRGB",
                    "Input_bpp": bpp,
                    "Input_Extension": "pt"
                },
                "load_PD_data": {
                    "enable": True,
                    "Formatting": {
                        "Input_Prefix": "VM_",
                        "Input_Suffix": "standard",
                        "Input_Format": "8bit_sRGB",
                        "Input_bpp": bpp,
                        "Input_Extension": "png"
                    }
                }
            }
            imgDom_path = str(image_list[i]).replace("/LatRep/", "/ImgDom/").replace(
                latRepCfg["Formatting"]["Input_Prefix"],
                latRepCfg["load_PD_data"]["Formatting"]["Input_Prefix"]
            )
            imgDom_path = imgDom_path.replace(
                latRepCfg["Formatting"]["Input_Extension"],
                latRepCfg["load_PD_data"]["Formatting"]["Input_Extension"]
            )
            imgDom_img = np.array(Image.open(imgDom_path).convert("RGB"))
            image = torch.load(image_list[i], map_location=torch.device('cpu'))[0]
            results = yolo_model.predict([image.numpy()], imgsz=640, conf=0.5, latRepCfg=latRepCfg)
            display_image = imgDom_img
        elif use_imgDom:
            latRepCfg = {"orig_img_size": ORIG_IMG_SIZE}
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5, latRepCfg=latRepCfg)
            display_image = np.array(image.convert("RGB"))
        else:
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            display_image = np.array(image.convert("RGB"))

        boxes = results[0].boxes
        if boxes.shape[0] == 0:
            print(f"No boxes detected for {image_name}")
            continue

        # Predicted boxes
        yolo_img = display_image.copy()
        for box in boxes.xyxyn:
            x1, y1, x2, y2 = box
            x1 = int(x1 * yolo_img.shape[1])
            y1 = int(y1 * yolo_img.shape[0])
            x2 = int(x2 * yolo_img.shape[1])
            y2 = int(y2 * yolo_img.shape[0])
            cv2.rectangle(yolo_img, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=2)
        yolo_save_path = os.path.join(output_dir, f"{image_name.split('.')[0]}_yolo.png")
        cv2.imwrite(yolo_save_path, cv2.cvtColor(yolo_img, cv2.COLOR_RGB2BGR))

        # Ground-truth boxes
        if plot_gt_bbxs:
            ext = ".pt" if use_latRep else ".png"
            bboxes_path = str(os.path.join(root_path, image_list[i])).replace("/images/", "/labels/").replace(ext, ".txt")
            bboxes = np.loadtxt(bboxes_path, delimiter='\t')
            if bboxes.ndim == 1:
                bboxes = bboxes.reshape(1, -1)
            boxes_gt = torch.from_numpy(bboxes[:, 1:])
            boxes_gt = ops.xywhn2xyxy(boxes_gt, w=ORIG_IMG_SIZE[1], h=ORIG_IMG_SIZE[0], padw=0, padh=0)
            boxes_gt = boxes_gt.cpu().numpy()

            gt_img = display_image.copy()
            scale_w = display_image.shape[1] / ORIG_IMG_SIZE[1]
            scale_h = display_image.shape[0] / ORIG_IMG_SIZE[0]
            for box in boxes_gt:
                x1, y1, x2, y2 = box
                x1 = int(x1 * scale_w)
                y1 = int(y1 * scale_h)
                x2 = int(x2 * scale_w)
                y2 = int(y2 * scale_h)
                cv2.rectangle(gt_img, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=2)
            gt_save_path = os.path.join(output_dir, f"{image_name.split('.')[0]}_gt.png")
            cv2.imwrite(gt_save_path, cv2.cvtColor(gt_img, cv2.COLOR_RGB2BGR))
            print(f"Saved GT detection image: {gt_save_path}")

        print(f"Processed [{i+1}/{arr}]: {image_name}")


if __name__ == "__main__":
    model = "ProMIC"                  # "ProMIC" or "Baseline"
    rates = ["100", "075", "050", "025", "012"]
    out_suffix = "_Test"              # "" overwrites the published figures

    setup_device()
    for bpp in rates:
        weight_path = figure_models_CVC[model][bpp]
        my_config = {
            "checkpoint_add": weight_path,
            "use_latRep": True,
            "use_imgDom": False,
            "output_dir": (cdip_paths.RESULTS + f"/Segmentation/YOLO/results/Visualizations/"
                           f"CVC_ClinicDB_YOLO_{bpp}bpp_{model}{out_suffix}"),
            "bpp": bpp,
            "plot_gt_bbxs": True
        }
        print(f"Running main with bpp={bpp} and checkpoint={weight_path}")
        main(my_config)
