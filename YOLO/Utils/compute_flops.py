"""Computational complexity (GMACs, parameters; ptflops) of YOLOv8m and of the YOLO Domain Translators.

Prints, for ``CVC_ClinicDB_yolov8m.pt`` on a ``input_shape`` image: the whole model, its first ``cut_point`` layers
(the pixel-domain layers the DT replaces) and the pruned model (whole − first layers); then each DT ``arch_idx`` of
``dt_arch_idx`` on a ``latent_shape`` latent (JPEG AI luma latent of the image: 160 channels, 1/16 resolution).

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``).
"""
from cdip_core import paths as cdip_paths
from torch import nn
from ptflops import get_model_complexity_info
from ultralytics import YOLO
from cdip_detection.YOLO.Models.DomainTranslator import DomainTranslator


def complexity(model, shape):
    """(GMACs, parameters) of ``model`` for one input of ``shape`` (C, H, W)."""
    model.eval()
    macs, _ = get_model_complexity_info(model, shape, as_strings=False, print_per_layer_stat=False, verbose=False)
    return macs / 1e9, sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    weights = cdip_paths.YOLO_SAM2 + "/YOLO_Checkpoints/CVC_ClinicDB_yolov8m.pt"
    input_shape = (3, 480, 640)      # CVC-ClinicDB image
    latent_shape = (160, 30, 40)     # its JPEG AI luma latent
    cut_point = 2                    # layers replaced by the DT
    # dt_arch_idx = [2, 3]  (previous numbering)
    dt_arch_idx = [0, 1]             # baseline, ProMIC DT (see YOLO/Models/DomainTranslator.py)

    yolo = YOLO(weights).model
    full_gmacs, full_params = complexity(yolo, input_shape)
    pd_gmacs, pd_params = complexity(nn.Sequential(*list(yolo.model.children())[:cut_point]), input_shape)
    print(f"YOLOv8m {input_shape}: {full_gmacs:.2f} GMACs")
    print(f"First {cut_point} layers: {pd_gmacs:.2f} GMACs, {pd_params} parameters")
    print(f"Pruned model: {full_gmacs - pd_gmacs:.2f} GMACs")
    for arch_idx in dt_arch_idx:
        dt = DomainTranslator(in_channels=latent_shape[0], out_channels=96, cfg_dict={"arch_idx": arch_idx})
        gmacs, params = complexity(dt, latent_shape)
        print(f"DT arch_idx {arch_idx} {latent_shape}: {gmacs:.2f} GMACs, {params} parameters")
