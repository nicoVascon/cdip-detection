"""Complexity (GMACs, parameters) of the Detectron2 detector or of the Domain Translator, with ``ptflops``.

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``):

- ``model = "DT"``: the DT alone (``arch_idx``: 1 = ProMIC (LRB), 0 = baseline, see ``Models/DomainTranslator.py``) on the latent of
  one image (160 x H/16 x W/16).
- ``model = "Detectron2"``: the whole pixel-domain Faster R-CNN of ``cfgs/Lucchi++/parameters_ImgDom_Train_DecImgs.json``
  on one image (the detector config only sets anchors and heads; the input size comes from ``dataset``).

``multi_scale = True`` doubles the detector input (the 2x input of the multi-scale model). It does not change the DT
input: the multi-scale models read the 1x latents, and the 3up DT (``arch_idx`` 5) does the extra up-sampling.
"""
import torch
import ptflops
from ptflops import get_model_complexity_info
from cdip_core import paths as cdip_paths
from cdip_detection.Detectron2.Utils.create_models import create_DomainTranslator, create_Detectron2

IMAGE_SIZES = {"Lucchi++": (768, 1024), "Kasthuri++": (1536, 1664)}  # H, W of the (padded) images


def compute_flops(model, dataset, arch_idx=1, multi_scale=False):
    """Prints the per-layer statistics and returns (MACs, params) as strings."""
    h, w = IMAGE_SIZES[dataset]
    with torch.cuda.device(0):
        if model == "Detectron2":
            from detectron2.layers import Conv2d
            net = create_Detectron2(cdip_paths.here(__file__, "../cfgs/Lucchi++/parameters_ImgDom_Train_DecImgs.json"))
            if multi_scale:
                h, w = 2 * h, 2 * w
            input_shape = (3, h, w)
            inputs = {"image": torch.randn(input_shape), "height": h, "width": w}
            return get_model_complexity_info(net, input_shape,
                                             input_constructor=lambda x: {"batched_inputs": [inputs]},
                                             as_strings=True, print_per_layer_stat=True, verbose=True,
                                             custom_modules_hooks={Conv2d: ptflops.pytorch_ops.conv_flops_counter_hook})
        net = create_DomainTranslator(arch_idx)
        return get_model_complexity_info(net, (160, h // 16, w // 16), as_strings=True,
                                         print_per_layer_stat=True, verbose=True)


if __name__ == "__main__":
    model = "DT"            # "DT" or "Detectron2"
    dataset = "Lucchi++"    # "Lucchi++" or "Kasthuri++"
    arch_idx = 1            # DT only
    multi_scale = False     # Detectron2 only

    macs, params = compute_flops(model, dataset, arch_idx, multi_scale)
    print("Complexity:", macs)
    print("Params:", params)
