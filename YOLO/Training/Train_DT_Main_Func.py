"""GDTT (Guided DT Training) for YOLO: train the DT so that ``DT(latent)`` matches ``PD_L(decoded image)``.

``PD_L`` = layers ``0..1`` of the pixel-domain YOLO given by ``MODEL.weights``, frozen. Loss: MSE; SGD with
``ReduceLROnPlateau`` and early stopping on the val MSE; best DT → ``<output>/checkpoints/best_model.pt``. After each
epoch the whole YOLO with the current DT is evaluated on train/val/test (TensorBoard). At the end ``best_model.pt`` is
evaluated → ``<output>/inference_<split>/inference_results.json`` (MSE + ``map``, ``map50``, ``map75``, precision,
recall). The train loader is shuffled with ``Dataset.DL_Seed``; without it cdip-yolo uses ultralytics' fixed default
generator seed, so the order is the same on every run.

Run: ``python Train_DT_Main_Func.py --config ../cfgs/CVC-ClinicDB/parameters_GDTT.json --Section.Key value``, or
``main()`` from ``Train_DT_Optuna.py``.
"""
from cdip_core import paths as cdip_paths
import json
import os
import gc
import torch
from torch import nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import distributed as dist
from yaml_config_override import add_arguments
import logging
import numpy as np
import random
from matplotlib import pyplot as plt
import math
import pickle
import time

# Ultralytics (cdip-yolo)
from ultralytics import YOLO
from ultralytics.utils import LOCAL_RANK, DEFAULT_CFG_DICT, LOGGER, RANK, YAML, callbacks, checks
from ultralytics.utils.torch_utils import TORCH_2_4
from ultralytics.cfg import TASK2DATA
from ultralytics.utils.checks import check_amp, check_imgsz

# Import Tensorflow Libraries
import tensorflow as tf
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    # Configure the GPU devices
    for device in physical_devices:
        tf.config.experimental.set_memory_growth(device, True)
        tf.config.experimental.set_virtual_device_configuration(device, [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=50)])

from cdip_detection.YOLO.Models.DomainTranslator import DomainTranslator
import cdip_core.utils.Generic_Functions as gf
import cdip_core.utils.TensorBoard_Functions as tbf

np.float = float

pil_logger = logging.getLogger('PIL')
pil_logger.setLevel(logging.INFO)

def load_domain_translator(model, domain_translator, config_dic):
    """Insert a new DT in ``model`` and load ``domain_translator`` (checkpoint path or module) into it."""
    DT_model = build_domain_translator(model, config_dic)
    if isinstance(domain_translator, str):
        print("Loading Domain Translator from: ", domain_translator)
        DT_model.load_state_dict(torch.load(domain_translator))
    else:
        print("Loading Domain Translator from the model")
        DT_model.load_state_dict(domain_translator.state_dict())

def build_domain_translator(model, config_dic):
    """Same surgery as cdip-yolo: layers ``0..cut_point-1`` → ``Identity`` + a new DT (cut point 2, YOLOv8m)."""
    cut_point = 2
    domain_translator = DomainTranslator(in_channels=config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["in_channels"],
                                         out_channels=config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["out_channels"],
                                         cfg_dict={"arch_idx": config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"]}
                                         ).to(next(model.model.model.parameters()).device)
    iden_layer_list = [nn.Identity() for _ in range(cut_point - 1)]
    for i, m in enumerate(iden_layer_list):
        m.f = -1
        m.i = i
    domain_translator.f = -1  # input from the previous layer (the latent representation)
    domain_translator.i = model.model.model[cut_point].i  # same index as the model's cut point
    model.model.model = nn.Sequential(
        *iden_layer_list,
        domain_translator,
        *list(model.model.model.children())[cut_point:]
    )
    return domain_translator


def get_trainer(model, **kwargs):
    model._check_is_pytorch_model()
    if hasattr(model.session, "model") and model.session.model.id:  # Ultralytics HUB session with loaded model
        if any(kwargs):
            LOGGER.warning("using HUB training arguments, ignoring local training arguments.")
        kwargs = model.session.train_args  # overwrite kwargs

    checks.check_pip_update_available()

    overrides = YAML.load(checks.check_yaml(kwargs["cfg"])) if kwargs.get("cfg") else model.overrides
    custom = {
        # NOTE: handle the case when 'cfg' includes 'data'.
        "data": overrides.get("data") or DEFAULT_CFG_DICT["data"] or TASK2DATA[model.task],
        "model": model.overrides["model"],
        "task": model.task,
    }  # method defaults
    args = {**overrides, **custom, **kwargs, "mode": "train"}  # highest priority args on the right
    if args.get("resume"):
        args["resume"] = model.ckpt_path

    model.trainer = (model._smart_load("trainer"))(overrides=args, _callbacks=model.callbacks)
    if not args.get("resume"):  # manually set model only if not resuming
        model.trainer.model = model.trainer.get_model(weights=model.model if model.ckpt else None, cfg=model.model.yaml)
        model.model = model.trainer.model

    model.trainer.hub_session = model.session  # attach optional HUB session
    return model.trainer

def setup_trainer(trainer, world_size):
    """Build dataloaders and optimizer on correct rank process."""
    # Model
    trainer.run_callbacks("on_pretrain_routine_start")
    trainer.set_model_attributes()

    # Check AMP
    trainer.amp = torch.tensor(trainer.args.amp).to(trainer.device)  # True or False
    if trainer.amp and RANK in {-1, 0}:  # Single-GPU and DDP
        callbacks_backup = callbacks.default_callbacks.copy()  # backup callbacks as check_amp() resets them
        trainer.amp = torch.tensor(check_amp(trainer.model), device=trainer.device)
        callbacks.default_callbacks = callbacks_backup  # restore callbacks
    if RANK > -1 and world_size > 1:  # DDP
        dist.broadcast(trainer.amp.int(), src=0)  # broadcast from rank 0 to all other ranks; gloo errors with boolean
    trainer.amp = bool(trainer.amp)  # as boolean
    trainer.scaler = (
        torch.amp.GradScaler("cuda", enabled=trainer.amp) if TORCH_2_4 else torch.cuda.amp.GradScaler(enabled=trainer.amp)
    )
    if world_size > 1:
        trainer.model = nn.parallel.DistributedDataParallel(trainer.model, device_ids=[RANK], find_unused_parameters=True)

    # Check imgsz
    gs = max(int(trainer.model.stride.max() if hasattr(trainer.model, "stride") else 32), 32)  # grid size (max stride)
    trainer.args.imgsz = check_imgsz(trainer.args.imgsz, stride=gs, floor=gs, max_dim=1)
    trainer.stride = gs  # for multiscale training

    # Batch size
    if trainer.batch_size < 1 and RANK == -1:  # single-GPU only, estimate best batch size
        trainer.args.batch = trainer.batch_size = trainer.auto_batch()

    # Dataloaders
    batch_size = trainer.batch_size // max(world_size, 1)
    return batch_size

def get_dataloader(trainer, split, batch_size, DL_Seed=None):
    if split == "train":
        if hasattr(trainer, "train_loader") and trainer.train_loader is not None:
            # If the train_loader already exists, return it
            return trainer.train_loader
    # Note: When training DOTA dataset, double batch size could get OOM on images with >2000 objects.
        print("LOCAL_RANK: ", LOCAL_RANK)
        trainer.train_loader = trainer.get_dataloader(
            trainer.data["train"], batch_size=batch_size, rank=LOCAL_RANK, mode="train",
            my_seed=DL_Seed
        )
        return trainer.train_loader
    elif split == "val":
        if hasattr(trainer, "val_loader") and trainer.val_loader is not None:
            # If the val_loader already exists, return it
            return trainer.val_loader
        trainer.val_loader = trainer.get_dataloader(
            trainer.data.get("val"),
            batch_size=batch_size,
            rank=-1,
            mode="val",
        )
        return trainer.val_loader
    elif split == "test":
        if hasattr(trainer, "test_loader") and trainer.test_loader is not None:
            # If the test_loader already exists, return it
            return trainer.test_loader
        trainer.test_loader = trainer.get_dataloader(
            trainer.data.get("test"),
            batch_size=batch_size,
            rank=-1,
            mode="val",
        )
        return trainer.test_loader
    else:
        raise ValueError(f"Invalid split: {split}. Expected 'train', 'val', or 'test'.") 

def object_detection_assessment(config_dic, domain_translator, set_stuff, set_name):
    """Whole YOLO (``MODEL.weights`` + ``domain_translator``) evaluated on ``set_name``; returns the DT module."""
    print("----------------- Object Detection Assessment -----------------")
    batch_size = config_dic["SOLVER"]["IMS_PER_BATCH"]
    model = YOLO(config_dic["MODEL"]["weights"])
    load_domain_translator(model, domain_translator, config_dic)
    results = model.val(
        data=config_dic["Dataset"]["yaml_file_path"],
        imgsz=max(config_dic["Dataset"]["image_size"]),
        batch=batch_size,
        save_json=False,
        conf=0.5,
        iou=0.7,
        max_det=300,
        half=False,
        device=config_dic["Hardware"]["Device"],
        dnn=False,
        plots=False,
        classes=None,
        rect=True,
        split=set_name,
        verbose=True,
        save_txt=False,
        save_conf=False,
        workers=8,
        augment=False,
        agnostic_nms=False,
        single_cls=False,
        latRepCfg = config_dic["Dataset"]["latRepCfg"],  # Latent Representation Configuration
    )         
    print("Object Detection Assessment Results:")
    results_dict = {
        "map": results.box.map,  # mAP@0.5:0.95
        "map50": results.box.map50,  # mAP@0.5
        "map75": results.box.map75,  # mAP@0.75
        "precision": results.box.p[0],  # Precision
        "recall": results.box.r[0],  # Recall
    }
    print("Results Dictionary: ", results_dict)
    for metric in results_dict.keys():
        set_stuff["AverageMeters"][set_name][metric].update(results_dict[metric])

    DT_model = model.model.model[1]  # Extract the Domain Translator from the model
    return DT_model
 
def activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, set_name, epoch = 0):
    """MSE (and MAE, MAPE, angle with ``Compute_Aux_Metrics``) between DT and ``PD_L`` activations on ``set_name``."""
    print("----------------- Activations Optimization Assessment -----------------")
    criterion = nn.MSELoss()
    
    # Activations optimization assessment
    domain_translator.eval()
    start = time.time()
    if config_dic["General"]["Compute_Aux_Metrics"]:
        str_holder = gf.Str_Holder("Batches. Loss: %e, mAE: %e, MAPE: %e, DisAng: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg, set_stuff["AverageMeters"][set_name]["MAE"].avg, set_stuff["AverageMeters"][set_name]["MAPE"].avg, set_stuff["AverageMeters"][set_name]["DisAng"].avg))
    else:
        str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg))
    batch_size = config_dic["SOLVER"]["IMS_PER_BATCH"]
    inference_loader = get_dataloader(config_dic["trainer"], set_name, batch_size)
    inference_dl_iter = enumerate(inference_loader)
    
    num_batches = np.ceil(config_dic["Dataset"]["Num_Imgs"][set_name] / config_dic["SOLVER"]["IMS_PER_BATCH"])   
    with torch.no_grad():
        for i, cd_data_dicts in gf.progressbar(inference_dl_iter, "%s. \tEpoch %d: " % (set_name, epoch + 1), str_holder, 40, count=num_batches):
            # Preprocess the batch
            cd_data_dicts = config_dic["trainer"].preprocess_batch(cd_data_dicts)
            images = cd_data_dicts["img"]
            lat_reps = cd_data_dicts["latRep"]
            
            pd_outputs = pd_model(images)
            cd_outputs = domain_translator(lat_reps)
            
            # Loss Calculation
            pd_outputs = pd_outputs.view(pd_outputs.shape[0], -1)
            cd_outputs = cd_outputs.view(cd_outputs.shape[0], -1)
            loss = criterion(cd_outputs, pd_outputs)

            set_stuff["AverageMeters"][set_name]["loss"].update(loss.item())           
            
            
            if config_dic["General"]["Compute_Aux_Metrics"]:
                # MAE Value Calculation
                batch_MAE = torch.mean(torch.abs(pd_outputs - cd_outputs))
                set_stuff["AverageMeters"][set_name]["MAE"].update(batch_MAE.cpu().detach().numpy())
                # MAPE Value Calculation
                perc_error_vector = torch.abs(pd_outputs[pd_outputs != 0] - cd_outputs[pd_outputs != 0]) / pd_outputs[pd_outputs != 0]
                batch_MAPE = torch.mean(perc_error_vector)
                set_stuff["AverageMeters"][set_name]["MAPE"].update(batch_MAPE.cpu().detach().numpy())
                # Dissimilarity Angle Value Calculation
                norm_pd_outputs = pd_outputs / torch.sqrt(pd_outputs.pow(2).sum(axis=1, keepdim=True)) # Normalize pd_outputs
                norm_cd_outputs = cd_outputs / torch.sqrt(cd_outputs.pow(2).sum(axis=1, keepdim=True)) # Normalize cd_outputs
                batch_DisAng = torch.mean(torch.acos((norm_pd_outputs * norm_cd_outputs).sum(axis=1))) * 180 / math.pi
                set_stuff["AverageMeters"][set_name]["DisAng"].update(batch_DisAng.cpu().detach().numpy())
                str_holder.string = "Batches. Loss: %e, MAE: %e, MAPE: %e, DisAng: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg, set_stuff["AverageMeters"][set_name]["MAE"].avg, set_stuff["AverageMeters"][set_name]["MAPE"].avg, set_stuff["AverageMeters"][set_name]["DisAng"].avg)
            else:
                str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"][set_name]["loss"].avg)
            
            a = pd_outputs.detach().cpu()
            b = cd_outputs.detach().cpu()
            del a
            del b
            gc.collect()
            
    
    end = time.time()
    print(f"{set_name} Activation Optimization Assessment Time: {end-start}")

def plot_pairs(config_dic, pd_input, cd_input, pd_activ, cd_activ, epoch):
    """Plot pairs of PD and CD tensors."""
    # Convert tensors to numpy arrays
    pd_input_np = pd_input[0].detach().cpu().numpy()
    cd_input_np = cd_input[0].detach().cpu().numpy()
    pd_activ_np = pd_activ[0].detach().cpu().numpy()
    cd_activ_np = cd_activ[0].detach().cpu().numpy()
    
    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    plt.suptitle(f"Epoch {epoch} - PD vs CD Pairs", fontsize=16)
    
    axes[0, 0].imshow(pd_input_np.transpose(1, 2, 0))  # Assuming tensor shape is (C, H, W)
    axes[0, 0].set_title("PD Input")
    axes[0, 1].imshow(np.mean(cd_input_np, axis=0))  # Assuming tensor shape is (C, H, W)
    axes[0, 1].set_title("CD Input")
    axes[1, 0].imshow(np.mean(pd_activ_np, axis=0))  # Assuming tensor shape is (C, H, W)
    axes[1, 0].set_title("PD Activations")
    axes[1, 1].imshow(np.mean(cd_activ_np, axis=0))  # Assuming tensor shape is (C, H, W)
    axes[1, 1].set_title("CD Activations")

    plt.tight_layout()
    plots_dir = config_dic["Directories"]["output_dir"] + '/pair_plots/'
    os.makedirs(plots_dir, exist_ok=True)
    plt.savefig(f'{plots_dir}pair_plots_epoch_{epoch}.png')
    plt.close(fig)

def train_model(pd_model, domain_translator, resultsDir, train_dataset_name, valid_dataset_name, test_dataset_name, config_dic):
    
    checkpoints_dir = resultsDir + '/checkpoints/'
    if not os.path.exists(checkpoints_dir):
        os.makedirs(checkpoints_dir)

    criterion = nn.MSELoss()

    non_frozen_parameters = [p for p in domain_translator.parameters() if p.requires_grad]
    optimizer = optim.SGD(non_frozen_parameters, lr=config_dic["SOLVER"]["BASE_LR"], 
                          momentum=config_dic["SOLVER"]["MOMENTUM"])
    print("LR Scheduler: Min LR: Type: ", type(config_dic["ReduceLROnPlateau"]["min_lr"]), "Value: ", config_dic["ReduceLROnPlateau"]["min_lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode=config_dic["ReduceLROnPlateau"]["mode"], factor=config_dic["ReduceLROnPlateau"]["factor"], patience=config_dic["ReduceLROnPlateau"]["patience"],
                                  threshold=config_dic["ReduceLROnPlateau"]["threshold"], threshold_mode=config_dic["ReduceLROnPlateau"]["threshold_mode"],
                                  cooldown=config_dic["ReduceLROnPlateau"]["cooldown"], min_lr=config_dic["ReduceLROnPlateau"]["min_lr"], eps=config_dic["ReduceLROnPlateau"]["eps"])

    filepath = checkpoints_dir + 'best_model.pt'
    earlyStopping = gf.EarlyStopping(patience=config_dic["SOLVER"]["early_stopping"]["patience"], verbose=config_dic["SOLVER"]["early_stopping"]["verbose"],
                                        delta=config_dic["SOLVER"]["early_stopping"]["delta"], path=filepath, trace_func=print)
    
    # Metrics and Set Names
    metrics = ["loss", "map", "map50", "map75", "precision", "recall"]
    if config_dic["General"]["Compute_Aux_Metrics"]:
        metrics += ["MAE", "MAPE", "DisAng"]
    set_names = ["train", "val", "test"]
    inference_datasets = {"train": train_dataset_name, "val": valid_dataset_name, "test": test_dataset_name}
        
    # History
    history = {set_name: {metric: [] for metric in metrics} for set_name in set_names}
    history["train"]["lr"] = []
    
    num_epochs = config_dic["SOLVER"]["epochs"]
    batch_size = config_dic["SOLVER"]["IMS_PER_BATCH"]

    # No Dataset.DL_Seed: ultralytics' fixed default loader seed
    train_loader = get_dataloader(config_dic["trainer"], "train", batch_size, DL_Seed=config_dic["Dataset"].get("DL_Seed"))
    for epoch in range(num_epochs):
        train_dl_iter = enumerate(train_loader)
        
        avgMeters_dict = {set_name: {metric: gf.AverageMeter() for metric in metrics} for set_name in set_names}
        avgMeters_dict["train"]["lr"] = gf.AverageMeter() # Learning Rate Average Meter only for training
        set_stuff = {"AverageMeters": avgMeters_dict,
                     "InferenceDatasets": inference_datasets}

        # Training loop
        domain_translator.train()
        start = time.time()
        if config_dic["General"]["Compute_Aux_Metrics"]:
            str_holder = gf.Str_Holder("Batches. Loss: %e, mAE: %e, MAPE: %e, DisAng: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg, set_stuff["AverageMeters"]["train"]["MAE"].avg, set_stuff["AverageMeters"]["train"]["MAPE"].avg, set_stuff["AverageMeters"]["train"]["DisAng"].avg))
        else:
            str_holder = gf.Str_Holder("Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg))
        num_batches = len(train_loader)  
        for i, cd_data_dicts in gf.progressbar(train_dl_iter, "Train\tEpoch %d: " % (epoch + 1), str_holder, 40, count=num_batches):
            # Preprocess the batch
            cd_data_dicts = config_dic["trainer"].preprocess_batch(cd_data_dicts)
            images = cd_data_dicts["img"]
            lat_reps = cd_data_dicts["latRep"]

            optimizer.zero_grad()
            
            with torch.no_grad(): 
                pd_outputs = pd_model(images)
            cd_outputs = domain_translator(lat_reps)
            
            if i == 0 and config_dic["General"]["Plot Pairs"]:
                plot_pairs(config_dic, images, lat_reps, pd_outputs, cd_outputs, epoch)
            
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
            
            if config_dic["General"]["Compute_Aux_Metrics"]:
                # MAE Value Calculation
                batch_MAE = torch.mean(torch.abs(pd_outputs - cd_outputs))
                set_stuff["AverageMeters"]["train"]["MAE"].update(batch_MAE.cpu().detach().numpy())
                # MAPE Value Calculation
                perc_error_vector = torch.abs(pd_outputs[pd_outputs != 0] - cd_outputs[pd_outputs != 0]) / pd_outputs[pd_outputs != 0]
                batch_MAPE = torch.mean(perc_error_vector) # MAPE per batch
                set_stuff["AverageMeters"]["train"]["MAPE"].update(batch_MAPE.cpu().detach().numpy())
                # Dissimilarity Angle Value Calculation
                norm_pd_outputs = pd_outputs / torch.sqrt(pd_outputs.pow(2).sum(axis=1, keepdim=True)) # Normalize pd_outputs
                norm_cd_outputs = cd_outputs / torch.sqrt(cd_outputs.pow(2).sum(axis=1, keepdim=True)) # Normalize cd_outputs
                batch_DisAng = torch.mean(torch.acos((norm_pd_outputs * norm_cd_outputs).sum(axis=1))) * 180 / math.pi
                set_stuff["AverageMeters"]["train"]["DisAng"].update(batch_DisAng.cpu().detach().numpy())
                str_holder.string = "Batches. Loss: %e, MAE: %e, MAPE: %e, DisAng: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg, set_stuff["AverageMeters"]["train"]["MAE"].avg, set_stuff["AverageMeters"]["train"]["MAPE"].avg, set_stuff["AverageMeters"]["train"]["DisAng"].avg)
            else:
                str_holder.string = "Batches. Loss: %e" % (set_stuff["AverageMeters"]["train"]["loss"].avg)
                
            a = pd_outputs.detach().cpu()
            b = cd_outputs.detach().cpu()
            del a
            del b
            gc.collect()
            
        end = time.time()
        print("\nTrain Epoch Time: " + str(end-start))
        
        for inference_dataset in set_stuff["InferenceDatasets"]:
            # Object Detection Assessment
            object_detection_assessment(config_dic, domain_translator, set_stuff, inference_dataset)
            # Activations optimization assessment
            if inference_dataset == "train":
                continue
            activations_optimization_assessment(config_dic, domain_translator, pd_model, set_stuff, inference_dataset, epoch)
        
        val_loss = set_stuff["AverageMeters"]["val"]["loss"].avg
        print("Scheduler Step. Validation Loss: " + str(val_loss))
        print("Val loss type: ", type(val_loss))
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
                set_avg_dic = {metric: set_stuff["AverageMeters"][set_name][metric].avg for metric in set_stuff["AverageMeters"][set_name]}
                tbf.write_scalars(config_dic["TensorBoard"][set_name + "_summary_writer"], set_avg_dic, epoch)
            
        # Report Validation Loss if Trial is in kwargs
        if config_dic["General"].get("Trial") is not None:
            config_dic["General"]["Trial"].report(set_stuff["AverageMeters"]["val"]["loss"].avg, epoch)

        print(f"Epoch {epoch+1}/{num_epochs}:")
        for set_name in set_stuff["AverageMeters"]:
            for metric in set_stuff["AverageMeters"][set_name]:
                print(f"\t{set_name} {metric}: {set_stuff['AverageMeters'][set_name][metric].avg}", end="")
            print("")

        # Early stopping and saving the best model on the validation loss
        earlyStopping(set_stuff["AverageMeters"]["val"]["loss"].avg, domain_translator)
        
        if earlyStopping.early_stop:
            print("\nEarly stopping!!!")
            break
        
    with open(resultsDir + '/history.pkl', 'wb') as f:
        pickle.dump(history, f)

    return history, earlyStopping.val_loss_min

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

    # Split names (of the dataset YAML)
    train_dataset_name = "train"
    valid_dataset_name = "val"
    test_dataset_name = "test"

    # Output directory
    output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"] + "/"
    config_dic["Directories"]["output_dir"] = output_dir

    # Save the configuration dictionary
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    config_dic_save_path=output_dir+"config.json"
    with open(config_dic_save_path, 'w') as f:
        json.dump(config_dic, f, indent=4)

    if config_dic["General"]["TensorBoard"]:
        # TensorBoard: Set up summary writers
        tensorflowBoardDir = config_dic["Directories"]["base_algorithm_dir"] + "/Tensorboard/" + config_dic["General"]["Experiment_Name"]
        if not os.path.exists(tensorflowBoardDir):
            os.makedirs(tensorflowBoardDir)
        
        train_log_dir = tensorflowBoardDir + '/train'
        val_log_dir = tensorflowBoardDir + '/val'
        test_log_dir = tensorflowBoardDir + '/test'
        train_summary_writer = tf.summary.create_file_writer(train_log_dir)
        val_summary_writer = tf.summary.create_file_writer(val_log_dir)
        test_summary_writer = tf.summary.create_file_writer(test_log_dir)
        config_dic["TensorBoard"] = {"train_summary_writer": train_summary_writer, 
                                     "val_summary_writer": val_summary_writer, 
                                     "test_summary_writer": test_summary_writer}
    
    # Hardware Definition
    device_indx = config_dic["Hardware"]["GPU"]
    avail_devices_count = torch.cuda.device_count()
    actual_device_indx = device_indx if device_indx < avail_devices_count else avail_devices_count - 1
    torch_device = "cuda:" + str(actual_device_indx)
    device = torch.device(torch_device if torch.cuda.is_available() else "cpu")
    config_dic["Hardware"]["Device"] = device
      
    # Initialize the Pixel Domain Model
    model = YOLO(config_dic["MODEL"]["weights"])
    model.eval() # Set the model to evaluation mode
    
    # Ultralytics trainer, used only for its dataloaders and preprocess_batch (its epochs are not used)
    config_dic["trainer"] = get_trainer(model,
        data=config_dic["Dataset"]["yaml_file_path"],  # dataset YAML
        epochs=200,
        imgsz=max(config_dic["Dataset"]["image_size"]),
        device=device,
        augment=False,
        batch=config_dic["SOLVER"]["IMS_PER_BATCH"],  # Batch size for training
        latRepCfg = config_dic["Dataset"]["latRepCfg"],  # Latent Representation Configuration
    )
    config_dic["SOLVER"]["IMS_PER_BATCH"] = setup_trainer(config_dic["trainer"], world_size=1) # world_size=1 for single GPU training
    print("Batch size set to: ", config_dic["SOLVER"]["IMS_PER_BATCH"])
    
    config_dic["Dataset"]["Num_Imgs"] = {"train": len(os.listdir(config_dic["trainer"].data["train"])),
                                        "val": len(os.listdir(config_dic["trainer"].data["val"])),
                                        "test": len(os.listdir(config_dic["trainer"].data["test"]))
                                        }
    
    # Pixel-domain processing layers (PD_L)
    cut_idx = 2
    PD_L = model.model.model[0:cut_idx].to(device) # Get the first two layers of the model
    PD_L.eval()
        
    # Training
    if config_dic["General"]["Train"]:
        DT_model = DomainTranslator(in_channels=config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["in_channels"], 
                                             out_channels=config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["out_channels"], 
                                             cfg_dict={"arch_idx": config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"]}
                                             ).to(device)
        train_model(PD_L, DT_model, output_dir, train_dataset_name, valid_dataset_name, test_dataset_name, config_dic)
        
    
    # Metrics and Set Names
    metrics = ["loss", "MAE", "MAPE", "DisAng", "map", "map50", "map75", "precision", "recall"]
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
    print("Script finished successfully!")