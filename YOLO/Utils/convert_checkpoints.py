"""
Convert checkpoints saved before the CDIP repositories were split so they load with the cdip_* packages.

ultralytics saves whole model objects with pickle, and pickle stores each class by its import path. Checkpoints
trained before the split refer to e.g. ``CoMBINNe.Compressed_Dom_Processing.Detection.YOLO.Models.DomainTranslator``,
which no longer exists. This script loads each checkpoint with those paths mapped to the cdip_* packages
(``cdip_detection.YOLO.Models.DomainTranslator``) and saves it again, so the new file refers to the new paths.
Weights and every other entry are left untouched; each converted file is checked against the original
(same entries, bit-identical tensors, same model structure) and a SHA256SUMS file is written.

usage:
    python convert_checkpoints.py CHECKPOINT_OR_FOLDER [...] --out-dir OUT_DIR

Folders are searched recursively for *.pt files and their sub-folder structure is kept in OUT_DIR.
The original files are never modified. Requires the cdip packages used by the checkpoints (e.g. cdip-detection)
and the ultralytics version that trained them.
"""
import argparse
import collections
import hashlib
import importlib
import os
import pickle
import pickletools
import sys
import types
import zipfile

import torch

OLD_PREFIX = "CoMBINNe.Compressed_Dom_Processing."
PACKAGES = {                       # old folder name -> cdip package
    "Detection": "cdip_detection",
    "Segmentation": "cdip_segmentation",
    "Data_Augmentation": "cdip_augmentation",
    "MultiScale_Detection": "cdip_multiscale",
    "I2I_Translation": "cdip_cmic",
}


def new_module_name(module):
    """Return the cdip_* module path for an old CoMBINNe path (unchanged for any other module)."""
    if not module.startswith(OLD_PREFIX):
        return module
    folder, _, rest = module[len(OLD_PREFIX):].partition(".")
    if folder not in PACKAGES:
        raise KeyError(f"No cdip package known for '{module}'")
    return PACKAGES[folder] + ("." + rest if rest else "")


class _RemapUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(new_module_name(module), name)


# pickle module for torch.load(..., pickle_module=...) that resolves the old paths
remap_pickle = types.ModuleType("remap_pickle")
remap_pickle.__dict__.update({k: v for k, v in pickle.__dict__.items() if not k.startswith("__")})
remap_pickle.Unpickler = _RemapUnpickler


def referenced_classes(path):
    """(module, name) of every class referenced by the checkpoint's pickle, read without loading it."""
    with zipfile.ZipFile(path) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    found, strings = collections.Counter(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
            found[(strings[-2], strings[-1])] += 1
        elif op.name == "GLOBAL":
            found[tuple(arg.split(" ", 1))] += 1
    return found


def _compare(a, b, where="ckpt"):
    """Raise if a and b differ (tensors bit-identical, modules: same structure and parameters/buffers)."""
    if type(a) is not type(b):
        raise AssertionError(f"{where}: type {type(a)} != {type(b)}")
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise AssertionError(f"{where}: tensor differs")
    elif isinstance(a, torch.nn.Module):
        if repr(a) != repr(b):
            raise AssertionError(f"{where}: module structure differs")
        sa, sb = a.state_dict(), b.state_dict()
        if sa.keys() != sb.keys():
            raise AssertionError(f"{where}: state_dict keys differ")
        for k in sa:
            _compare(sa[k], sb[k], f"{where}.{k}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"{where}: keys differ")
        for k in a:
            _compare(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f"{where}: length differs")
        for i, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f"{where}[{i}]")
    elif a != b and not (a != a and b != b):              # NaN == NaN for this purpose
        raise AssertionError(f"{where}: {a!r} != {b!r}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def convert(src, dst):
    """Convert one checkpoint. Returns the list of old classes that were remapped."""
    old = sorted(f"{m}.{n}" for (m, n) in referenced_classes(src) if m.startswith(OLD_PREFIX))
    for (m, n) in {(m, n) for (m, n) in referenced_classes(src) if m.startswith(OLD_PREFIX)}:
        getattr(importlib.import_module(new_module_name(m)), n)       # fail early if a class is missing
    original = torch.load(src, map_location="cpu", weights_only=False, pickle_module=remap_pickle)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(original, dst)

    left = [f"{m}.{n}" for (m, n) in referenced_classes(dst) if m.startswith(OLD_PREFIX)]
    if left:
        raise AssertionError(f"{dst} still refers to {left}")
    converted = torch.load(dst, map_location="cpu", weights_only=False)        # plain load, no remapping
    _compare(original, converted)
    return old


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="checkpoint files or folders (searched recursively for *.pt)")
    parser.add_argument("--out-dir", required=True, help="folder for the converted checkpoints and SHA256SUMS")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    jobs = []
    for inp in args.inputs:
        inp = os.path.abspath(inp)
        if os.path.isdir(inp):
            for root, _, files in os.walk(inp):
                for fn in sorted(files):
                    if fn.endswith(".pt"):
                        src = os.path.join(root, fn)
                        jobs.append((src, os.path.join(out_dir, os.path.relpath(src, inp))))
        else:
            jobs.append((inp, os.path.join(out_dir, os.path.basename(inp))))
    for src, dst in jobs:
        if os.path.realpath(src) == os.path.realpath(dst):
            sys.exit(f"Refusing to overwrite the original checkpoint {src}; choose another --out-dir")

    sums, failed = [], 0
    for src, dst in jobs:
        try:
            old = convert(src, dst)
        except Exception as e:                                         # keep going, report at the end
            failed += 1
            print(f"FAILED    {src}: {type(e).__name__}: {e}")
            continue
        sums.append(f"{sha256(dst)}  {os.path.relpath(dst, out_dir)}")
        print(f"{'converted' if old else 'resaved  '} {src} -> {dst}" + (f"  ({', '.join(old)})" if old else ""))
    if sums:
        with open(os.path.join(out_dir, "SHA256SUMS"), "a") as f:
            f.write("\n".join(sums) + "\n")
    print(f"{len(sums)} converted, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
