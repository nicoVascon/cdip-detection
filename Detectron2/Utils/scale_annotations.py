"""
scale_annotations.py
--------------------
Scales Detectron2 COCO-format annotations by a given factor.

What is scaled:
  - images[*].height / width
  - annotations[*].bbox          → [x, y, w, h]
  - annotations[*].segmentation  → polygon coords (if present)
  - annotations[*].area          → multiplied by scale²

What is preserved:
  - images[*].id / file_name
  - All category data
  - All other metadata (info, licenses, …)

Usage:
  python scale_annotations.py --input annotations.json --output annotations_scaled.json
  python scale_annotations.py --input annotations.json --output annotations_scaled.json --scale 2.0
"""

import json
import argparse
import copy
from pathlib import Path


def scale_annotations(data: dict, scale: float) -> dict:
    """Return a deep-copied annotation dict with all spatial values scaled."""
    scaled = copy.deepcopy(data)
    scale_sq = scale * scale

    # ── Images ──────────────────────────────────────────────────────────────
    for img in scaled.get("images", []):
        # Preserve id and file_name; only touch spatial fields
        img["height"] = img["height"] * scale
        img["width"]  = img["width"]  * scale

        # Keep as int if the original was int (most tools expect ints)
        if isinstance(data["images"][0]["height"], int):
            img["height"] = int(img["height"])
            img["width"]  = int(img["width"])

    # ── Annotations ─────────────────────────────────────────────────────────
    for ann in scaled.get("annotations", []):

        # Bounding box: [x_min, y_min, width, height]
        if "bbox" in ann and ann["bbox"]:
            x, y, w, h = ann["bbox"]
            ann["bbox"] = [x * scale, y * scale, w * scale, h * scale]

        # Area scales by scale²
        if "area" in ann:
            ann["area"] = ann["area"] * scale_sq
            # Keep as int if the original was int (some tools expect ints)
            if isinstance(data["annotations"][0]["area"], int):
                ann["area"] = int(ann["area"])

        # Segmentation polygons: list of [x0, y0, x1, y1, …] flat arrays
        if "segmentation" in ann and isinstance(ann["segmentation"], list):
            scaled_segs = []
            for seg in ann["segmentation"]:
                if isinstance(seg, list):
                    # Multiply every coordinate (alternating x / y) by scale
                    scaled_segs.append([coord * scale for coord in seg])
                else:
                    # RLE or unexpected format → leave untouched
                    scaled_segs.append(seg)
            ann["segmentation"] = scaled_segs

        # Keypoints: [x0, y0, v0, x1, y1, v1, …]  (v = visibility flag)
        if "keypoints" in ann and ann["keypoints"]:
            kps = ann["keypoints"]
            scaled_kps = []
            for i, val in enumerate(kps):
                # Every 3rd value (index 2, 5, 8, …) is the visibility flag
                if i % 3 == 2:
                    scaled_kps.append(val)          # keep visibility as-is
                else:
                    scaled_kps.append(val * scale)  # scale x / y
            ann["keypoints"] = scaled_kps

    return scaled


def main():
    parser = argparse.ArgumentParser(
        description="Scale Detectron2 COCO annotations by a given factor."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to the input COCO JSON annotation file."
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path where the scaled annotation JSON will be saved."
    )
    parser.add_argument(
        "--scale", "-s",
        type=float,
        default=2.0,
        help="Scale factor to apply (default: 2.0)."
    )
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading annotations from: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Basic validation
    if "images" not in data:
        raise ValueError("JSON does not contain an 'images' key. "
                         "Is this a valid COCO annotation file?")

    n_images = len(data.get("images", []))
    n_anns   = len(data.get("annotations", []))
    print(f"  Images:      {n_images}")
    print(f"  Annotations: {n_anns}")

    print(f"Scaling by {args.scale}×…")
    scaled_data = scale_annotations(data, args.scale)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(scaled_data, f, indent=2, ensure_ascii=False)

    print(f"Saved scaled annotations to: {output_path}")

    # ── Quick sanity-check on the first image / annotation ──────────────────
    if n_images:
        orig = data["images"][0]
        scld = scaled_data["images"][0]
        print(f"\nSanity check – first image:")
        print(f"  id / file_name : {orig['id']} / {orig['file_name']}  (unchanged)")
        print(f"  height : {orig['height']} → {scld['height']}")
        print(f"  width  : {orig['width']}  → {scld['width']}")

    if n_anns:
        orig = data["annotations"][0]
        scld = scaled_data["annotations"][0]
        print(f"\nSanity check – first annotation:")
        print(f"  id     : {orig['id']}  (unchanged)")
        print(f"  bbox   : {orig.get('bbox')} → {scld.get('bbox')}")
        if "area" in orig:
            print(f"  area   : {orig['area']} → {scld['area']}")


if __name__ == "__main__":
    main()