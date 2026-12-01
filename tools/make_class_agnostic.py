"""Convert a COCO-format annotation file to the class-agnostic format used by B-FOR.

Every annotation is assigned category_id = 1 ("object"). Optionally, annotations of
selected classes are removed first, e.g. to build the COCO60 unseen-category split
(COCO val2017 without the 20 classes that overlap with PASCAL VOC).

Examples:
    # Class-agnostic training / evaluation file
    python tools/make_class_agnostic.py \
        --in data/coco/annotations/instances_train2017.json \
        --out data/coco/annotations/instances_train2017_classagnostic.json

    # COCO60: remove the 20 VOC-overlapping classes, then make class-agnostic
    python tools/make_class_agnostic.py --exclude-voc \
        --in data/coco/annotations/instances_val2017.json \
        --out data/coco/annotations/instances_val2017_no_voc_classagnostic.json
"""
import argparse
import json

# COCO names of the 20 PASCAL VOC classes.
VOC_CLASSES_IN_COCO = {
    "airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "dining table", "dog", "horse", "motorcycle", "person", "potted plant", "sheep",
    "couch", "train", "tv",
}


def main():
    ap = argparse.ArgumentParser(description="Make a COCO json class-agnostic (category_id = 1).")
    ap.add_argument("--in", dest="inp", required=True, help="Input COCO json.")
    ap.add_argument("--out", required=True, help="Output COCO json.")
    ap.add_argument("--exclude-voc", action="store_true",
                    help="Drop annotations of the 20 COCO classes that overlap with PASCAL VOC (COCO60).")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Additional category names to drop before merging.")
    args = ap.parse_args()

    with open(args.inp, "r", encoding="utf-8") as f:
        coco = json.load(f)

    exclude = set(args.exclude)
    if args.exclude_voc:
        exclude |= VOC_CLASSES_IN_COCO

    names = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = exclude - set(names.values())
    if unknown:
        print(f"Warning: not found in this file's categories: {sorted(unknown)}")
    drop_ids = {cid for cid, name in names.items() if name in exclude}

    kept = []
    for ann in coco["annotations"]:
        if ann["category_id"] in drop_ids:
            continue
        ann = dict(ann)
        ann["category_id"] = 1
        kept.append(ann)

    out = {k: v for k, v in coco.items() if k not in ("annotations", "categories")}
    out["annotations"] = kept
    out["categories"] = [{"id": 1, "name": "object", "supercategory": "object"}]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)

    kept_classes = len(names) - len(drop_ids)
    print(f"{len(coco['annotations'])} -> {len(kept)} annotations "
          f"({kept_classes} of {len(names)} classes kept), {len(out['images'])} images. "
          f"Wrote {args.out}")


if __name__ == "__main__":
    main()
